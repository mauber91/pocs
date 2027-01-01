/**
 * Dedicated Module Web Worker for zero-backend ONNX Runtime Web WASM inference.
 * Handles:
 *   - On-demand weight download with Cache API persistence & streaming progress
 *   - Pre-split INT8 Encoder & Decoder ONNX sessions (pure WebAssembly SIMD)
 *   - Exact Pointer-IR grammar-masked autoregressive decoding & SQLite compilation
 */

import * as ort from './node_modules/onnxruntime-web/dist/ort.wasm.min.mjs';
import { ElectraWordPieceTokenizer } from './engine/wordpiece.js';
import {
  FIXED_IR_TO_ID,
  buildActionSpace,
  encodeExample,
  tokenizeQuestion,
} from './engine/encoding.js';
import { PointerIRGrammarMask } from './engine/grammar_mask.js';
import { compileIR, float16ToFloat32Array, parseIR } from './engine/compiler.js';

const CACHE_NAME = 'tiny-text-to-sql-weights-v6';

// Configure ONNX Runtime Web WASM paths & thread count safely
ort.env.wasm.wasmPaths = new URL('./node_modules/onnxruntime-web/dist/', import.meta.url).href;
ort.env.wasm.numThreads =
  typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated
    ? Math.min(4, self.navigator?.hardwareConcurrency || 4)
    : 1;
ort.env.wasm.simd = true;

let tokenizer = null;
const loadedModels = new Map(); // modelId -> { encSess, decSess, heads, dModel, maxSeqLen, fromCache }

async function fetchWithCacheAndProgress(url, onProgress) {
  let cache = null;
  try {
    if ('caches' in self) cache = await caches.open(CACHE_NAME);
  } catch {
    cache = null;
  }

  if (cache) {
    const cached = await cache.match(url);
    if (cached) {
      const buf = await cached.arrayBuffer();
      onProgress?.(buf.byteLength, buf.byteLength, true);
      return { buffer: buf, fromCache: true };
    }
  }

  const resp = await fetch(url, { cache: 'reload' });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const total = Number(resp.headers.get('content-length') || 0);

  if (!resp.body) {
    const buf = await resp.arrayBuffer();
    if (cache) await cache.put(url, new Response(buf.slice(0)));
    onProgress?.(buf.byteLength, total || buf.byteLength, false);
    return { buffer: buf, fromCache: false };
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.(loaded, total || loaded, false);
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  const buf = merged.buffer;
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(buf.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(loaded) },
        })
      );
    } catch {
      // Ignore quota errors in restricted/incognito contexts
    }
  }
  return { buffer: buf, fromCache: false };
}

async function ensureTokenizer() {
  if (tokenizer) return tokenizer;
  const vocabUrl = new URL('./assets/tokenizer/vocab.json', import.meta.url).href;
  const { buffer } = await fetchWithCacheAndProgress(vocabUrl);
  const vocabList = JSON.parse(new TextDecoder().decode(buffer));
  tokenizer = new ElectraWordPieceTokenizer(vocabList);
  return tokenizer;
}

function parseHeadsBinary(binBuf, manifest) {
  const weights = {};
  for (const [key, info] of Object.entries(manifest)) {
    const raw =
      info.dtype === 'float16'
        ? float16ToFloat32Array(new Uint16Array(binBuf, info.byteOffset, info.length))
        : new Float32Array(binBuf, info.byteOffset, info.length);
    weights[key] = { data: raw, shape: info.shape };
  }
  return weights;
}

/**
 * Compute Y = X @ W^T + b where X is (N, inDim), W is (outDim, inDim), b is (outDim).
 */
function linearMatMul(x, N, inDim, wEntry, bEntry) {
  const outDim = wEntry.shape[0];
  const W = wEntry.data;
  const b = bEntry.data;
  const out = new Float32Array(N * outDim);
  for (let i = 0; i < N; i++) {
    const xOff = i * inDim;
    const oOff = i * outDim;
    for (let o = 0; o < outDim; o++) {
      let sum = b[o];
      const wOff = o * inDim;
      for (let k = 0; k < inDim; k++) {
        sum += x[xOff + k] * W[wOff + k];
      }
      out[oOff + o] = sum;
    }
  }
  return out;
}

function gatherRows(matrix, dim, indices) {
  const out = new Float32Array(indices.length * dim);
  for (let i = 0; i < indices.length; i++) {
    const srcOff = indices[i] * dim;
    out.set(matrix.subarray(srcOff, srcOff + dim), i * dim);
  }
  return out;
}

async function loadModel(modelInfo) {
  if (loadedModels.has(modelInfo.id)) {
    return loadedModels.get(modelInfo.id);
  }

  const t0 = performance.now();
  await ensureTokenizer();

  const base = new URL(`./assets/models/${modelInfo.id}/`, import.meta.url).href;
  const totalExpected = modelInfo.web_download_bytes || 1;
  let encLoaded = 0;
  let decLoaded = 0;
  let headsLoaded = 0;

  const report = (stage, fromCache) => {
    const loaded = encLoaded + decLoaded + headsLoaded;
    self.postMessage({
      type: 'load_progress',
      modelId: modelInfo.id,
      stage,
      loadedBytes: loaded,
      totalBytes: totalExpected,
      pct: Math.min(100, Math.round((100 * loaded) / totalExpected)),
      fromCache,
    });
  };

  const headsManifestResp = await fetch(base + 'heads.json');
  const headsManifest = await headsManifestResp.json();

  const [encRes, decRes, headsRes] = await Promise.all([
    fetchWithCacheAndProgress(base + 'encoder_int8.onnx', (l, _t, c) => {
      encLoaded = l;
      report('Downloading INT8 encoder…', c);
    }),
    fetchWithCacheAndProgress(base + 'decoder_int8.onnx', (l, _t, c) => {
      decLoaded = l;
      report('Downloading INT8 decoder…', c);
    }),
    fetchWithCacheAndProgress(base + 'heads.bin', (l, _t, c) => {
      headsLoaded = l;
      report('Downloading FP16 pointer heads…', c);
    }),
  ]);

  report('Initializing WebAssembly sessions…', encRes.fromCache && decRes.fromCache);

  const sessionOpts = {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  };
  const [encSess, decSess] = await Promise.all([
    ort.InferenceSession.create(new Uint8Array(encRes.buffer), sessionOpts),
    ort.InferenceSession.create(new Uint8Array(decRes.buffer), sessionOpts),
  ]);

  const heads = parseHeadsBinary(headsRes.buffer, headsManifest);
  const entry = {
    id: modelInfo.id,
    encSess,
    decSess,
    heads,
    dModel: modelInfo.d_model || 256,
    maxSeqLen: modelInfo.max_seq_len || 384,
    fromCache: encRes.fromCache && decRes.fromCache && headsRes.fromCache,
    loadMs: Math.round(performance.now() - t0),
    numThreads: ort.env.wasm.numThreads,
  };
  loadedModels.set(modelInfo.id, entry);
  return entry;
}

async function runQuery({ modelInfo, schema, question, abstainThreshold, valueGrounding = null }) {
  const model = await loadModel(modelInfo);
  const tok = await ensureTokenizer();
  const D = model.dModel;
  const scale = 1.0 / Math.sqrt(D);

  const tStart = performance.now();
  const qTokens = tokenizeQuestion(question);
  if (!qTokens.length) {
    throw new Error('Please enter a non-empty English question.');
  }

  const encoded = encodeExample(qTokens, schema, tok, model.maxSeqLen, valueGrounding);
  const S = encoded.inputIds.length;

  // Build BigInt64Array inputs for ONNX encoder
  const inputIdsArr = new BigInt64Array(S);
  const attnMaskArr = new BigInt64Array(S);
  const relArr = new BigInt64Array(S * S);
  for (let i = 0; i < S; i++) {
    inputIdsArr[i] = BigInt(encoded.inputIds[i]);
    attnMaskArr[i] = 1n;
    const row = encoded.relMatrix[i];
    const rOff = i * S;
    for (let j = 0; j < S; j++) relArr[rOff + j] = BigInt(row[j]);
  }

  const encOut = await model.encSess.run({
    input_ids: new ort.Tensor('int64', inputIdsArr, [1, S]),
    rel_ids: new ort.Tensor('int64', relArr, [1, S, S]),
    attention_mask: new ort.Tensor('int64', attnMaskArr, [1, S]),
  });
  const encTensor = encOut.enc_memory;
  const encMem = encTensor.data; // Float32Array length S * D
  const tEncEnd = performance.now();

  // Build dynamic anchor banks (tables, columns, FKs, question tokens)
  const hTables = gatherRows(encMem, D, encoded.tAnchorPos);
  const hCols = gatherRows(encMem, D, encoded.cAnchorPos);
  const hQ = gatherRows(encMem, D, encoded.qAnchorPos);

  const numTables = encoded.tAnchorPos.length;
  const numCols = encoded.cAnchorPos.length;
  const numFks = encoded.fkPairs.length;
  const numQ = encoded.qAnchorPos.length;

  let hFks = new Float32Array(0);
  if (numFks > 0) {
    const fkCat = new Float32Array(numFks * 2 * D);
    for (let k = 0; k < numFks; k++) {
      const [ff, ft] = encoded.fkPairs[k];
      fkCat.set(encMem.subarray(ff * D, ff * D + D), k * 2 * D);
      fkCat.set(encMem.subarray(ft * D, ft * D + D), k * 2 * D + D);
    }
    hFks = linearMatMul(fkCat, numFks, 2 * D, model.heads['fk_combine.weight'], model.heads['fk_combine.bias']);
  }

  // Precompute action input embedding bank & pointer/span key projections once per query
  const irEmb = model.heads['ir_emb.weight'].data;
  const fixedN = model.heads['ir_emb.weight'].shape[0];
  const tblIn = linearMatMul(hTables, numTables, D, model.heads['table_in_proj.weight'], model.heads['table_in_proj.bias']);
  const colIn = linearMatMul(hCols, numCols, D, model.heads['col_in_proj.weight'], model.heads['col_in_proj.bias']);
  const spanIn = linearMatMul(hQ, numQ, D, model.heads['span_in_proj.weight'], model.heads['span_in_proj.bias']);

  const totalActions = fixedN + numTables + numCols + numFks + numQ;
  const actionInBank = new Float32Array(totalActions * D);
  let off = 0;
  actionInBank.set(irEmb, off); off += irEmb.length;
  actionInBank.set(tblIn, off); off += tblIn.length;
  actionInBank.set(colIn, off); off += colIn.length;
  if (numFks > 0) {
    actionInBank.set(hFks, off); off += hFks.length;
  }
  actionInBank.set(spanIn, off);

  const numSchema = numTables + numCols + numFks;
  const schemaConcat = new Float32Array(numSchema * D);
  let sOff = 0;
  schemaConcat.set(hTables, sOff); sOff += hTables.length;
  schemaConcat.set(hCols, sOff); sOff += hCols.length;
  if (numFks > 0) schemaConcat.set(hFks, sOff);

  const schemaK = linearMatMul(schemaConcat, numSchema, D, model.heads['ptr_k.weight'], model.heads['ptr_k.bias']);
  const spanK = linearMatMul(hQ, numQ, D, model.heads['span_k.weight'], model.heads['span_k.bias']);

  const allowV12 = fixedN > 54;
  const maxSteps = allowV12 ? 88 : 48;
  const actionSpace = buildActionSpace(schema, qTokens.length, fixedN);
  const mask = new PointerIRGrammarMask(schema, qTokens.length, { typeConstrained: true, allowV12 });

  const prefixToks = ['<BOS>'];
  const prefixIds = [FIXED_IR_TO_ID['<BOS>']];
  let step0AbstainProb = 0;

  for (let step = 0; step < maxSteps; step++) {
    const allowed = mask.allowedTokens(prefixToks);
    if (!allowed.size) break;

    const T = prefixIds.length;
    const decInArr = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      const aid = prefixIds[t];
      decInArr.set(actionInBank.subarray(aid * D, aid * D + D), t * D);
    }

    const decOut = await model.decSess.run({
      dec_in: new ort.Tensor('float32', decInArr, [1, T, D]),
      enc_memory: encTensor,
    });
    const decData = decOut.dec_h.data;
    const lastH = decData.subarray((T - 1) * D, T * D);

    const fixedLogits = linearMatMul(lastH, 1, D, model.heads['ir_out.weight'], model.heads['ir_out.bias']);
    const ptrQ = linearMatMul(lastH, 1, D, model.heads['ptr_q.weight'], model.heads['ptr_q.bias']);
    const spanQ = linearMatMul(lastH, 1, D, model.heads['span_q.weight'], model.heads['span_q.bias']);

    const logits = new Float32Array(totalActions);
    logits.set(fixedLogits, 0);
    for (let i = 0; i < numSchema; i++) {
      let dot = 0;
      const kOff = i * D;
      for (let d = 0; d < D; d++) dot += ptrQ[d] * schemaK[kOff + d];
      logits[fixedN + i] = dot * scale;
    }
    for (let i = 0; i < numQ; i++) {
      let dot = 0;
      const kOff = i * D;
      for (let d = 0; d < D; d++) dot += spanQ[d] * spanK[kOff + d];
      logits[fixedN + numSchema + i] = dot * scale;
    }

    // Apply exact grammar mask
    const masked = new Float32Array(totalActions).fill(-Infinity);
    const allowedIds = [];
    for (const tokStr of allowed) {
      const aid = actionSpace.tokToId.get(tokStr);
      if (aid !== undefined) {
        masked[aid] = logits[aid];
        allowedIds.push(aid);
      }
    }

    // Compute step-0 calibrated abstention probability
    if (step === 0) {
      let maxL = -Infinity;
      for (const aid of allowedIds) if (masked[aid] > maxL) maxL = masked[aid];
      let sumExp = 0;
      const exps = new Map();
      for (const aid of allowedIds) {
        const e = Math.exp(masked[aid] - maxL);
        exps.set(aid, e);
        sumExp += e;
      }
      const absIds = ['<ABSTAIN_OOS>', '<ABSTAIN_AMBIG>']
        .map((t) => actionSpace.tokToId.get(t))
        .filter((id) => id !== undefined && exps.has(id));
      step0AbstainProb = absIds.reduce((acc, id) => acc + exps.get(id) / sumExp, 0);

      if (abstainThreshold !== null && abstainThreshold !== undefined && step0AbstainProb < abstainThreshold) {
        for (const id of absIds) masked[id] = -Infinity;
      }
    }

    let bestId = allowedIds[0];
    let bestVal = -Infinity;
    for (const aid of allowedIds) {
      if (masked[aid] > bestVal) {
        bestVal = masked[aid];
        bestId = aid;
      }
    }

    const nextTok = actionSpace.idToTok[bestId];
    prefixIds.push(bestId);
    prefixToks.push(nextTok);
    if (nextTok === '<EOS>') break;
  }

  const tDecEnd = performance.now();

  let compiled = null;
  let compileError = null;
  try {
    compiled = compileIR(parseIR(prefixToks), schema, qTokens);
  } catch (err) {
    compileError = err.message;
  }
  const tCompEnd = performance.now();

  return {
    modelId: model.id,
    numThreads: model.numThreads,
    fromCache: model.fromCache,
    questionTokens: qTokens,
    seqLen: S,
    irTokens: prefixToks,
    step0AbstainProb,
    compiled,
    compileError,
    timings: {
      encodeMs: +(tEncEnd - tStart).toFixed(2),
      decodeMs: +(tDecEnd - tEncEnd).toFixed(2),
      compileMs: +(tCompEnd - tDecEnd).toFixed(2),
      totalInferenceMs: +(tCompEnd - tStart).toFixed(2),
    },
  };
}

let queue = Promise.resolve();

self.addEventListener('message', ({ data }) => {
  const { id, type } = data;
  queue = queue.then(async () => {
    try {
      if (type === 'load_model') {
        const entry = await loadModel(data.modelInfo);
        self.postMessage({
          id,
          type: 'model_loaded',
          modelId: entry.id,
          fromCache: entry.fromCache,
          loadMs: entry.loadMs,
          numThreads: entry.numThreads,
        });
      } else if (type === 'infer') {
        const result = await runQuery(data);
        self.postMessage({ id, type: 'infer_result', result });
      } else if (type === 'clear_cache') {
        if ('caches' in self) await caches.delete(CACHE_NAME);
        loadedModels.clear();
        self.postMessage({ id, type: 'cache_cleared' });
      }
    } catch (err) {
      self.postMessage({ id, type: 'error', message: err?.message || String(err) });
    }
  });
});
