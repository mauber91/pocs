/**
 * Main-thread UI controller for the Tiny Text-to-SQL WebAssembly Demo.
 * Delegates all ONNX Runtime Web inference to `worker.js` and executes compiled
 * read-only SQLite queries client-side via `sql.js`.
 */

import { tokenizeQuestion } from './engine/encoding.js';
import { buildDbValueIndexFromSqlJs, matchQuestionToDb } from './engine/value_grounding.js';

const el = (id) => document.getElementById(id);

const state = {
  models: [],
  dbs: [],
  selectedModelId: 'p3a_h6',
  loadedModels: new Set(),
  selectedDbId: 'concert_singer',
  sqlJs: null,
  dbInstances: new Map(), // dbId -> SQL.Database
  dbValueIndexes: new Map(), // dbId -> DBValueIndex
  busy: false,
  lastSql: '',
  lastParams: [],
};

// Dedicated module worker for ONNX inference (keeps UI 60fps responsive)
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let reqCounter = 0;
const pending = new Map();

function callWorker(payload) {
  const id = ++reqCounter;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ ...payload, id });
  });
}

worker.addEventListener('message', ({ data }) => {
  if (data.type === 'load_progress') {
    el('progress-wrap').hidden = false;
    el('progress-bar').style.width = `${data.pct}%`;
    const mbDone = (data.loadedBytes / 1e6).toFixed(2);
    const mbTot = (data.totalBytes / 1e6).toFixed(2);
    el('progress-text').textContent = data.fromCache
      ? `Loaded from browser cache (${mbDone} MB) — ${data.stage}`
      : `${data.stage} ${mbDone} / ${mbTot} MB (${data.pct}%)`;
    return;
  }

  const p = pending.get(data.id);
  if (!p) return;
  pending.delete(data.id);
  if (data.type === 'error') {
    p.reject(new Error(data.message));
  } else {
    p.resolve(data);
  }
});

function setStatusPill(text, variant) {
  const pill = el('model-status-pill');
  pill.textContent = text;
  pill.className = `pill pill-${variant}`;
}

function getSelectedModel() {
  return state.models.find((m) => m.id === state.selectedModelId) || state.models[0];
}

function getSelectedDb() {
  return state.dbs.find((d) => d.id === state.selectedDbId) || state.dbs[0];
}

function renderModelCards() {
  const container = el('model-cards');
  container.innerHTML = '';
  for (const m of state.models) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.role = 'radio';
    btn.ariaChecked = String(m.id === state.selectedModelId);
    btn.className = `model-option${m.id === state.selectedModelId ? ' selected' : ''}`;
    const loadedBadge = state.loadedModels.has(m.id) ? ' &middot; Ready' : '';
    btn.innerHTML = `
      <div class="model-opt-top">
        <span>${m.label}</span>
        <span class="model-size-tag">${m.reported_int8_bundle_mb} MB</span>
      </div>
      <div class="model-opt-sub">${m.subtitle}${loadedBadge}</div>
      <div class="model-opt-stats">
        <span>Spider EX: <strong>${m.spider_ex_pct}%</strong></span>
        <span>Unseen: <strong>${m.unseen_schema_pct}%</strong></span>
        <span>CPU: <strong>${m.py_cpu_p50_ms} ms</strong></span>
      </div>
    `;
    btn.addEventListener('click', () => {
      state.selectedModelId = m.id;
      renderModelCards();
      updateBundleMetric();
      if (state.loadedModels.has(m.id)) {
        setStatusPill(`${m.label} ready`, 'ready');
      } else {
        setStatusPill(`${m.label} not loaded`, 'idle');
      }
    });
    container.appendChild(btn);
  }
}

function updateBundleMetric() {
  const m = getSelectedModel();
  if (!m) return;
  el('m-size').textContent = `${m.reported_int8_bundle_mb} MB`;
  const ratio = Math.round(16844.8 / m.reported_int8_bundle_mb);
  el('m-size-sub').textContent = `~${ratio.toLocaleString()}× smaller than 26.4B LLM`;
}

async function ensureSqlJs() {
  if (state.sqlJs) return state.sqlJs;
  if (typeof window.initSqlJs !== 'function') {
    throw new Error('sql.js failed to load.');
  }
  state.sqlJs = await window.initSqlJs({
    locateFile: (file) => `./node_modules/sql.js/dist/${file}`,
  });
  return state.sqlJs;
}

async function ensureDbLoaded(dbInfo) {
  if (state.dbInstances.has(dbInfo.id)) {
    return state.dbInstances.get(dbInfo.id);
  }
  const SQL = await ensureSqlJs();
  const resp = await fetch(`./${dbInfo.file}`);
  if (!resp.ok) throw new Error(`Failed to fetch SQLite DB: ${dbInfo.file}`);
  const bytes = new Uint8Array(await resp.arrayBuffer());
  const db = new SQL.Database(bytes);
  // Enforce read-only at SQLite level too
  db.run('PRAGMA query_only = ON;');
  state.dbInstances.set(dbInfo.id, db);
  return db;
}

function renderDbUI() {
  const dbInfo = getSelectedDb();
  if (!dbInfo) return;
  el('db-desc').textContent = `${dbInfo.description} (${(dbInfo.bytes / 1024).toFixed(1)} KB .sqlite)`;

  // Render Schema Explorer
  const tree = el('schema-tree');
  tree.innerHTML = '';
  const fkCols = new Set(dbInfo.schema.foreign_keys.map((fk) => fk.from_col_index));

  for (const tbl of dbInfo.schema.tables) {
    const card = document.createElement('div');
    card.className = 'schema-table-card';

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'schema-table-btn';
    btn.innerHTML = `<span>@T${tbl.index} &middot; ${tbl.name}</span><span class="muted-small">${tbl.columns.length} cols &rarr;</span>`;
    btn.addEventListener('click', () => previewTable(dbInfo, tbl.name));
    card.appendChild(btn);

    const ul = document.createElement('ul');
    ul.className = 'schema-cols';
    for (const c of tbl.columns) {
      const li = document.createElement('li');
      const flags = [];
      if (c.primary_key) flags.push('PK');
      if (fkCols.has(c.index)) flags.push('FK');
      li.className = `col-chip${c.primary_key ? ' pk' : ''}${fkCols.has(c.index) ? ' fk' : ''}`;
      li.title = `@C${c.index} (${c.col_type})${flags.length ? ' [' + flags.join('/') + ']' : ''}`;
      li.innerHTML = `${c.name} <span class="col-type">${c.col_type}${flags.length ? ' ' + flags.join('/') : ''}</span>`;
      ul.appendChild(li);
    }
    card.appendChild(ul);
    tree.appendChild(card);
  }

  // Render preset prompt chips
  const chips = el('preset-chips');
  chips.innerHTML = '';
  for (const q of dbInfo.examples) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'preset-chip';
    chip.textContent = q;
    chip.addEventListener('click', () => {
      el('question-input').value = q;
      executeUserQuery(q);
    });
    chips.appendChild(chip);
  }

  if (!el('question-input').value.trim() && dbInfo.examples.length) {
    el('question-input').value = dbInfo.examples[0];
  }
}

async function previewTable(dbInfo, tableName) {
  try {
    const db = await ensureDbLoaded(dbInfo);
    const safeIdent = `"${tableName.replace(/"/g, '""')}"`;
    const sql = `SELECT * FROM ${safeIdent} LIMIT 15;`;
    const t0 = performance.now();
    const res = db.exec(sql);
    const dt = performance.now() - t0;
    el('results-caption').textContent = `Table Preview: ${tableName} (first 15 rows)`;
    renderSqlResults(res, dt);
  } catch (err) {
    showResultError(err.message);
  }
}

function showResultError(msg) {
  el('results-error').textContent = msg;
  el('results-error').hidden = false;
  el('results-table-wrap').hidden = true;
  el('results-empty').hidden = true;
}

function renderSqlResults(execResult, sqlMs) {
  el('results-error').hidden = true;
  el('results-empty').hidden = true;

  if (!execResult || !execResult.length) {
    el('results-table-wrap').hidden = true;
    el('results-empty').hidden = false;
    el('results-empty').textContent = `Query executed cleanly in ${sqlMs.toFixed(2)} ms and returned 0 rows.`;
    el('results-meta').textContent = `0 rows · ${sqlMs.toFixed(2)} ms`;
    return;
  }

  const { columns, values } = execResult[0];
  const maxShow = 100;
  const shown = values.slice(0, maxShow);

  const thead = el('results-thead');
  const tbody = el('results-tbody');
  thead.innerHTML = '';
  tbody.innerHTML = '';

  const trHead = document.createElement('tr');
  for (const col of columns) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = col;
    trHead.appendChild(th);
  }
  thead.appendChild(trHead);

  for (const row of shown) {
    const tr = document.createElement('tr');
    row.forEach((val, idx) => {
      const cell = document.createElement(idx === 0 ? 'th' : 'td');
      if (idx === 0) cell.scope = 'row';
      cell.dataset.label = columns[idx];
      cell.textContent = val === null || val === undefined ? 'NULL' : String(val);
      tr.appendChild(cell);
    });
    tbody.appendChild(tr);
  }

  el('results-table-wrap').hidden = false;
  const truncNote = values.length > maxShow ? ` (showing first ${maxShow})` : '';
  el('results-meta').textContent = `${values.length} row${values.length === 1 ? '' : 's'}${truncNote} · ${sqlMs.toFixed(2)} ms`;
}

function renderIRTokens(tokens, schema, questionTokens) {
  const container = el('ir-tokens');
  container.innerHTML = '';
  el('ir-step-count').textContent = `${tokens.length} tokens`;

  for (const tok of tokens) {
    const span = document.createElement('span');
    let cls = 'ir-tok';
    let title = tok;
    if (tok.startsWith('<ABSTAIN')) {
      cls += ' abstain';
    } else if (['SELECT', 'SELECT_DISTINCT', 'VIA', 'WHERE', 'ORDER', 'LIMIT', '<BOS>', '<EOS>'].includes(tok)) {
      cls += ' clause';
    } else if (tok.startsWith('@T')) {
      cls += ' ptr';
      const idx = Number(tok.slice(2));
      if (schema.tables[idx]) title = `${tok} → table "${schema.tables[idx].name}"`;
    } else if (tok.startsWith('@C')) {
      cls += ' ptr';
      const idx = Number(tok.slice(2));
      const c = schema.columns[idx];
      if (c) title = `${tok} → ${c.table_name}.${c.name} (${c.col_type})`;
    } else if (tok.startsWith('@FK')) {
      cls += ' ptr';
      const idx = Number(tok.slice(3));
      const fk = schema.foreign_keys[idx];
      if (fk) title = `${tok} → ${fk.from_table}.${fk.from_column} = ${fk.to_table}.${fk.to_column}`;
    } else if (tok.startsWith('LIT_') || /^\d+$/.test(tok)) {
      cls += ' lit';
      if (/^\d+$/.test(tok) && questionTokens[Number(tok)] !== undefined) {
        title = `q[${tok}] = "${questionTokens[Number(tok)]}"`;
      }
    }
    span.className = cls;
    span.textContent = tok;
    span.title = title;
    container.appendChild(span);
  }
}

async function handleLoadModel() {
  if (state.busy) return;
  const modelInfo = getSelectedModel();
  state.busy = true;
  el('load-model-btn').disabled = true;
  el('run-btn').disabled = true;
  setStatusPill(`Loading ${modelInfo.label}…`, 'busy');

  try {
    const res = await callWorker({ type: 'load_model', modelInfo });
    state.loadedModels.add(res.modelId);
    renderModelCards();
    setStatusPill(`${modelInfo.label} ready (${res.numThreads}T WASM)`, 'ready');
    el('load-meta').textContent = res.fromCache
      ? `Cached · ready in ${res.loadMs} ms`
      : `Downloaded & cached in ${(res.loadMs / 1000).toFixed(1)} s`;
    el('progress-wrap').hidden = true;
  } catch (err) {
    setStatusPill('Load failed', 'idle');
    showResultError(`Model load error: ${err.message}`);
  } finally {
    state.busy = false;
    el('load-model-btn').disabled = false;
    el('run-btn').disabled = false;
  }
}

async function executeUserQuery(questionText) {
  const question = questionText.trim();
  if (!question || state.busy) return;

  const modelInfo = getSelectedModel();
  const dbInfo = getSelectedDb();
  const rawTau = Number(el('tau-slider').value);
  const abstainThreshold = rawTau > 1.0 ? 1.01 : rawTau;

  state.busy = true;
  el('run-btn').disabled = true;
  el('load-model-btn').disabled = true;
  setStatusPill(
    state.loadedModels.has(modelInfo.id) ? 'Running WASM inference…' : `Loading ${modelInfo.label}…`,
    'busy'
  );

  try {
    const db = await ensureDbLoaded(dbInfo);
    let valueGrounding = null;
    if (modelInfo.value_grounded) {
      let dbValIdx = state.dbValueIndexes.get(dbInfo.id);
      if (!dbValIdx) {
        dbValIdx = buildDbValueIndexFromSqlJs(dbInfo.id, db, dbInfo.schema);
        state.dbValueIndexes.set(dbInfo.id, dbValIdx);
      }
      valueGrounding = matchQuestionToDb(tokenizeQuestion(question), dbInfo.schema, dbValIdx);
    }
    const inferRes = await callWorker({
      type: 'infer',
      modelInfo,
      schema: dbInfo.schema,
      question,
      abstainThreshold,
      valueGrounding,
    });

    const r = inferRes.result;
    state.loadedModels.add(r.modelId);
    renderModelCards();
    el('progress-wrap').hidden = true;
    setStatusPill(`${modelInfo.label} ready (${r.numThreads}T WASM)`, 'ready');

    renderIRTokens(r.irTokens, dbInfo.schema, r.questionTokens);
    el('m-enc').textContent = `${r.timings.encodeMs.toFixed(1)} ms`;
    el('m-dec').textContent = `${r.timings.decodeMs.toFixed(1)} ms`;
    el('m-abstain').textContent = `p(abstain): ${(100 * r.step0AbstainProb).toFixed(1)}%`;

    el('abstain-banner').hidden = true;
    el('params-output').hidden = true;

    if (r.compileError) {
      state.lastSql = '';
      el('copy-sql-btn').disabled = true;
      el('sql-output').textContent = `-- Pointer-IR Compile Error:\n-- ${r.compileError}`;
      el('m-sql').textContent = '—';
      el('m-total').textContent = `${r.timings.totalInferenceMs.toFixed(1)} ms`;
      showResultError(`Compiler rejected Pointer-IR: ${r.compileError}`);
      return;
    }

    if (r.compiled.abstained) {
      state.lastSql = '';
      el('copy-sql-btn').disabled = true;
      const reason = r.compiled.abstainReason;
      el('abstain-banner').hidden = false;
      el('abstain-banner').textContent =
        reason === 'ABSTAIN_OOS'
          ? 'Model safely abstained (<ABSTAIN_OOS>): Out-of-scope / write / unsupported query.'
          : 'Model safely abstained (<ABSTAIN_AMBIG>): Entity, column, or metric not found in this database schema.';
      el('sql-output').textContent = `-- Safely abstained (${reason}); no SQL executed.`;
      el('m-sql').textContent = '0.0 ms';
      el('m-total').textContent = `${r.timings.totalInferenceMs.toFixed(1)} ms`;
      el('results-error').hidden = true;
      el('results-table-wrap').hidden = true;
      el('results-empty').hidden = false;
      el('results-empty').textContent = `Query refused safely (${reason}) — zero SQL sent to SQLite.`;
      el('results-meta').textContent = 'Abstained safely';
      return;
    }

    // Display compiled SQL + bound parameters
    state.lastSql = r.compiled.sql;
    state.lastParams = r.compiled.params;
    el('copy-sql-btn').disabled = false;
    renderSqlBox();
    if (r.compiled.params.length) {
      el('params-output').hidden = false;
      el('params-output').innerHTML =
        `<span>Safe bound params:</span> ` +
        r.compiled.params
          .map((v, idx) => `<span class="param-pill">?${idx + 1} = ${JSON.stringify(v)}</span>`)
          .join(' ');
    }

    // Execute compiled parameterized SQL directly inside browser sql.js!
    const tSql0 = performance.now();
    const stmt = db.prepare(r.compiled.sql);
    let execResult = [];
    try {
      if (r.compiled.params.length) stmt.bind(r.compiled.params);
      const cols = stmt.getColumnNames();
      const rows = [];
      while (stmt.step()) {
        rows.push(stmt.get());
        if (rows.length >= 2000) break;
      }
      if (cols.length && rows.length) {
        execResult = [{ columns: cols, values: rows }];
      }
    } finally {
      stmt.free();
    }
    const sqlMs = performance.now() - tSql0;

    el('m-sql').textContent = `${sqlMs.toFixed(2)} ms`;
    el('m-total').textContent = `${(r.timings.totalInferenceMs + sqlMs).toFixed(1)} ms`;
    el('results-caption').textContent = `Live SQLite Execution Results (${dbInfo.id}.sqlite)`;
    renderSqlResults(execResult, sqlMs);
  } catch (err) {
    setStatusPill('Error', 'idle');
    showResultError(err.message);
  } finally {
    state.busy = false;
    el('run-btn').disabled = false;
    el('load-model-btn').disabled = false;
  }
}

function formatSqlWithParams(sql, params) {
  if (!sql || !params || !params.length) return sql;
  let i = 0;
  return sql.replace(/\?/g, () => {
    if (i >= params.length) return '?';
    const v = params[i++];
    if (typeof v === 'string') return `'${v.replace(/'/g, "''")}'`;
    return String(v);
  });
}

function renderSqlBox() {
  if (!state.lastSql) return;
  const showInline = el('inline-params-toggle')?.checked;
  el('sql-output').textContent = showInline
    ? formatSqlWithParams(state.lastSql, state.lastParams)
    : state.lastSql;
}

async function init() {
  const iso = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  const threads = iso ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
  el('wasm-env-pill').textContent = iso
    ? `WASM SIMD · ${threads} threads`
    : 'WASM SIMD · 1 thread';

  const [modelsResp, dbsResp] = await Promise.all([
    fetch('./assets/models/manifest.json'),
    fetch('./assets/dbs/manifest.json'),
  ]);
  state.models = await modelsResp.json();
  state.dbs = await dbsResp.json();

  renderModelCards();
  updateBundleMetric();

  const dbSelect = el('db-select');
  for (const d of state.dbs) {
    const opt = document.createElement('option');
    opt.value = d.id;
    opt.textContent = d.title;
    dbSelect.appendChild(opt);
  }
  dbSelect.value = state.selectedDbId;
  dbSelect.addEventListener('change', () => {
    state.selectedDbId = dbSelect.value;
    el('question-input').value = '';
    renderDbUI();
  });
  renderDbUI();

  el('tau-slider').addEventListener('input', (e) => {
    const v = Number(e.target.value);
    el('tau-val').textContent = v > 1.0 ? 'Off (Force)' : v.toFixed(2);
  });

  el('load-model-btn').addEventListener('click', handleLoadModel);
  el('query-form').addEventListener('submit', (e) => {
    e.preventDefault();
    executeUserQuery(el('question-input').value);
  });

  el('inline-params-toggle').addEventListener('change', renderSqlBox);

  el('copy-sql-btn').addEventListener('click', async () => {
    if (!state.lastSql) return;
    await navigator.clipboard.writeText(el('sql-output').textContent);
    el('copy-sql-btn').textContent = 'Copied!';
    setTimeout(() => (el('copy-sql-btn').textContent = 'Copy SQL'), 1200);
  });

  el('clear-cache-btn').addEventListener('click', async () => {
    await callWorker({ type: 'clear_cache' });
    state.loadedModels.clear();
    renderModelCards();
    setStatusPill('Cache cleared', 'idle');
    el('load-meta').textContent = 'On-demand · cached locally';
  });
}

init().catch((err) => {
  showResultError(`Initialization failed: ${err.message}`);
});
