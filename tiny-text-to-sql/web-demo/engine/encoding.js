/**
 * Exact JS port of `tiny_text_to_sql/models/encoding.py` + `tokenize_question`.
 * Produces bit-for-bit identical `inputIds`, anchor positions, `fkPairs`, `relMatrix`, and `ActionSpace`.
 */

export const V11_IR_VOCAB_SIZE = 54;
export const FIXED_IR_VOCAB = Object.freeze([
  '<PAD>',
  '<BOS>',
  '<EOS>',
  '<ABSTAIN_OOS>',
  '<ABSTAIN_AMBIG>',
  'SELECT',
  'SELECT_DISTINCT',
  'VIA',
  'WHERE',
  'ORDER',
  'LIMIT',
  'COUNT_ALL',
  'NONE',
  'COUNT',
  'COUNT_DISTINCT',
  'SUM',
  'AVG',
  'MIN',
  'MAX',
  'EQ',
  'NEQ',
  'LT',
  'LTE',
  'GT',
  'GTE',
  'LIKE_CONTAINS',
  'LIKE_PREFIX',
  'LIKE_SUFFIX',
  'IS_NULL',
  'IS_NOT_NULL',
  'IN_LIST',
  'ASC',
  'DESC',
  'LIT_SPAN',
  'LIT_END',
  'LIT_TRUE',
  'LIT_FALSE',
  'LIT_NUM_0',
  'LIT_NUM_1',
  'LIT_NUM_2',
  'LIT_NUM_3',
  'LIT_NUM_4',
  'LIT_NUM_5',
  'LIT_NUM_6',
  'LIT_NUM_7',
  'LIT_NUM_8',
  'LIT_NUM_9',
  'LIT_NUM_10',
  '@SEL_0',
  '@SEL_1',
  '@SEL_2',
  '@SEL_3',
  '@SEL_4',
  '@SEL_5',
  // --- v1.2 Tier-1.5 extension (IDs 54..70) ---
  'GROUP',
  'HAVING',
  'OR',
  'NOT_IN_LIST',
  'NOT_LIKE_CONTAINS',
  'UNION',
  'INTERSECT',
  'EXCEPT',
  'SUBQ',
  'IN_SUBQ',
  'NOT_IN_SUBQ',
  'END_SUBQ',
  'LEFT_JOIN',
  'EXPR_ADD',
  'EXPR_SUB',
  'EXPR_MUL',
  'EXPR_DIV',
]);

export const FIXED_IR_TO_ID = Object.freeze(
  Object.fromEntries(FIXED_IR_VOCAB.map((tok, i) => [tok, i]))
);

/**
 * Matches Python `tokenize_question(question)`.
 * @param {string} question
 * @returns {string[]}
 */
export function tokenizeQuestion(question) {
  const re = /\d{4}-\d{2}-\d{2}|\$?\d+(?:,\d{3})*(?:\.\d+)?%?|[A-Za-z0-9_]+(?:[-/][A-Za-z0-9_]+)*/g;
  return question.match(re) ?? [];
}

/**
 * @param {object} schema
 * @param {number} numQTokens
 */
export function buildActionSpace(schema, numQTokens, irVocabSize = FIXED_IR_VOCAB.length) {
  const idToTok = FIXED_IR_VOCAB.slice(0, irVocabSize);
  for (let i = 0; i < schema.tables.length; i++) idToTok.push(`@T${i}`);
  for (let j = 0; j < schema.columns.length; j++) idToTok.push(`@C${j}`);
  for (let k = 0; k < schema.foreign_keys.length; k++) idToTok.push(`@FK${k}`);
  for (let q = 0; q < numQTokens; q++) idToTok.push(String(q));
  const tokToId = new Map();
  for (let i = 0; i < idToTok.length; i++) tokToId.set(idToTok[i], i);
  return {
    numTables: schema.tables.length,
    numColumns: schema.columns.length,
    numFks: schema.foreign_keys.length,
    numQTokens,
    irVocabSize,
    idToTok,
    tokToId,
    size: idToTok.length,
  };
}

function stem(w) {
  w = w.toLowerCase().replace(/^_+|_+$/g, '');
  if (w.length > 4 && w.endsWith('ies')) return w.slice(0, -3) + 'y';
  if (w.length > 3 && w.endsWith('es') && !w.endsWith('ses')) return w.slice(0, -2);
  if (w.length > 3 && w.endsWith('s') && !w.endsWith('ss')) return w.slice(0, -1);
  return w;
}

function identStems(name) {
  const s = name.replace(/([a-z0-9])([A-Z])/g, '$1_$2');
  const set = new Set();
  for (const part of s.split(/[^A-Za-z0-9]+/)) {
    if (part) set.add(stem(part));
  }
  return set;
}

/**
 * Matches Python `encode_example(question_tokens, schema, tokenizer, max_seq_len=384, value_grounding=None)`.
 */
export function encodeExample(questionTokens, schema, tokenizer, maxSeqLen = 384, valueGrounding = null) {
  const inputIds = [tokenizer.clsTokenId];
  const qAnchorPos = [];
  const tAnchorPos = [];
  const cAnchorPos = [];

  const qSpans = [];
  for (const word of questionTokens) {
    let subIds = tokenizer.encodeWord(word);
    if (!subIds.length) subIds = [tokenizer.sepTokenId];
    const start = inputIds.length;
    if (start + subIds.length >= maxSeqLen - 16) break;
    qAnchorPos.push(start);
    for (const id of subIds) inputIds.push(id);
    qSpans.push([start, inputIds.length]);
  }

  while (qAnchorPos.length < questionTokens.length) {
    qAnchorPos.push(qAnchorPos.length ? qAnchorPos[qAnchorPos.length - 1] : 0);
  }

  inputIds.push(tokenizer.sepTokenId);

  for (let ti = 0; ti < schema.tables.length; ti++) {
    const table = schema.tables[ti];
    const tPos = inputIds.length;
    if (tPos >= maxSeqLen - 2) {
      tAnchorPos.push(inputIds.length - 1);
    } else {
      tAnchorPos.push(tPos);
      let tSub = tokenizer.encodeWord(table.name.replace(/_/g, ' '));
      if (!tSub.length) tSub = [tokenizer.sepTokenId];
      const keep = Math.max(1, Math.min(tSub.length, maxSeqLen - inputIds.length - 1));
      for (let i = 0; i < keep; i++) inputIds.push(tSub[i]);
    }

    const tblCols = schema.columns.filter((c) => c.table_index === ti);
    for (const col of tblCols) {
      const cPos = inputIds.length;
      if (cPos >= maxSeqLen - 2) {
        cAnchorPos.push(inputIds.length - 1);
      } else {
        cAnchorPos.push(cPos);
        let colText = `${col.col_type.toLowerCase()} ${col.name.replace(/_/g, ' ')}`;
        if (valueGrounding) {
          let hints = valueGrounding.colMatchedValues?.[col.index];
          if (!hints || !hints.length) hints = valueGrounding.colEnumHints?.[col.index];
          if (hints && hints.length) {
            const remainingCols = Math.max(1, schema.columns.length - col.index);
            const budgetLeft = maxSeqLen - 4 - inputIds.length;
            if (budgetLeft > remainingCols * 4 + 8) {
              const cleanHints = hints.slice(0, 3).map((h) => String(h).slice(0, 24));
              colText = `${colText} : ${cleanHints.join(' , ')}`;
            }
          }
        }
        let cSub = tokenizer.encodeWord(colText);
        if (!cSub.length) cSub = [tokenizer.sepTokenId];
        const keep = Math.max(1, Math.min(cSub.length, maxSeqLen - inputIds.length - 1));
        for (let i = 0; i < keep; i++) inputIds.push(cSub[i]);
      }
    }

    if (inputIds.length < maxSeqLen - 1) {
      inputIds.push(tokenizer.sepTokenId);
    }
  }

  const S = inputIds.length;
  const rel = Array.from({ length: S }, () => new Array(S).fill(0));

  // 1. Question-internal links
  for (let ia = 0; ia < qSpans.length; ia++) {
    const pa = qAnchorPos[ia];
    for (let ib = 0; ib < qSpans.length; ib++) {
      if (ia !== ib) rel[pa][qAnchorPos[ib]] = 1;
    }
  }

  // 2. Schema structure relations
  for (const col of schema.columns) {
    const cp = cAnchorPos[col.index];
    const tp = tAnchorPos[col.table_index];
    rel[tp][cp] = 2;
    rel[cp][tp] = 3;
    if (col.primary_key) rel[cp][cp] = 14;
  }
  for (const c1 of schema.columns) {
    const p1 = cAnchorPos[c1.index];
    for (const c2 of schema.columns) {
      if (c1.index !== c2.index && c1.table_index === c2.table_index) {
        rel[p1][cAnchorPos[c2.index]] = 4;
      }
    }
  }

  const fkPairs = [];
  for (const fk of schema.foreign_keys) {
    const cf = cAnchorPos[fk.from_col_index];
    const ct = cAnchorPos[fk.to_col_index];
    const tf = tAnchorPos[fk.from_table_index];
    const tt = tAnchorPos[fk.to_table_index];
    fkPairs.push([cf, ct]);
    rel[cf][ct] = 5;
    rel[ct][cf] = 6;
    rel[tf][tt] = 5;
    rel[tt][tf] = 6;
    rel[cf][cf] = 15;
  }

  // 3. Lexical / stem matching links (RAT-SQL linking)
  const qStems = questionTokens.map(stem);
  const tStems = schema.tables.map((t) => identStems(t.name));
  const cStems = schema.columns.map((c) => identStems(c.name));

  for (let qi = 0; qi < qStems.length; qi++) {
    const qs = qStems[qi];
    if (qs.length < 2) continue;
    const qp = qAnchorPos[qi];
    for (let ti = 0; ti < tStems.length; ti++) {
      if (tStems[ti].has(qs)) {
        const tp = tAnchorPos[ti];
        rel[qp][tp] = 9;
        rel[tp][qp] = 10;
      }
    }
    for (let ci = 0; ci < cStems.length; ci++) {
      const cp = cAnchorPos[ci];
      const cs = cStems[ci];
      if (cs.has(qs)) {
        rel[qp][cp] = schema.columns[ci].primary_key ? 13 : 7;
        rel[cp][qp] = 8;
      } else if (qs.length >= 4) {
        let partial = false;
        for (const s of cs) {
          if (s.length >= 4 && (s.includes(qs) || qs.includes(s))) {
            partial = true;
            break;
          }
        }
        if (partial && rel[qp][cp] === 0) {
          rel[qp][cp] = 11;
          rel[cp][qp] = 12;
        }
      }
    }
  }

  // 4. Optional DB cell-value match edges (RAT-SQL v3 / Phase 5 H8: rel 16 = q->col VAL, 17 = col->q VAL)
  if (valueGrounding && valueGrounding.qToColMatches && valueGrounding.qToColMatches.length) {
    for (const [qi, ci] of valueGrounding.qToColMatches) {
      if (qi >= 0 && qi < qAnchorPos.length && ci >= 0 && ci < cAnchorPos.length) {
        const qp = qAnchorPos[qi];
        const cp = cAnchorPos[ci];
        rel[qp][cp] = 16;
        rel[cp][qp] = 17;
        const tp = tAnchorPos[schema.columns[ci].table_index];
        if (rel[qp][tp] === 0) {
          rel[qp][tp] = 16;
          rel[tp][qp] = 17;
        }
      }
    }
  }

  return {
    inputIds,
    qAnchorPos,
    tAnchorPos,
    cAnchorPos,
    fkPairs,
    relMatrix: rel,
  };
}
