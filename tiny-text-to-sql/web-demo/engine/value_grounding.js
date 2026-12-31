/**
 * Exact JS port of `tiny_text_to_sql/value_grounding.py` (Phase 5 / H8).
 * Extracts distinct cell values directly from an in-browser `sql.js` SQLite Database
 * (<2 ms, cached per DB), matches question 1..3-grams against actual DB cell values,
 * detects compact enum columns, and provides canonical DB value snapping.
 */

const STOPWORDS = new Set([
  'the', 'a', 'an', 'of', 'in', 'on', 'to', 'for', 'with', 'by', 'at', 'from',
  'is', 'are', 'was', 'were', 'be', 'been', 'being', 'and', 'or', 'not', 'no',
  'all', 'any', 'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why',
  'how', 'many', 'much', 'show', 'list', 'find', 'get', 'give', 'me', 'tell',
  'return', 'select', 'display', 'print', 'that', 'this', 'these', 'those',
  'have', 'has', 'had', 'do', 'does', 'did', 'can', 'could', 'would', 'should',
  'name', 'names', 'number', 'count', 'average', 'avg', 'total', 'sum', 'max',
  'maximum', 'min', 'minimum', 'most', 'least', 'highest', 'lowest', 'largest',
  'smallest', 'biggest', 'oldest', 'youngest', 'newest', 'first', 'last', 'top',
  'order', 'ordered', 'sort', 'sorted', 'ascending', 'descending', 'each', 'per',
  'every', 'than', 'more', 'less', 'greater', 'fewer', 'higher', 'lower', 'over',
  'under', 'above', 'below', 'between', 'after', 'before', 'during', 'since',
  'different', 'distinct', 'unique', 'their', 'there', 'them', 'they', 'it',
  'its', 'also', 'only', 'both', 'one', 'two', 'three', 'four', 'five', 'id',
  'ids', 'type', 'types', 'year', 'years', 'date', 'time', 'age', 'ages',
]);

function normText(s) {
  return String(s).toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim().replace(/\s+/g, ' ');
}

function stemWord(w) {
  w = String(w).toLowerCase().replace(/^_+|_+$/g, '');
  if (w.length > 4 && w.endsWith('ies')) return w.slice(0, -3) + 'y';
  if (w.length > 4 && w.endsWith('ses')) return w.slice(0, -2);
  if (w.length > 3 && w.endsWith('es') && !w.endsWith('ees')) return w.slice(0, -2);
  if (w.length > 3 && w.endsWith('s') && !w.endsWith('ss')) return w.slice(0, -1);
  return w;
}

function stemPhrase(s) {
  const norm = normText(s);
  if (!norm) return [];
  return norm.split(' ').map(stemWord);
}

function cleanCellStr(v) {
  if (v === null || v === undefined) return null;
  let s;
  if (v instanceof Uint8Array) {
    s = new TextDecoder('utf-8', { fatal: false }).decode(v).trim();
  } else if (typeof v === 'boolean') {
    s = v ? 'true' : 'false';
  } else {
    s = String(v).trim();
  }
  if (!s || s.length > 48) return null;
  return s;
}

function buildColInfo(colIndex, tableName, colName, colType, rawVals) {
  const distinct = [];
  const exactMap = new Map();
  const stemMap = new Map();
  const tokenIndex = new Map();

  for (const rv of rawVals) {
    const s = cleanCellStr(rv);
    if (s === null) continue;
    distinct.push(s);
    const norm = normText(s);
    if (norm && !exactMap.has(norm)) exactMap.set(norm, s);
    if (colType === 'TEXT') {
      const st = stemPhrase(s);
      const stKey = st.join('\u0001');
      if (st.length && !stemMap.has(stKey)) stemMap.set(stKey, s);
      if (st.length > 1 && st.length <= 6) {
        const uniq = new Set(st);
        for (const tok of uniq) {
          if (tok.length >= 4 && !STOPWORDS.has(tok)) {
            let lst = tokenIndex.get(tok);
            if (!lst) {
              lst = [];
              tokenIndex.set(tok, lst);
            }
            if (lst.length < 5 && !lst.includes(s)) lst.push(s);
          }
        }
      }
    }
  }

  let enumValues = [];
  if ((colType === 'TEXT' || colType === 'BOOL') && distinct.length >= 2 && distinct.length <= 6) {
    if (distinct.every((v) => v.length <= 18)) {
      enumValues = [...distinct].sort((a, b) => a.length - b.length || a.toLowerCase().localeCompare(b.toLowerCase()));
    }
  }

  return {
    colIndex,
    tableName,
    colName,
    colType,
    distinctValues: distinct,
    exactMap,
    stemMap,
    tokenIndex,
    enumValues,
  };
}

/**
 * Build a `DBValueIndex` from an active `sql.js` Database instance and a schema JSON object.
 */
export function buildDbValueIndexFromSqlJs(dbId, sqlJsDb, schema, maxDistinctPerCol = 2500) {
  const columns = new Map();
  const fkFromCols = new Set((schema.foreign_keys || []).map((fk) => fk.from_col_index));

  const actualTables = new Map();
  const tblRes = sqlJsDb.exec("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')");
  if (tblRes.length) {
    for (const row of tblRes[0].values) {
      const name = String(row[0]);
      actualTables.set(name.toLowerCase(), name);
    }
  }

  const actualColsByTbl = new Map();
  for (const [tl, tActual] of actualTables.entries()) {
    const colMap = new Map();
    try {
      const cRes = sqlJsDb.exec(`PRAGMA table_info("${tActual}")`);
      if (cRes.length) {
        for (const row of cRes[0].values) {
          const cn = String(row[1]);
          colMap.set(cn.toLowerCase(), cn);
        }
      }
    } catch {
      // ignore
    }
    actualColsByTbl.set(tl, colMap);
  }

  for (const col of schema.columns) {
    const ct = col.col_type.toUpperCase();
    if (ct === 'REAL') continue;
    if (ct === 'INT' && (col.primary_key || fkFromCols.has(col.index))) continue;

    const tblName = schema.tables[col.table_index].name;
    const tActual = actualTables.get(tblName.toLowerCase());
    if (!tActual) continue;
    const cActual = actualColsByTbl.get(tblName.toLowerCase())?.get(col.name.toLowerCase());
    if (!cActual) continue;

    let rawVals = [];
    try {
      const q = `SELECT DISTINCT "${cActual}" FROM "${tActual}" WHERE "${cActual}" IS NOT NULL LIMIT ${maxDistinctPerCol}`;
      const res = sqlJsDb.exec(q);
      if (res.length) rawVals = res[0].values.map((r) => r[0]);
    } catch {
      rawVals = [];
    }

    const info = buildColInfo(col.index, tblName, col.name, ct, rawVals);
    if (info.distinctValues.length) columns.set(col.index, info);
  }

  return { dbId, columns };
}

/**
 * Serialize a `DBValueIndex` match result into a plain structured-cloneable object
 * suitable for `worker.postMessage` (and identical to Python `ValueGroundingResult`).
 */
export function matchQuestionToDb(
  questionTokens,
  schema,
  dbIndex,
  maxValsPerCol = 2,
  maxEnumVals = 3,
  includeEnums = true
) {
  if (!dbIndex || !dbIndex.columns) {
    return { colMatchedValues: {}, colEnumHints: {}, qToColMatches: [] };
  }

  const nQ = questionTokens.length;
  const qRaw = questionTokens.map(String);
  const qNorm = qRaw.map(normText);
  const qStems = qNorm.map((t) => (t ? stemWord(t) : ''));

  // colIdx -> Map(canonicalVal -> { prio, nlen, qIdxs })
  const colMatches = new Map();
  const record = (ci, val, prio, nlen, qIdxs) => {
    let bucket = colMatches.get(ci);
    if (!bucket) {
      bucket = new Map();
      colMatches.set(ci, bucket);
    }
    const prev = bucket.get(val);
    if (!prev || prio > prev.prio || (prio === prev.prio && nlen > prev.nlen)) {
      bucket.set(val, { prio, nlen, qIdxs });
    }
  };

  for (const nlen of [3, 2, 1]) {
    for (let start = 0; start <= nQ - nlen; start++) {
      const toksN = [];
      let empty = false;
      for (let k = start; k < start + nlen; k++) {
        if (!qNorm[k]) {
          empty = true;
          break;
        }
        toksN.push(qNorm[k]);
      }
      if (empty) continue;
      const phraseNorm = toksN.join(' ');
      let isPureNum = false;

      if (nlen === 1) {
        const w = toksN[0];
        const rawW = qRaw[start];
        if (STOPWORDS.has(w)) continue;
        if (w.length < 2 && !(rawW.length === 1 && rawW >= 'A' && rawW <= 'Z')) continue;
        isPureNum = /^\d+$/.test(w);
      } else {
        if (toksN.every((t) => STOPWORDS.has(t))) continue;
      }

      const phraseStemKey = [];
      for (let k = start; k < start + nlen; k++) phraseStemKey.push(qStems[k]);
      const stKey = phraseStemKey.join('\u0001');
      const qIdxs = [];
      for (let k = start; k < start + nlen; k++) qIdxs.push(k);

      for (const [ci, info] of dbIndex.columns.entries()) {
        if (isPureNum && info.colType !== 'TEXT') {
          if (!(phraseNorm.length === 4 && (phraseNorm.startsWith('19') || phraseNorm.startsWith('20')))) {
            continue;
          }
        }
        const exactVal = info.exactMap.get(phraseNorm);
        if (exactVal !== undefined) {
          record(ci, exactVal, 3, nlen, qIdxs);
          continue;
        }
        if (info.colType === 'TEXT' && (nlen >= 2 || phraseNorm.length >= 3)) {
          const stemVal = info.stemMap.get(stKey);
          if (stemVal !== undefined) {
            record(ci, stemVal, 2, nlen, qIdxs);
            continue;
          }
        }
        if (nlen === 1 && info.colType === 'TEXT' && !isPureNum && phraseStemKey[0].length >= 4) {
          const hits = info.tokenIndex.get(phraseStemKey[0]);
          if (hits && hits.length <= 3) {
            for (const hv of hits.slice(0, maxValsPerCol)) {
              record(ci, hv, 1, 1, qIdxs);
            }
          }
        }
      }
    }
  }

  const colMatchedValues = {};
  for (const [ci, bucket] of colMatches.entries()) {
    const ranked = [...bucket.entries()].sort((a, b) => {
      if (b[1].prio !== a[1].prio) return b[1].prio - a[1].prio;
      if (b[1].nlen !== a[1].nlen) return b[1].nlen - a[1].nlen;
      if (a[0].length !== b[0].length) return a[0].length - b[0].length;
      return a[0].toLowerCase().localeCompare(b[0].toLowerCase());
    });
    colMatchedValues[ci] = ranked.slice(0, maxValsPerCol).map((kv) => kv[0]);
  }

  const colEnumHints = {};
  if (includeEnums) {
    for (const [ci, info] of dbIndex.columns.entries()) {
      if (colMatchedValues[ci]) continue;
      if (info.enumValues.length) {
        colEnumHints[ci] = info.enumValues.slice(0, maxEnumVals);
      }
    }
  }

  const edgeSet = new Set();
  for (const [ci, bucket] of colMatches.entries()) {
    const topVals = new Set(colMatchedValues[ci] || []);
    for (const [val, info] of bucket.entries()) {
      if (topVals.has(val) && (info.prio >= 2 || (info.prio === 1 && bucket.size === 1))) {
        for (const qi of info.qIdxs) edgeSet.add(`${qi}:${ci}`);
      }
    }
  }
  const qToColMatches = [...edgeSet]
    .map((s) => s.split(':').map(Number))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  return { colMatchedValues, colEnumHints, qToColMatches };
}
