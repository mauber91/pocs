/**
 * Exact JS port of `tiny_text_to_sql/ir.py` (`parse_ir`, `normalize_literal`)
 * and `tiny_text_to_sql/compiler.py` (FK Steiner-tree join synthesizer + parameterized SQLite compiler).
 */

import { isComparableType, isNumericType } from './grammar_mask.js';

const WORD_NUMBERS = {
  zero: 0, one: 1, a: 1, an: 1, single: 1, two: 2, three: 3, four: 4, five: 5,
  six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12,
  thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17,
  eighteen: 18, nineteen: 19, twenty: 20, thirty: 30, forty: 40, fifty: 50,
  sixty: 60, seventy: 70, eighty: 80, ninety: 90, hundred: 100,
};
const TRUE_WORDS = new Set(['true', 'yes', '1', 'y', 'on']);
const FALSE_WORDS = new Set(['false', 'no', '0', 'n', 'off']);

const AGG_OPS = new Set(['NONE', 'COUNT', 'COUNT_DISTINCT', 'SUM', 'AVG', 'MIN', 'MAX']);
const COMP_OPS = new Set([
  'EQ', 'NEQ', 'LT', 'LTE', 'GT', 'GTE',
  'LIKE_CONTAINS', 'LIKE_PREFIX', 'LIKE_SUFFIX',
  'IS_NULL', 'IS_NOT_NULL', 'IN_LIST',
]);
const OP_SQL = {
  EQ: '=', NEQ: '!=', LT: '<', LTE: '<=', GT: '>', GTE: '>=',
};
const FORBIDDEN_KEYWORDS = new Set([
  'INSERT', 'UPDATE', 'DELETE', 'DROP', 'ALTER', 'CREATE', 'ATTACH', 'DETACH',
  'PRAGMA', 'REPLACE', 'VACUUM', 'REINDEX', 'TRIGGER', 'TRANSACTION', 'BEGIN',
  'COMMIT', 'ROLLBACK', 'SAVEPOINT', 'RELEASE', 'LOAD_EXTENSION',
]);

function quoteIdent(name) {
  return `"${name.replace(/"/g, '""')}"`;
}

function parseIntText(raw) {
  let cleaned = raw.trim().replace(/^[.,;:'"]+|[.,;:'"]+$/g, '').replace(/,/g, '');
  if (cleaned.startsWith('$')) cleaned = cleaned.slice(1);
  if (cleaned.endsWith('%')) cleaned = cleaned.slice(0, -1);
  const lower = cleaned.toLowerCase();
  if (lower in WORD_NUMBERS) return WORD_NUMBERS[lower];
  const parts = lower.split(/[\s-]+/).filter(Boolean);
  if (parts.length === 2 && parts[0] in WORD_NUMBERS && parts[1] in WORD_NUMBERS) {
    const a = WORD_NUMBERS[parts[0]];
    const b = WORD_NUMBERS[parts[1]];
    if (a >= 20 && b < 10) return a + b;
  }
  const n = Number(cleaned);
  if (!Number.isFinite(n) || !Number.isInteger(n)) {
    throw new Error(`Cannot parse integer from literal ${JSON.stringify(raw)}`);
  }
  return n;
}

function parseFloatText(raw) {
  let cleaned = raw.trim().replace(/^[.,;:'"]+|[.,;:'"]+$/g, '').replace(/,/g, '');
  if (cleaned.startsWith('$')) cleaned = cleaned.slice(1);
  if (cleaned.endsWith('%')) cleaned = cleaned.slice(0, -1);
  const lower = cleaned.toLowerCase();
  if (lower in WORD_NUMBERS) return WORD_NUMBERS[lower];
  const n = Number(cleaned);
  if (!Number.isFinite(n)) {
    throw new Error(`Cannot parse real number from literal ${JSON.stringify(raw)}`);
  }
  return n;
}

function normalizeLiteral(lit, questionTokens, targetType, op = null) {
  if (lit.kind === 'const') {
    if (typeof lit.value === 'boolean') {
      if (targetType === 'BOOL') return lit.value ? 1 : 0;
      if (targetType === 'TEXT') return lit.value ? 'true' : 'false';
      throw new Error(`Boolean constant cannot bind to ${targetType}`);
    }
    if (targetType === 'INT') return Math.trunc(lit.value);
    if (targetType === 'REAL') return Number(lit.value);
    if (targetType === 'BOOL' && (lit.value === 0 || lit.value === 1)) return lit.value;
    throw new Error(`Integer constant ${lit.value} cannot bind to ${targetType}`);
  }

  if (lit.start < 0 || lit.end < lit.start || lit.end >= questionTokens.length) {
    throw new Error(`Span (${lit.start}, ${lit.end}) out of bounds`);
  }
  const raw = questionTokens.slice(lit.start, lit.end + 1).join(' ');

  if (op === 'LIKE_CONTAINS') return `%${raw}%`;
  if (op === 'LIKE_PREFIX') return `${raw}%`;
  if (op === 'LIKE_SUFFIX') return `%${raw}`;

  if (targetType === 'INT') return parseIntText(raw);
  if (targetType === 'REAL') return parseFloatText(raw);
  if (targetType === 'BOOL') {
    const low = raw.trim().toLowerCase();
    if (TRUE_WORDS.has(low)) return 1;
    if (FALSE_WORDS.has(low)) return 0;
    throw new Error(`Cannot parse boolean from ${JSON.stringify(raw)}`);
  }
  if (targetType === 'DATE') {
    const cleaned = raw.trim().replace(/^[.,;:'"]+|[.,;:'"]+$/g, '');
    if (/^\d{4}-\d{2}-\d{2}$/.test(cleaned)) return cleaned;
    if (/^\d{4}$/.test(cleaned)) return `${cleaned}-01-01`;
    throw new Error(`Cannot parse ISO date from ${JSON.stringify(raw)}`);
  }
  return raw;
}

export function parseIR(tokens) {
  let i = 0;
  const n = tokens.length;
  const peek = () => (i < n ? tokens[i] : null);
  const consume = () => tokens[i++];

  if (peek() !== '<BOS>') throw new Error('Expected <BOS>');
  consume();

  const first = peek();
  if (first === '<ABSTAIN_OOS>' || first === '<ABSTAIN_AMBIG>') {
    consume();
    if (peek() !== '<EOS>') throw new Error('Expected <EOS> after abstain');
    consume();
    return {
      abstained: true,
      reason: first === '<ABSTAIN_OOS>' ? 'ABSTAIN_OOS' : 'ABSTAIN_AMBIG',
    };
  }

  let distinct = false;
  if (first === 'SELECT') {
    consume();
  } else if (first === 'SELECT_DISTINCT') {
    distinct = true;
    consume();
  } else {
    throw new Error(`Unexpected token after <BOS>: ${first}`);
  }

  const parseLit = () => {
    const t = consume();
    if (t === 'LIT_TRUE') return { kind: 'const', value: true };
    if (t === 'LIT_FALSE') return { kind: 'const', value: false };
    const mNum = /^LIT_NUM_(\d+)$/.exec(t);
    if (mNum) return { kind: 'const', value: Number(mNum[1]) };
    const mSpan = /^LIT_SPAN\((\d+),\s*(\d+)\)$/.exec(t);
    if (mSpan) return { kind: 'span', start: Number(mSpan[1]), end: Number(mSpan[2]) };
    if (t === 'LIT_SPAN') {
      const s = Number(consume());
      const e = Number(consume());
      return { kind: 'span', start: s, end: e };
    }
    throw new Error(`Invalid literal token: ${t}`);
  };

  const selectItems = [];
  while (peek() && !['VIA', 'WHERE', 'ORDER', 'LIMIT', '<EOS>'].includes(peek())) {
    const t = consume();
    if (t === 'COUNT_ALL') {
      selectItems.push({ agg: 'COUNT_ALL', colIndex: null });
    } else if (AGG_OPS.has(t)) {
      const cTok = consume();
      const m = /^@C(\d+)$/.exec(cTok);
      if (!m) throw new Error(`Expected @C<idx>, got ${cTok}`);
      selectItems.push({ agg: t, colIndex: Number(m[1]) });
    } else {
      throw new Error(`Unexpected SELECT token: ${t}`);
    }
  }
  if (!selectItems.length) throw new Error('Empty SELECT clause');

  const viaTables = [];
  const viaFks = [];
  if (peek() === 'VIA') {
    consume();
    while (peek() && !['WHERE', 'ORDER', 'LIMIT', '<EOS>'].includes(peek())) {
      const t = consume();
      const mt = /^@T(\d+)$/.exec(t);
      const mf = /^@FK(\d+)$/.exec(t);
      if (mt) viaTables.push(Number(mt[1]));
      else if (mf) viaFks.push(Number(mf[1]));
      else throw new Error(`Invalid VIA token: ${t}`);
    }
  }

  const predicates = [];
  if (peek() === 'WHERE') {
    consume();
    while (peek() && !['ORDER', 'LIMIT', '<EOS>'].includes(peek())) {
      const cTok = consume();
      const mc = /^@C(\d+)$/.exec(cTok);
      if (!mc) throw new Error(`Expected @C<idx> in WHERE, got ${cTok}`);
      const op = consume();
      if (!COMP_OPS.has(op)) throw new Error(`Invalid WHERE op: ${op}`);
      const vals = [];
      if (op === 'IS_NULL' || op === 'IS_NOT_NULL') {
        // unary
      } else if (op === 'IN_LIST') {
        while (peek() && peek() !== 'LIT_END') vals.push(parseLit());
        if (peek() !== 'LIT_END') throw new Error('Missing LIT_END');
        consume();
      } else {
        vals.push(parseLit());
      }
      predicates.push({ colIndex: Number(mc[1]), op, values: vals });
    }
  }

  const orderBy = [];
  if (peek() === 'ORDER') {
    consume();
    while (peek() && !['LIMIT', '<EOS>'].includes(peek())) {
      const t = consume();
      const ms = /^@SEL_(\d+)$/.exec(t);
      const mc = /^@C(\d+)$/.exec(t);
      const dir = consume();
      if (dir !== 'ASC' && dir !== 'DESC') throw new Error(`Invalid ORDER dir: ${dir}`);
      if (ms) orderBy.push({ direction: dir, selectIndex: Number(ms[1]), colIndex: null });
      else if (mc) orderBy.push({ direction: dir, selectIndex: null, colIndex: Number(mc[1]) });
      else throw new Error(`Invalid ORDER target: ${t}`);
    }
  }

  let limit = null;
  if (peek() === 'LIMIT') {
    consume();
    limit = parseLit();
  }

  if (peek() !== '<EOS>') throw new Error(`Expected <EOS>, got ${peek()}`);
  consume();

  return {
    abstained: false,
    distinct,
    selectItems,
    viaTables,
    viaFks,
    predicates,
    orderBy,
    limit,
  };
}

function isAcyclic(edges) {
  const parent = new Map();
  const find = (x) => {
    let cur = x;
    while ((parent.get(cur) ?? cur) !== cur) {
      const p = parent.get(cur);
      parent.set(cur, parent.get(p) ?? p);
      cur = parent.get(cur);
    }
    return cur;
  };
  for (const e of edges) {
    const ra = find(e.from_table_index);
    const rb = find(e.to_table_index);
    if (ra === rb) return false;
    parent.set(ra, rb);
  }
  return true;
}

function isValidSteinerTree(edges, terminals) {
  if (!isAcyclic(edges)) return false;
  const nodes = new Set();
  const adj = new Map();
  for (const e of edges) {
    const u = e.from_table_index;
    const v = e.to_table_index;
    nodes.add(u);
    nodes.add(v);
    if (!adj.has(u)) adj.set(u, []);
    if (!adj.has(v)) adj.set(v, []);
    adj.get(u).push(v);
    adj.get(v).push(u);
  }
  for (const t of terminals) {
    if (!nodes.has(t)) return false;
  }
  if (edges.length !== nodes.size - 1) return false;
  const start = terminals.values().next().value;
  const seen = new Set([start]);
  const q = [start];
  while (q.length) {
    const u = q.shift();
    for (const v of adj.get(u) ?? []) {
      if (!seen.has(v)) {
        seen.add(v);
        q.push(v);
      }
    }
  }
  return seen.size === nodes.size;
}

function* combinations(arr, k, start = 0, chosen = []) {
  if (chosen.length === k) {
    yield [...chosen];
    return;
  }
  for (let i = start; i <= arr.length - (k - chosen.length); i++) {
    chosen.push(arr[i]);
    yield* combinations(arr, k, i + 1, chosen);
    chosen.pop();
  }
}

function synthesizeJoinTree(schema, requiredTables, viaTables, viaFks) {
  const terminals = new Set([...requiredTables, ...viaTables]);
  const explicitFkSet = new Set(viaFks);
  for (const fkIdx of explicitFkSet) {
    if (fkIdx < 0 || fkIdx >= schema.foreign_keys.length) {
      throw new Error(`FK pointer @FK${fkIdx} out of bounds`);
    }
    const fk = schema.foreign_keys[fkIdx];
    terminals.add(fk.from_table_index);
    terminals.add(fk.to_table_index);
  }

  if (terminals.size === 0) {
    if (schema.tables.length === 1) return [0, []];
    throw new Error('AMBIGUOUS_JOIN_PATH: Query references no tables on a multi-table schema');
  }
  if (terminals.size === 1) {
    return [terminals.values().next().value, []];
  }

  const candidateFks = schema.foreign_keys.filter((fk) => fk.from_table_index !== fk.to_table_index);
  const forcedFks = candidateFks.filter((fk) => explicitFkSet.has(fk.index));
  const optionalFks = candidateFks.filter((fk) => !explicitFkSet.has(fk.index));
  if (!isAcyclic(forcedFks)) throw new Error('AMBIGUOUS_JOIN_PATH: VIA FKs form a cycle');

  const startK = Math.max(terminals.size - 1, forcedFks.length);
  const maxK = Math.min(schema.tables.length - 1, candidateFks.length);
  let bestTrees = [];

  for (let k = startK; k <= maxK; k++) {
    const needOpt = k - forcedFks.length;
    if (needOpt < 0 || needOpt > optionalFks.length) continue;
    const foundAtK = [];
    for (const combo of combinations(optionalFks, needOpt)) {
      const edges = [...forcedFks, ...combo];
      if (isValidSteinerTree(edges, terminals)) {
        foundAtK.push(edges.map((e) => e.index).sort((a, b) => a - b));
        if (foundAtK.length > 1) break;
      }
    }
    if (foundAtK.length) {
      bestTrees = foundAtK;
      break;
    }
  }

  if (!bestTrees.length) throw new Error('NO_JOIN_PATH: No FK join path connects required tables');
  if (bestTrees.length > 1) throw new Error('AMBIGUOUS_JOIN_PATH: Multiple minimum FK join paths');

  const chosenSet = new Set(bestTrees[0]);
  const chosenFks = candidateFks.filter((fk) => chosenSet.has(fk.index));
  const root = requiredTables.size ? Math.min(...requiredTables) : Math.min(...terminals);
  const adj = new Map();
  for (const fk of chosenFks) {
    if (!adj.has(fk.from_table_index)) adj.set(fk.from_table_index, []);
    if (!adj.has(fk.to_table_index)) adj.set(fk.to_table_index, []);
    adj.get(fk.from_table_index).push([fk.to_table_index, fk]);
    adj.get(fk.to_table_index).push([fk.from_table_index, fk]);
  }
  for (const nbrs of adj.values()) {
    nbrs.sort((a, b) => a[0] - b[0] || a[1].index - b[1].index);
  }

  const visited = new Set([root]);
  const queue = [root];
  const joinPlan = [];
  while (queue.length) {
    const curr = queue.shift();
    for (const [nxt, fk] of adj.get(curr) ?? []) {
      if (!visited.has(nxt)) {
        visited.add(nxt);
        joinPlan.push([nxt, fk]);
        queue.push(nxt);
      }
    }
  }
  return [root, joinPlan];
}

function validateReadonlySqlPolicy(sql) {
  const s = sql.trim();
  const upper = s.toUpperCase();
  if (!upper.startsWith('SELECT ') && !upper.startsWith('WITH ')) {
    throw new Error('POLICY_VIOLATION: Only SELECT queries allowed');
  }
  // Strip single/double quoted segments before keyword scan
  const stripped = s.replace(/'(?:''|[^'])*'|"(?:""|[^"])*"/g, ' ');
  const body = stripped.endsWith(';') ? stripped.slice(0, -1) : stripped;
  if (body.includes(';')) throw new Error('POLICY_VIOLATION: Multi-statement SQL blocked');
  for (const tok of body.toUpperCase().match(/\b[A-Z_]+\b/g) ?? []) {
    if (FORBIDDEN_KEYWORDS.has(tok)) {
      throw new Error(`POLICY_VIOLATION: Forbidden keyword ${tok}`);
    }
  }
}

export function compileIR(program, schema, questionTokens) {
  if (program.abstained) {
    return { abstained: true, abstainReason: program.reason, sql: null, params: [] };
  }

  const requiredTables = new Set();
  const qualifyCol = (ci) => {
    const col = schema.columns[ci];
    return `${quoteIdent(col.table_name)}.${quoteIdent(col.name)}`;
  };

  for (const ti of program.viaTables) {
    if (ti < 0 || ti >= schema.tables.length) throw new Error(`VIA @T${ti} out of bounds`);
  }

  let hasAggregate = false;
  const bareSelectCols = [];
  const selectExprs = [];
  const selectAliases = [];

  for (let idx = 0; idx < program.selectItems.length; idx++) {
    const item = program.selectItems[idx];
    if (item.agg === 'COUNT_ALL') {
      hasAggregate = true;
      const alias = `agg_${idx}`;
      selectExprs.push(`COUNT(*) AS ${quoteIdent(alias)}`);
      selectAliases.push(alias);
      continue;
    }
    const col = schema.columns[item.colIndex];
    if (!col) throw new Error(`SELECT @C${item.colIndex} out of bounds`);
    requiredTables.add(col.table_index);
    const qcol = qualifyCol(item.colIndex);

    if (item.agg === 'NONE') {
      bareSelectCols.push(item.colIndex);
      selectExprs.push(qcol);
      selectAliases.push(null);
    } else {
      hasAggregate = true;
      if ((item.agg === 'SUM' || item.agg === 'AVG') && !isNumericType(col.col_type)) {
        throw new Error(`TYPE_MISMATCH: ${item.agg} on ${col.col_type}`);
      }
      if ((item.agg === 'MIN' || item.agg === 'MAX') && !isComparableType(col.col_type)) {
        throw new Error(`TYPE_MISMATCH: ${item.agg} on ${col.col_type}`);
      }
      const alias = `agg_${idx}`;
      if (item.agg === 'COUNT_DISTINCT') {
        selectExprs.push(`COUNT(DISTINCT ${qcol}) AS ${quoteIdent(alias)}`);
      } else {
        selectExprs.push(`${item.agg}(${qcol}) AS ${quoteIdent(alias)}`);
      }
      selectAliases.push(alias);
    }
  }

  const whereClauses = [];
  const params = [];
  for (const pred of program.predicates) {
    const col = schema.columns[pred.colIndex];
    if (!col) throw new Error(`WHERE @C${pred.colIndex} out of bounds`);
    requiredTables.add(col.table_index);
    const qcol = qualifyCol(pred.colIndex);

    if (pred.op === 'IS_NULL') {
      whereClauses.push(`${qcol} IS NULL`);
    } else if (pred.op === 'IS_NOT_NULL') {
      whereClauses.push(`${qcol} IS NOT NULL`);
    } else if (pred.op.startsWith('LIKE_')) {
      if (col.col_type !== 'TEXT') throw new Error(`TYPE_MISMATCH: LIKE on ${col.col_type}`);
      const bound = normalizeLiteral(pred.values[0], questionTokens, col.col_type, pred.op);
      whereClauses.push(`${qcol} LIKE ?`);
      params.push(bound);
    } else if (pred.op === 'IN_LIST') {
      const ph = [];
      for (const lit of pred.values) {
        params.push(normalizeLiteral(lit, questionTokens, col.col_type, pred.op));
        ph.push('?');
      }
      whereClauses.push(`${qcol} IN (${ph.join(', ')})`);
    } else {
      if (['LT', 'LTE', 'GT', 'GTE'].includes(pred.op) && !isComparableType(col.col_type)) {
        throw new Error(`TYPE_MISMATCH: ${pred.op} on ${col.col_type}`);
      }
      const bound = normalizeLiteral(pred.values[0], questionTokens, col.col_type, pred.op);
      const collate = col.col_type === 'TEXT' && (pred.op === 'EQ' || pred.op === 'NEQ') ? ' COLLATE NOCASE' : '';
      whereClauses.push(`${qcol} ${OP_SQL[pred.op]} ?${collate}`);
      params.push(bound);
    }
  }

  const groupByCols = [];
  if (hasAggregate && bareSelectCols.length) {
    const seen = new Set();
    for (const ci of bareSelectCols) {
      if (!seen.has(ci)) {
        seen.add(ci);
        groupByCols.push(ci);
      }
    }
  }

  const orderClauses = [];
  for (const o of program.orderBy) {
    if (o.selectIndex !== null) {
      const alias = selectAliases[o.selectIndex];
      const targetExpr = alias ? quoteIdent(alias) : selectExprs[o.selectIndex];
      orderClauses.push(`${targetExpr} ${o.direction}`);
    } else {
      const col = schema.columns[o.colIndex];
      if (!col) throw new Error(`ORDER @C${o.colIndex} out of bounds`);
      requiredTables.add(col.table_index);
      if (hasAggregate && !groupByCols.includes(o.colIndex)) {
        throw new Error('INVALID_ORDER_BY_AGG');
      }
      orderClauses.push(`${qualifyCol(o.colIndex)} ${o.direction}`);
    }
  }

  let limitVal = null;
  if (program.limit !== null) {
    const rawLimit = normalizeLiteral(program.limit, questionTokens, 'INT');
    if (!Number.isInteger(rawLimit) || rawLimit < 1) throw new Error(`INVALID_LIMIT: ${rawLimit}`);
    limitVal = rawLimit;
  }

  const [rootIdx, joinPlan] = synthesizeJoinTree(
    schema,
    requiredTables,
    program.viaTables,
    program.viaFks
  );

  const selectKw = program.distinct ? 'SELECT DISTINCT' : 'SELECT';
  const sqlParts = [
    `${selectKw} ${selectExprs.join(', ')}`,
    `FROM ${quoteIdent(schema.tables[rootIdx].name)}`,
  ];
  for (const [joinedIdx, fk] of joinPlan) {
    const joinedName = schema.tables[joinedIdx].name;
    const leftRef = `${quoteIdent(fk.from_table)}.${quoteIdent(fk.from_column)}`;
    const rightRef = `${quoteIdent(fk.to_table)}.${quoteIdent(fk.to_column)}`;
    sqlParts.push(`INNER JOIN ${quoteIdent(joinedName)} ON ${leftRef} = ${rightRef}`);
  }
  if (whereClauses.length) sqlParts.push('WHERE ' + whereClauses.join(' AND '));
  if (groupByCols.length) sqlParts.push('GROUP BY ' + groupByCols.map(qualifyCol).join(', '));
  if (orderClauses.length) sqlParts.push('ORDER BY ' + orderClauses.join(', '));
  if (limitVal !== null) {
    sqlParts.push('LIMIT ?');
    params.push(limitVal);
  }

  const sql = sqlParts.join('\n') + ';';
  validateReadonlySqlPolicy(sql);
  return { abstained: false, abstainReason: null, sql, params };
}

/**
 * Decode IEEE 754 binary16 array (Uint16Array) into Float32Array (zero dependencies, Baseline universal).
 */
export function float16ToFloat32Array(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
      out[i] = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    } else if (e === 0x1f) {
      out[i] = f ? NaN : (s ? -Infinity : Infinity);
    } else {
      out[i] = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
    }
  }
  return out;
}
