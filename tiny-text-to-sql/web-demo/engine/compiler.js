/**
 * Exact JS port of `tiny_text_to_sql/ir.py` (`parse_ir`, `normalize_literal`)
 * and `tiny_text_to_sql/compiler.py` (Pointer-IR v1.1 & v1.2 Tier-1.5 compiler).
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
const ORDER_AGG_OPS = new Set(['COUNT', 'COUNT_DISTINCT', 'SUM', 'AVG', 'MIN', 'MAX']);
const ARITH_OPS = new Set(['EXPR_ADD', 'EXPR_SUB', 'EXPR_MUL', 'EXPR_DIV']);
const SET_OPS = new Set(['UNION', 'INTERSECT', 'EXCEPT']);
const COMP_OPS = new Set([
  'EQ', 'NEQ', 'LT', 'LTE', 'GT', 'GTE',
  'LIKE_CONTAINS', 'LIKE_PREFIX', 'LIKE_SUFFIX', 'NOT_LIKE_CONTAINS',
  'IS_NULL', 'IS_NOT_NULL', 'IN_LIST', 'NOT_IN_LIST', 'IN_SUBQ', 'NOT_IN_SUBQ',
]);
const SCALAR_COMP_OPS = new Set(['EQ', 'NEQ', 'LT', 'LTE', 'GT', 'GTE']);
const OP_SQL = {
  EQ: '=', NEQ: '!=', LT: '<', LTE: '<=', GT: '>', GTE: '>=',
  LIKE_CONTAINS: 'LIKE', LIKE_PREFIX: 'LIKE', LIKE_SUFFIX: 'LIKE', NOT_LIKE_CONTAINS: 'NOT LIKE',
};
const ARITH_SQL = { EXPR_ADD: '+', EXPR_SUB: '-', EXPR_MUL: '*', EXPR_DIV: '/' };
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

  if (op === 'LIKE_CONTAINS' || op === 'NOT_LIKE_CONTAINS') return `%${raw}%`;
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

  const parseSimpleAggOperand = () => {
    const t = consume();
    if (t === 'COUNT_ALL') return { agg: 'COUNT_ALL', colIndex: null };
    if (AGG_OPS.has(t)) {
      const cTok = consume();
      const m = /^@C(\d+)$/.exec(cTok);
      if (!m) throw new Error(`Expected @C<idx>, got ${cTok}`);
      return { agg: t, colIndex: Number(m[1]) };
    }
    throw new Error(`Unexpected agg operand token: ${t}`);
  };

  const parseBlock = (isSubquery = false) => {
    const stopSet = isSubquery ? new Set(['END_SUBQ']) : new Set(['UNION', 'INTERSECT', 'EXCEPT', '<EOS>']);
    let distinct = false;
    const hdr = consume();
    if (hdr === 'SELECT_DISTINCT') distinct = true;
    else if (hdr !== 'SELECT') throw new Error(`Expected SELECT/SELECT_DISTINCT, got ${hdr}`);

    const selectItems = [];
    const selStops = new Set(['VIA', 'WHERE', 'GROUP', 'HAVING', 'ORDER', 'LIMIT', ...stopSet]);
    while (peek() && !selStops.has(peek())) {
      if (ARITH_OPS.has(peek())) {
        const arithOp = consume();
        const lhs = parseSimpleAggOperand();
        const rhs = parseSimpleAggOperand();
        selectItems.push({
          agg: lhs.agg,
          colIndex: lhs.colIndex,
          arithOp,
          rhsAgg: rhs.agg,
          rhsColIndex: rhs.colIndex,
        });
      } else {
        const opnd = parseSimpleAggOperand();
        selectItems.push({ agg: opnd.agg, colIndex: opnd.colIndex, arithOp: null, rhsAgg: null, rhsColIndex: null });
      }
    }
    if (!selectItems.length) throw new Error('Empty SELECT clause');

    const viaTables = [];
    const viaFks = [];
    const leftJoinTables = [];
    const viaStops = new Set(['WHERE', 'GROUP', 'HAVING', 'ORDER', 'LIMIT', ...stopSet]);
    if (peek() === 'VIA') {
      consume();
      while (peek() && !viaStops.has(peek())) {
        const t = consume();
        if (t === 'LEFT_JOIN') {
          const tt = consume();
          const mt = /^@T(\d+)$/.exec(tt);
          if (!mt) throw new Error(`Expected @T<idx> after LEFT_JOIN, got ${tt}`);
          leftJoinTables.push(Number(mt[1]));
          continue;
        }
        const mt = /^@T(\d+)$/.exec(t);
        const mf = /^@FK(\d+)$/.exec(t);
        if (mt) viaTables.push(Number(mt[1]));
        else if (mf) viaFks.push(Number(mf[1]));
        else throw new Error(`Invalid VIA token: ${t}`);
      }
    }

    const predicates = [];
    const whereStops = new Set(['GROUP', 'HAVING', 'ORDER', 'LIMIT', ...stopSet]);
    if (peek() === 'WHERE') {
      consume();
      while (peek() && !whereStops.has(peek())) {
        let connector = 'AND';
        if (peek() === 'OR') {
          consume();
          connector = 'OR';
        }
        const cTok = consume();
        const mc = /^@C(\d+)$/.exec(cTok);
        if (!mc) throw new Error(`Expected @C<idx> in WHERE, got ${cTok}`);
        const op = consume();
        if (!COMP_OPS.has(op)) throw new Error(`Invalid WHERE op: ${op}`);
        const vals = [];
        let subquery = null;
        if (op === 'IS_NULL' || op === 'IS_NOT_NULL') {
          // unary
        } else if (op === 'IN_SUBQ' || op === 'NOT_IN_SUBQ') {
          subquery = parseBlock(true);
          if (peek() !== 'END_SUBQ') throw new Error(`Missing END_SUBQ, got ${peek()}`);
          consume();
        } else if (op === 'IN_LIST' || op === 'NOT_IN_LIST') {
          while (peek() && peek() !== 'LIT_END') vals.push(parseLit());
          if (peek() !== 'LIT_END') throw new Error('Missing LIT_END');
          consume();
        } else if (peek() === 'SUBQ') {
          consume();
          subquery = parseBlock(true);
          if (peek() !== 'END_SUBQ') throw new Error(`Missing END_SUBQ, got ${peek()}`);
          consume();
        } else {
          vals.push(parseLit());
        }
        predicates.push({ colIndex: Number(mc[1]), op, values: vals, connector, subquery });
      }
    }

    const groupBy = [];
    const groupStops = new Set(['HAVING', 'ORDER', 'LIMIT', ...stopSet]);
    if (peek() === 'GROUP') {
      consume();
      while (peek() && !groupStops.has(peek())) {
        const cTok = consume();
        const mc = /^@C(\d+)$/.exec(cTok);
        if (!mc) throw new Error(`Expected @C<idx> in GROUP, got ${cTok}`);
        groupBy.push(Number(mc[1]));
      }
    }

    const having = [];
    const havingStops = new Set(['ORDER', 'LIMIT', ...stopSet]);
    if (peek() === 'HAVING') {
      consume();
      while (peek() && !havingStops.has(peek())) {
        let connector = 'AND';
        if (peek() === 'OR') {
          consume();
          connector = 'OR';
        }
        const opnd = parseSimpleAggOperand();
        const op = consume();
        if (!SCALAR_COMP_OPS.has(op)) throw new Error(`Invalid HAVING op: ${op}`);
        const value = parseLit();
        having.push({ agg: opnd.agg, colIndex: opnd.colIndex, op, value, connector });
      }
    }

    const orderBy = [];
    const orderStops = new Set(['LIMIT', ...stopSet]);
    if (peek() === 'ORDER') {
      consume();
      while (peek() && !orderStops.has(peek())) {
        const t = consume();
        if (t === 'COUNT_ALL') {
          const dir = consume();
          orderBy.push({ direction: dir, selectIndex: null, colIndex: null, agg: 'COUNT_ALL' });
          continue;
        }
        if (ORDER_AGG_OPS.has(t)) {
          const cTok = consume();
          const mc = /^@C(\d+)$/.exec(cTok);
          if (!mc) throw new Error(`Expected @C<idx> after ORDER ${t}, got ${cTok}`);
          const dir = consume();
          orderBy.push({ direction: dir, selectIndex: null, colIndex: Number(mc[1]), agg: t });
          continue;
        }
        const ms = /^@SEL_(\d+)$/.exec(t);
        const mc = /^@C(\d+)$/.exec(t);
        const dir = consume();
        if (dir !== 'ASC' && dir !== 'DESC') throw new Error(`Invalid ORDER dir: ${dir}`);
        if (ms) orderBy.push({ direction: dir, selectIndex: Number(ms[1]), colIndex: null, agg: null });
        else if (mc) orderBy.push({ direction: dir, selectIndex: null, colIndex: Number(mc[1]), agg: null });
        else throw new Error(`Invalid ORDER target: ${t}`);
      }
    }

    let limit = null;
    if (peek() === 'LIMIT') {
      consume();
      limit = parseLit();
    }

    return {
      abstained: false,
      compound: false,
      distinct,
      selectItems,
      viaTables,
      viaFks,
      leftJoinTables,
      predicates,
      groupBy,
      having,
      orderBy,
      limit,
    };
  };

  const left = parseBlock(false);
  if (SET_OPS.has(peek())) {
    const setOp = consume();
    const right = parseBlock(false);
    if (peek() !== '<EOS>') throw new Error(`Expected <EOS>, got ${peek()}`);
    consume();
    return { abstained: false, compound: true, setOp, left, right };
  }

  if (peek() !== '<EOS>') throw new Error(`Expected <EOS>, got ${peek()}`);
  consume();
  return left;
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

function synthesizeJoinTree(schema, requiredTables, viaTables, viaFks, leftJoinTables = []) {
  const leftSet = new Set(leftJoinTables);
  const terminals = new Set([...requiredTables, ...viaTables, ...leftSet]);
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
  const nonLeftReq = [...requiredTables].filter((t) => !leftSet.has(t));
  const nonLeftTerm = [...terminals].filter((t) => !leftSet.has(t));
  const root = nonLeftReq.length
    ? Math.min(...nonLeftReq)
    : nonLeftTerm.length
      ? Math.min(...nonLeftTerm)
      : requiredTables.size
        ? Math.min(...requiredTables)
        : Math.min(...terminals);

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
  const queue = [[root, false]];
  const joinPlan = [];
  while (queue.length) {
    const [curr, parentIsLeft] = queue.shift();
    for (const [nxt, fk] of adj.get(curr) ?? []) {
      if (!visited.has(nxt)) {
        visited.add(nxt);
        const isLeft = parentIsLeft || leftSet.has(nxt);
        joinPlan.push([nxt, fk, isLeft]);
        queue.push([nxt, isLeft]);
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
  const stripped = s.replace(/'(?:''|[^'])*'|"(?:""|[^"])*"/g, ' ');
  const body = stripped.endsWith(';') ? stripped.slice(0, -1) : stripped;
  if (body.includes(';')) throw new Error('POLICY_VIOLATION: Multi-statement SQL blocked');
  for (const tok of body.toUpperCase().match(/\b[A-Z_]+\b/g) ?? []) {
    if (FORBIDDEN_KEYWORDS.has(tok)) {
      throw new Error(`POLICY_VIOLATION: Forbidden keyword ${tok}`);
    }
  }
}

function compileQueryBlock(program, schema, questionTokens, params, isSubquery = false) {
  if (isSubquery && program.selectItems.length !== 1) {
    throw new Error('POLICY_VIOLATION: Subquery must select 1 column');
  }
  const requiredTables = new Set();
  const qualifyCol = (ci) => {
    const col = schema.columns[ci];
    return `${quoteIdent(col.table_name)}.${quoteIdent(col.name)}`;
  };

  for (const ti of [...program.viaTables, ...(program.leftJoinTables || [])]) {
    if (ti < 0 || ti >= schema.tables.length) throw new Error(`VIA @T${ti} out of bounds`);
  }

  const renderSimple = (agg, colIndex, requireNumeric = false) => {
    if (agg === 'COUNT_ALL') return ['COUNT(*)', true, null];
    const col = schema.columns[colIndex];
    if (!col) throw new Error(`Column @C${colIndex} out of bounds`);
    requiredTables.add(col.table_index);
    const qcol = qualifyCol(colIndex);
    if (agg === 'NONE') {
      if (requireNumeric && !isNumericType(col.col_type)) throw new Error(`TYPE_MISMATCH: arith on ${col.col_type}`);
      return [qcol, false, colIndex];
    }
    if ((agg === 'SUM' || agg === 'AVG') && !isNumericType(col.col_type)) {
      throw new Error(`TYPE_MISMATCH: ${agg} on ${col.col_type}`);
    }
    if ((agg === 'MIN' || agg === 'MAX') && (requireNumeric ? !isNumericType(col.col_type) : !isComparableType(col.col_type))) {
      throw new Error(`TYPE_MISMATCH: ${agg} on ${col.col_type}`);
    }
    const expr = agg === 'COUNT_DISTINCT' ? `COUNT(DISTINCT ${qcol})` : `${agg}(${qcol})`;
    return [expr, true, null];
  };

  let hasAggregate = false;
  const bareSelectCols = [];
  const selectExprs = [];
  const selectAliases = [];

  for (let idx = 0; idx < program.selectItems.length; idx++) {
    const item = program.selectItems[idx];
    if (item.arithOp) {
      const [lhsSql, lhsAgg, lhsBare] = renderSimple(item.agg, item.colIndex, true);
      const [rhsSql, rhsAgg, rhsBare] = renderSimple(item.rhsAgg, item.rhsColIndex, true);
      if (lhsAgg || rhsAgg) hasAggregate = true;
      if (lhsBare !== null) bareSelectCols.push(lhsBare);
      if (rhsBare !== null) bareSelectCols.push(rhsBare);
      const alias = `agg_${idx}`;
      const exprSql = item.arithOp === 'EXPR_DIV'
        ? `(CAST(${lhsSql} AS REAL) / ${rhsSql})`
        : `(${lhsSql} ${ARITH_SQL[item.arithOp]} ${rhsSql})`;
      selectExprs.push(`${exprSql} AS ${quoteIdent(alias)}`);
      selectAliases.push(alias);
      continue;
    }
    const [exprSql, isAgg, bareCol] = renderSimple(item.agg, item.colIndex, false);
    if (isAgg) {
      hasAggregate = true;
      const alias = `agg_${idx}`;
      selectExprs.push(`${exprSql} AS ${quoteIdent(alias)}`);
      selectAliases.push(alias);
    } else {
      bareSelectCols.push(bareCol);
      selectExprs.push(exprSql);
      selectAliases.push(null);
    }
  }

  const whereParts = [];
  for (const pred of program.predicates) {
    const col = schema.columns[pred.colIndex];
    if (!col) throw new Error(`WHERE @C${pred.colIndex} out of bounds`);
    requiredTables.add(col.table_index);
    const qcol = qualifyCol(pred.colIndex);
    const conn = pred.connector === 'OR' ? 'OR' : 'AND';

    if (pred.op === 'IS_NULL') {
      whereParts.push([conn, `${qcol} IS NULL`]);
    } else if (pred.op === 'IS_NOT_NULL') {
      whereParts.push([conn, `${qcol} IS NOT NULL`]);
    } else if (pred.op === 'IN_SUBQ' || pred.op === 'NOT_IN_SUBQ') {
      const subSql = compileQueryBlock(pred.subquery, schema, questionTokens, params, true);
      const kw = pred.op === 'IN_SUBQ' ? 'IN' : 'NOT IN';
      whereParts.push([conn, `${qcol} ${kw} (\n${subSql}\n)`]);
    } else if (pred.subquery) {
      const subSql = compileQueryBlock(pred.subquery, schema, questionTokens, params, true);
      whereParts.push([conn, `${qcol} ${OP_SQL[pred.op]} (\n${subSql}\n)`]);
    } else if (pred.op.includes('LIKE_')) {
      if (col.col_type !== 'TEXT') throw new Error(`TYPE_MISMATCH: LIKE on ${col.col_type}`);
      const bound = normalizeLiteral(pred.values[0], questionTokens, col.col_type, pred.op);
      whereParts.push([conn, `${qcol} ${OP_SQL[pred.op]} ?`]);
      params.push(bound);
    } else if (pred.op === 'IN_LIST' || pred.op === 'NOT_IN_LIST') {
      const ph = [];
      for (const lit of pred.values) {
        params.push(normalizeLiteral(lit, questionTokens, col.col_type, pred.op));
        ph.push('?');
      }
      const kw = pred.op === 'IN_LIST' ? 'IN' : 'NOT IN';
      whereParts.push([conn, `${qcol} ${kw} (${ph.join(', ')})`]);
    } else {
      if (['LT', 'LTE', 'GT', 'GTE'].includes(pred.op) && !isComparableType(col.col_type)) {
        throw new Error(`TYPE_MISMATCH: ${pred.op} on ${col.col_type}`);
      }
      const bound = normalizeLiteral(pred.values[0], questionTokens, col.col_type, pred.op);
      const collate = col.col_type === 'TEXT' && (pred.op === 'EQ' || pred.op === 'NEQ') ? ' COLLATE NOCASE' : '';
      whereParts.push([conn, `${qcol} ${OP_SQL[pred.op]} ?${collate}`]);
      params.push(bound);
    }
  }

  const groupByCols = [];
  const hasOrderAgg = (program.orderBy || []).some((o) => o.agg && o.agg !== 'NONE');
  const explicitGb = program.groupBy || [];
  if (explicitGb.length) {
    const seen = new Set();
    for (const ci of explicitGb) {
      const col = schema.columns[ci];
      if (!col) throw new Error(`GROUP @C${ci} out of bounds`);
      requiredTables.add(col.table_index);
      if (!seen.has(ci)) {
        seen.add(ci);
        groupByCols.push(ci);
      }
    }
  } else if ((hasAggregate || (program.having && program.having.length) || hasOrderAgg) && bareSelectCols.length) {
    const seen = new Set();
    for (const ci of bareSelectCols) {
      if (!seen.has(ci)) {
        seen.add(ci);
        groupByCols.push(ci);
      }
    }
  }

  const havingParts = [];
  for (const h of program.having || []) {
    const [hExpr] = renderSimple(h.agg, h.colIndex, false);
    const tType = ['COUNT_ALL', 'COUNT', 'COUNT_DISTINCT'].includes(h.agg)
      ? 'INT'
      : ['SUM', 'AVG'].includes(h.agg)
        ? 'REAL'
        : schema.columns[h.colIndex].col_type;
    let bound;
    try {
      bound = normalizeLiteral(h.value, questionTokens, tType, h.op);
    } catch (err) {
      if (tType === 'INT') bound = normalizeLiteral(h.value, questionTokens, 'REAL', h.op);
      else throw err;
    }
    const conn = h.connector === 'OR' ? 'OR' : 'AND';
    havingParts.push([conn, `${hExpr} ${OP_SQL[h.op]} ?`]);
    params.push(bound);
  }

  const orderClauses = [];
  for (const o of program.orderBy) {
    if (o.agg && o.agg !== 'NONE') {
      const [aggSql] = renderSimple(o.agg, o.colIndex, false);
      orderClauses.push(`${aggSql} ${o.direction}`);
    } else if (o.selectIndex !== null) {
      const alias = selectAliases[o.selectIndex];
      const targetExpr = alias ? quoteIdent(alias) : selectExprs[o.selectIndex];
      orderClauses.push(`${targetExpr} ${o.direction}`);
    } else {
      const col = schema.columns[o.colIndex];
      if (!col) throw new Error(`ORDER @C${o.colIndex} out of bounds`);
      requiredTables.add(col.table_index);
      if (hasAggregate && !explicitGb.length && !groupByCols.includes(o.colIndex)) {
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
    program.viaFks,
    program.leftJoinTables || []
  );

  const selectKw = program.distinct ? 'SELECT DISTINCT' : 'SELECT';
  const sqlParts = [
    `${selectKw} ${selectExprs.join(', ')}`,
    `FROM ${quoteIdent(schema.tables[rootIdx].name)}`,
  ];
  for (const [joinedIdx, fk, isLeft] of joinPlan) {
    const joinedName = schema.tables[joinedIdx].name;
    const leftRef = `${quoteIdent(fk.from_table)}.${quoteIdent(fk.from_column)}`;
    const rightRef = `${quoteIdent(fk.to_table)}.${quoteIdent(fk.to_column)}`;
    const kw = isLeft ? 'LEFT JOIN' : 'INNER JOIN';
    sqlParts.push(`${kw} ${quoteIdent(joinedName)} ON ${leftRef} = ${rightRef}`);
  }
  if (whereParts.length) {
    let wStr = whereParts[0][1];
    for (let j = 1; j < whereParts.length; j++) wStr += ` ${whereParts[j][0]} ${whereParts[j][1]}`;
    sqlParts.push('WHERE ' + wStr);
  }
  if (groupByCols.length) sqlParts.push('GROUP BY ' + groupByCols.map(qualifyCol).join(', '));
  if (havingParts.length) {
    let hStr = havingParts[0][1];
    for (let j = 1; j < havingParts.length; j++) hStr += ` ${havingParts[j][0]} ${havingParts[j][1]}`;
    sqlParts.push('HAVING ' + hStr);
  }
  if (orderClauses.length) sqlParts.push('ORDER BY ' + orderClauses.join(', '));
  if (limitVal !== null) {
    sqlParts.push('LIMIT ?');
    params.push(limitVal);
  }
  return sqlParts.join('\n');
}

export function compileIR(program, schema, questionTokens) {
  if (program.abstained) {
    return { abstained: true, abstainReason: program.reason, sql: null, params: [] };
  }
  const params = [];
  let sql;
  if (program.compound) {
    const leftSql = compileQueryBlock(program.left, schema, questionTokens, params, false);
    const rightSql = compileQueryBlock(program.right, schema, questionTokens, params, false);
    sql = `${leftSql}\n${program.setOp}\n${rightSql};`;
  } else {
    sql = compileQueryBlock(program, schema, questionTokens, params, false) + ';';
  }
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
