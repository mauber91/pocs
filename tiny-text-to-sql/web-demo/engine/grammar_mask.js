/**
 * Exact JS port of `tiny_text_to_sql/grammar_mask.py` (`PointerIRGrammarMask`).
 * Supports both legacy v1.1 (`allowV12: false`) and Pointer-IR v1.2 Tier-1.5 (`allowV12: true`).
 */

const AGG_COLUMN_OPS = ['NONE', 'COUNT', 'COUNT_DISTINCT', 'SUM', 'AVG', 'MIN', 'MAX'];
const ORDER_AGG_COLUMN_OPS = ['COUNT', 'COUNT_DISTINCT', 'SUM', 'AVG', 'MIN', 'MAX'];
const ARITH_OPS = ['EXPR_ADD', 'EXPR_SUB', 'EXPR_MUL', 'EXPR_DIV'];
const SET_OPS = ['UNION', 'INTERSECT', 'EXCEPT'];
const UNARY_OPS = ['IS_NULL', 'IS_NOT_NULL'];
const LIKE_OPS_V11 = ['LIKE_CONTAINS', 'LIKE_PREFIX', 'LIKE_SUFFIX'];
const LIKE_OPS_V12 = ['LIKE_CONTAINS', 'LIKE_PREFIX', 'LIKE_SUFFIX', 'NOT_LIKE_CONTAINS'];
const BINARY_COMP_OPS = ['EQ', 'NEQ', 'LT', 'LTE', 'GT', 'GTE'];
const SORT_DIRS = ['ASC', 'DESC'];
const CONST_NUMS = Array.from({ length: 11 }, (_, i) => `LIT_NUM_${i}`);
const CONST_BOOLS = ['LIT_TRUE', 'LIT_FALSE'];
const ABSTAIN_TOKENS = ['<ABSTAIN_OOS>', '<ABSTAIN_AMBIG>'];

export function isNumericType(t) {
  return t === 'INT' || t === 'REAL';
}

export function isComparableType(t) {
  return t === 'INT' || t === 'REAL' || t === 'DATE' || t === 'TEXT';
}

function makeState(overrides) {
  return {
    phase: 'START',
    selectCount: 0,
    hasAggregate: false,
    bareSelectCols: [],
    groupByCols: [],
    pendingAgg: null,
    pendingArithSide: null,
    pendingPredCol: null,
    pendingPredOp: null,
    pendingHavingAgg: null,
    pendingHavingCol: null,
    inListCount: 0,
    pendingSpanStart: 0,
    returnPhaseAfterLit: null,
    viaCount: 0,
    whereCount: 0,
    groupCount: 0,
    havingCount: 0,
    orderCount: 0,
    inSubquery: false,
    inSetRhs: false,
    requiredSelectCount: null,
    outerState: null,
    ...overrides,
  };
}

export class PointerIRGrammarMask {
  constructor(
    schema,
    numQuestionTokens,
    {
      typeConstrained = true,
      maxSelectItems = 6,
      maxPredicates = 6,
      maxOrderItems = 3,
      maxInListItems = 5,
      maxGroupItems = 4,
      maxHavingItems = 3,
      allowV12 = true,
    } = {}
  ) {
    this.schema = schema;
    this.numQuestionTokens = numQuestionTokens;
    this.typeConstrained = typeConstrained;
    this.maxSelectItems = maxSelectItems;
    this.maxPredicates = maxPredicates;
    this.maxOrderItems = maxOrderItems;
    this.maxInListItems = maxInListItems;
    this.maxGroupItems = maxGroupItems;
    this.maxHavingItems = maxHavingItems;
    this.allowV12 = allowV12;

    this._allTables = schema.tables.map((_, i) => `@T${i}`);
    this._allCols = schema.columns.map((c) => `@C${c.index}`);
    this._allFks = schema.foreign_keys.map((_, i) => `@FK${i}`);
    this._numericCols = schema.columns.filter((c) => isNumericType(c.col_type)).map((c) => `@C${c.index}`);
    this._comparableCols = schema.columns.filter((c) => isComparableType(c.col_type)).map((c) => `@C${c.index}`);
  }

  _expandCompactSpans(prefix) {
    const out = [];
    for (const tok of prefix) {
      if (tok.startsWith('LIT_SPAN(') && tok.endsWith(')')) {
        const inner = tok.slice('LIT_SPAN('.length, -1);
        const [sStr, eStr] = inner.split(',').map((p) => p.trim());
        out.push('LIT_SPAN', sStr, eStr);
      } else {
        out.push(tok);
      }
    }
    return out;
  }

  _allowedColsForAgg(agg, requireNumeric = false) {
    if (!this.typeConstrained) return this._allCols;
    if (requireNumeric) {
      if (agg === 'COUNT' || agg === 'COUNT_DISTINCT') return this._allCols;
      return this._numericCols;
    }
    if (agg === 'SUM' || agg === 'AVG') return this._numericCols;
    if (agg === 'MIN' || agg === 'MAX') return this._comparableCols;
    return this._allCols;
  }

  _allowedOpsForCol(colIdx, inSubquery) {
    if (!this.typeConstrained) {
      const ops = [...UNARY_OPS, ...BINARY_COMP_OPS, ...LIKE_OPS_V11, 'IN_LIST'];
      if (this.allowV12) {
        ops.push('NOT_LIKE_CONTAINS', 'NOT_IN_LIST');
        if (!inSubquery) ops.push('IN_SUBQ', 'NOT_IN_SUBQ');
      }
      return ops;
    }
    const col = this.schema.columns[colIdx];
    const ops = [...UNARY_OPS, 'EQ', 'NEQ', 'IN_LIST'];
    if (this.allowV12) {
      ops.push('NOT_IN_LIST');
      if (!inSubquery) ops.push('IN_SUBQ', 'NOT_IN_SUBQ');
    }
    if (isComparableType(col.col_type)) ops.push('LT', 'LTE', 'GT', 'GTE');
    if (col.col_type === 'TEXT') ops.push(...(this.allowV12 ? LIKE_OPS_V12 : LIKE_OPS_V11));
    return ops;
  }

  _allowedLitStarts(targetType, isLimit = false) {
    const allowed = new Set();
    if (this.numQuestionTokens > 0) allowed.add('LIT_SPAN');
    if (isLimit) {
      for (let i = 1; i <= 10; i++) allowed.add(`LIT_NUM_${i}`);
      return allowed;
    }
    if (!this.typeConstrained || targetType === null) {
      for (const n of CONST_NUMS) allowed.add(n);
      for (const b of CONST_BOOLS) allowed.add(b);
      return allowed;
    }
    if (targetType === 'INT' || targetType === 'REAL') {
      for (const n of CONST_NUMS) allowed.add(n);
    } else if (targetType === 'BOOL') {
      for (const b of CONST_BOOLS) allowed.add(b);
      allowed.add('LIT_NUM_0');
      allowed.add('LIT_NUM_1');
    } else if (targetType === 'TEXT') {
      for (const b of CONST_BOOLS) allowed.add(b);
    }
    return allowed;
  }

  _closingTokens(st, allowSetOps = true) {
    if (st.inSubquery) return ['END_SUBQ'];
    const opts = ['<EOS>'];
    if (this.allowV12 && allowSetOps && !st.inSetRhs) {
      opts.push(...SET_OPS);
    }
    return opts;
  }

  _keepCtx(st, updates) {
    return makeState({
      phase: st.phase,
      selectCount: st.selectCount,
      hasAggregate: st.hasAggregate,
      bareSelectCols: st.bareSelectCols,
      groupByCols: st.groupByCols,
      inSubquery: st.inSubquery,
      inSetRhs: st.inSetRhs,
      requiredSelectCount: st.requiredSelectCount,
      outerState: st.outerState,
      ...updates,
    });
  }

  _allowedFromState(st) {
    const p = st.phase;
    if (p === 'START') return new Set(['<BOS>']);
    if (p === 'AFTER_BOS') return new Set(['SELECT', 'SELECT_DISTINCT', ...ABSTAIN_TOKENS]);
    if (p === 'SUBQ_START' || p === 'SET_RHS_START') return new Set(['SELECT', 'SELECT_DISTINCT']);
    if (p === 'AFTER_ABSTAIN') return new Set(['<EOS>']);
    if (p === 'DONE') return new Set();

    if (p === 'SELECT_ITEM') {
      const opts = new Set();
      const maxSel = st.inSubquery
        ? 1
        : st.requiredSelectCount !== null
          ? st.requiredSelectCount
          : this.maxSelectItems;
      if (st.selectCount < maxSel) {
        opts.add('COUNT_ALL');
        for (const agg of AGG_COLUMN_OPS) {
          if (this._allowedColsForAgg(agg).length) opts.add(agg);
        }
        if (this.allowV12) {
          for (const a of ARITH_OPS) opts.add(a);
        }
      }
      const canLeave =
        st.requiredSelectCount !== null ? st.selectCount === st.requiredSelectCount : st.selectCount > 0;
      if (canLeave) {
        if (this._allTables.length || this._allFks.length) opts.add('VIA');
        opts.add('WHERE');
        opts.add('ORDER');
        opts.add('LIMIT');
        if (this.allowV12) {
          opts.add('GROUP');
          opts.add('HAVING');
        }
        for (const c of this._closingTokens(st, true)) opts.add(c);
      }
      return opts;
    }

    if (p === 'SELECT_COL') return new Set(this._allowedColsForAgg(st.pendingAgg));

    if (p === 'SELECT_ARITH_AGG') {
      const opts = new Set(['COUNT_ALL']);
      for (const agg of AGG_COLUMN_OPS) {
        if (this._allowedColsForAgg(agg, true).length) opts.add(agg);
      }
      return opts;
    }

    if (p === 'SELECT_ARITH_COL') return new Set(this._allowedColsForAgg(st.pendingAgg, true));

    if (p === 'VIA_ITEM') {
      const opts = new Set([...this._allTables, ...this._allFks]);
      if (this.allowV12 && this._allTables.length) opts.add('LEFT_JOIN');
      if (st.viaCount > 0) {
        opts.add('WHERE');
        opts.add('ORDER');
        opts.add('LIMIT');
        if (this.allowV12) {
          opts.add('GROUP');
          opts.add('HAVING');
        }
        for (const c of this._closingTokens(st, true)) opts.add(c);
      }
      return opts;
    }

    if (p === 'VIA_LEFT_TABLE') return new Set(this._allTables);

    if (p === 'WHERE_ITEM') {
      const opts = new Set();
      if (st.whereCount < this.maxPredicates) {
        for (const c of this._allCols) opts.add(c);
        if (this.allowV12 && st.whereCount > 0) opts.add('OR');
      }
      if (st.whereCount > 0) {
        opts.add('ORDER');
        opts.add('LIMIT');
        if (this.allowV12) {
          opts.add('GROUP');
          opts.add('HAVING');
        }
        for (const c of this._closingTokens(st, true)) opts.add(c);
      }
      return opts;
    }

    if (p === 'WHERE_AFTER_OR') return new Set(this._allCols);
    if (p === 'WHERE_OP') return new Set(this._allowedOpsForCol(st.pendingPredCol, st.inSubquery));

    if (p === 'WHERE_LIT') {
      const colType = this.schema.columns[st.pendingPredCol].col_type;
      if (this.typeConstrained && LIKE_OPS_V12.includes(st.pendingPredOp)) {
        return this.numQuestionTokens > 0 ? new Set(['LIT_SPAN']) : new Set();
      }
      const opts = this._allowedLitStarts(colType, false);
      if (this.allowV12 && !st.inSubquery && BINARY_COMP_OPS.includes(st.pendingPredOp)) {
        opts.add('SUBQ');
      }
      return opts;
    }

    if (p === 'WHERE_IN_LIST') {
      const colType = this.schema.columns[st.pendingPredCol].col_type;
      const opts = new Set();
      if (st.inListCount < this.maxInListItems) {
        for (const x of this._allowedLitStarts(colType, false)) opts.add(x);
      }
      if (st.inListCount > 0) opts.add('LIT_END');
      return opts;
    }

    if (p === 'GROUP_ITEM') {
      const opts = new Set();
      if (st.groupCount < this.maxGroupItems) {
        for (const c of this._allCols) opts.add(c);
      }
      if (st.groupCount > 0) {
        opts.add('HAVING');
        opts.add('ORDER');
        opts.add('LIMIT');
        for (const c of this._closingTokens(st, true)) opts.add(c);
      }
      return opts;
    }

    if (p === 'HAVING_ITEM') {
      const opts = new Set();
      if (st.havingCount < this.maxHavingItems) {
        opts.add('COUNT_ALL');
        for (const agg of AGG_COLUMN_OPS) {
          if (this._allowedColsForAgg(agg).length) opts.add(agg);
        }
        if (st.havingCount > 0) opts.add('OR');
      }
      if (st.havingCount > 0) {
        opts.add('ORDER');
        opts.add('LIMIT');
        for (const c of this._closingTokens(st, true)) opts.add(c);
      }
      return opts;
    }

    if (p === 'HAVING_AFTER_OR') {
      const opts = new Set(['COUNT_ALL']);
      for (const agg of AGG_COLUMN_OPS) {
        if (this._allowedColsForAgg(agg).length) opts.add(agg);
      }
      return opts;
    }

    if (p === 'HAVING_COL') return new Set(this._allowedColsForAgg(st.pendingHavingAgg));
    if (p === 'HAVING_OP') return new Set(BINARY_COMP_OPS);

    if (p === 'HAVING_LIT') {
      if (['COUNT_ALL', 'COUNT', 'COUNT_DISTINCT', 'SUM', 'AVG'].includes(st.pendingHavingAgg)) {
        return this._allowedLitStarts('REAL', false);
      }
      const colType = this.schema.columns[st.pendingHavingCol].col_type;
      return this._allowedLitStarts(colType, false);
    }

    if (p === 'SPAN_START') {
      const opts = new Set();
      for (let i = 0; i < this.numQuestionTokens; i++) opts.add(String(i));
      return opts;
    }

    if (p === 'SPAN_END') {
      const opts = new Set();
      for (let i = st.pendingSpanStart; i < this.numQuestionTokens; i++) opts.add(String(i));
      return opts;
    }

    if (p === 'ORDER_ITEM') {
      const opts = new Set();
      if (st.orderCount < this.maxOrderItems) {
        for (let i = 0; i < st.selectCount; i++) opts.add(`@SEL_${i}`);
        if (this.typeConstrained && st.hasAggregate && !st.groupByCols.length) {
          for (const c of st.bareSelectCols) opts.add(`@C${c}`);
        } else {
          for (const c of this._allCols) opts.add(c);
        }
        if (this.allowV12) {
          opts.add('COUNT_ALL');
          for (const agg of ORDER_AGG_COLUMN_OPS) {
            if (this._allowedColsForAgg(agg).length) opts.add(agg);
          }
        }
      }
      if (st.orderCount > 0) {
        opts.add('LIMIT');
        for (const c of this._closingTokens(st, false)) opts.add(c);
      }
      return opts;
    }

    if (p === 'ORDER_AGG_COL') return new Set(this._allowedColsForAgg(st.pendingAgg));
    if (p === 'ORDER_DIR') return new Set(SORT_DIRS);
    if (p === 'LIMIT_LIT') return this._allowedLitStarts('INT', true);
    if (p === 'AFTER_LIMIT') return new Set(this._closingTokens(st, false));
    throw new Error(`Unknown grammar state phase: ${p}`);
  }

  _enterSubquery(st) {
    const savedOuter = this._keepCtx(st, {
      phase: 'WHERE_ITEM',
      whereCount: st.whereCount + 1,
    });
    return makeState({
      phase: 'SUBQ_START',
      inSubquery: true,
      inSetRhs: st.inSetRhs,
      outerState: savedOuter,
    });
  }

  _handleClosing(st, tok) {
    if (tok === '<EOS>') return makeState({ phase: 'DONE' });
    if (tok === 'END_SUBQ') return st.outerState;
    if (SET_OPS.includes(tok)) {
      return makeState({
        phase: 'SET_RHS_START',
        inSubquery: false,
        inSetRhs: true,
        requiredSelectCount: st.selectCount,
      });
    }
    return null;
  }

  _transition(st, tok) {
    const p = st.phase;
    if (p === 'START') return makeState({ phase: 'AFTER_BOS' });
    if (p === 'AFTER_BOS') {
      if (ABSTAIN_TOKENS.includes(tok)) return makeState({ phase: 'AFTER_ABSTAIN' });
      return makeState({ phase: 'SELECT_ITEM' });
    }
    if (p === 'SUBQ_START' || p === 'SET_RHS_START') {
      return this._keepCtx(st, { phase: 'SELECT_ITEM' });
    }
    if (p === 'AFTER_ABSTAIN') return makeState({ phase: 'DONE' });

    if (p === 'SELECT_ITEM') {
      const closed = this._handleClosing(st, tok);
      if (closed) return closed;
      const nextMap = { VIA: 'VIA_ITEM', WHERE: 'WHERE_ITEM', GROUP: 'GROUP_ITEM', HAVING: 'HAVING_ITEM', ORDER: 'ORDER_ITEM', LIMIT: 'LIMIT_LIT' };
      if (tok in nextMap) return this._keepCtx(st, { phase: nextMap[tok] });
      if (tok === 'COUNT_ALL') {
        return this._keepCtx(st, { phase: 'SELECT_ITEM', selectCount: st.selectCount + 1, hasAggregate: true });
      }
      if (ARITH_OPS.includes(tok)) {
        return this._keepCtx(st, { phase: 'SELECT_ARITH_AGG', pendingArithSide: 'lhs' });
      }
      return this._keepCtx(st, { phase: 'SELECT_COL', pendingAgg: tok });
    }

    if (p === 'SELECT_COL') {
      const colIdx = Number(tok.slice(2));
      const isAgg = st.pendingAgg !== 'NONE';
      const bare = isAgg ? st.bareSelectCols : [...st.bareSelectCols, colIdx];
      return this._keepCtx(st, {
        phase: 'SELECT_ITEM',
        selectCount: st.selectCount + 1,
        hasAggregate: st.hasAggregate || isAgg,
        bareSelectCols: bare,
      });
    }

    if (p === 'SELECT_ARITH_AGG') {
      if (tok === 'COUNT_ALL') {
        if (st.pendingArithSide === 'lhs') {
          return this._keepCtx(st, { phase: 'SELECT_ARITH_AGG', hasAggregate: true, pendingArithSide: 'rhs' });
        }
        return this._keepCtx(st, { phase: 'SELECT_ITEM', selectCount: st.selectCount + 1, hasAggregate: true });
      }
      return this._keepCtx(st, { phase: 'SELECT_ARITH_COL', pendingAgg: tok, pendingArithSide: st.pendingArithSide });
    }

    if (p === 'SELECT_ARITH_COL') {
      const colIdx = Number(tok.slice(2));
      const isAgg = st.pendingAgg !== 'NONE';
      const bare = isAgg ? st.bareSelectCols : [...st.bareSelectCols, colIdx];
      if (st.pendingArithSide === 'lhs') {
        return this._keepCtx(st, {
          phase: 'SELECT_ARITH_AGG',
          hasAggregate: st.hasAggregate || isAgg,
          bareSelectCols: bare,
          pendingArithSide: 'rhs',
        });
      }
      return this._keepCtx(st, {
        phase: 'SELECT_ITEM',
        selectCount: st.selectCount + 1,
        hasAggregate: st.hasAggregate || isAgg,
        bareSelectCols: bare,
      });
    }

    if (p === 'VIA_ITEM') {
      const closed = this._handleClosing(st, tok);
      if (closed) return closed;
      const nextMap = { WHERE: 'WHERE_ITEM', GROUP: 'GROUP_ITEM', HAVING: 'HAVING_ITEM', ORDER: 'ORDER_ITEM', LIMIT: 'LIMIT_LIT' };
      if (tok in nextMap) return this._keepCtx(st, { phase: nextMap[tok] });
      if (tok === 'LEFT_JOIN') return this._keepCtx(st, { phase: 'VIA_LEFT_TABLE', viaCount: st.viaCount });
      return this._keepCtx(st, { phase: 'VIA_ITEM', viaCount: st.viaCount + 1 });
    }

    if (p === 'VIA_LEFT_TABLE') {
      return this._keepCtx(st, { phase: 'VIA_ITEM', viaCount: st.viaCount + 1 });
    }

    if (p === 'WHERE_ITEM') {
      const closed = this._handleClosing(st, tok);
      if (closed) return closed;
      const nextMap = { GROUP: 'GROUP_ITEM', HAVING: 'HAVING_ITEM', ORDER: 'ORDER_ITEM', LIMIT: 'LIMIT_LIT' };
      if (tok in nextMap) return this._keepCtx(st, { phase: nextMap[tok] });
      if (tok === 'OR') return this._keepCtx(st, { phase: 'WHERE_AFTER_OR', whereCount: st.whereCount });
      return this._keepCtx(st, { phase: 'WHERE_OP', whereCount: st.whereCount, pendingPredCol: Number(tok.slice(2)) });
    }

    if (p === 'WHERE_AFTER_OR') {
      return this._keepCtx(st, { phase: 'WHERE_OP', whereCount: st.whereCount, pendingPredCol: Number(tok.slice(2)) });
    }

    if (p === 'WHERE_OP') {
      if (UNARY_OPS.includes(tok)) return this._keepCtx(st, { phase: 'WHERE_ITEM', whereCount: st.whereCount + 1 });
      if (tok === 'IN_SUBQ' || tok === 'NOT_IN_SUBQ') return this._enterSubquery(st);
      if (tok === 'IN_LIST' || tok === 'NOT_IN_LIST') {
        return this._keepCtx(st, {
          phase: 'WHERE_IN_LIST',
          whereCount: st.whereCount,
          pendingPredCol: st.pendingPredCol,
          pendingPredOp: tok,
          inListCount: 0,
        });
      }
      return this._keepCtx(st, {
        phase: 'WHERE_LIT',
        whereCount: st.whereCount,
        pendingPredCol: st.pendingPredCol,
        pendingPredOp: tok,
      });
    }

    if (p === 'WHERE_LIT') {
      if (tok === 'SUBQ') return this._enterSubquery(st);
      if (tok === 'LIT_SPAN') {
        return this._keepCtx(st, { phase: 'SPAN_START', whereCount: st.whereCount + 1, returnPhaseAfterLit: 'WHERE_ITEM' });
      }
      return this._keepCtx(st, { phase: 'WHERE_ITEM', whereCount: st.whereCount + 1 });
    }

    if (p === 'WHERE_IN_LIST') {
      if (tok === 'LIT_END') return this._keepCtx(st, { phase: 'WHERE_ITEM', whereCount: st.whereCount + 1 });
      if (tok === 'LIT_SPAN') {
        return this._keepCtx(st, {
          phase: 'SPAN_START',
          whereCount: st.whereCount,
          pendingPredCol: st.pendingPredCol,
          pendingPredOp: st.pendingPredOp,
          inListCount: st.inListCount + 1,
          returnPhaseAfterLit: 'WHERE_IN_LIST',
        });
      }
      return this._keepCtx(st, {
        phase: 'WHERE_IN_LIST',
        whereCount: st.whereCount,
        pendingPredCol: st.pendingPredCol,
        pendingPredOp: st.pendingPredOp,
        inListCount: st.inListCount + 1,
      });
    }

    if (p === 'GROUP_ITEM') {
      const closed = this._handleClosing(st, tok);
      if (closed) return closed;
      const nextMap = { HAVING: 'HAVING_ITEM', ORDER: 'ORDER_ITEM', LIMIT: 'LIMIT_LIT' };
      if (tok in nextMap) return this._keepCtx(st, { phase: nextMap[tok] });
      const colIdx = Number(tok.slice(2));
      return this._keepCtx(st, {
        phase: 'GROUP_ITEM',
        groupByCols: [...st.groupByCols, colIdx],
        groupCount: st.groupCount + 1,
      });
    }

    if (p === 'HAVING_ITEM') {
      const closed = this._handleClosing(st, tok);
      if (closed) return closed;
      if (tok === 'ORDER') return this._keepCtx(st, { phase: 'ORDER_ITEM' });
      if (tok === 'LIMIT') return this._keepCtx(st, { phase: 'LIMIT_LIT' });
      if (tok === 'OR') return this._keepCtx(st, { phase: 'HAVING_AFTER_OR', havingCount: st.havingCount });
      if (tok === 'COUNT_ALL') {
        return this._keepCtx(st, { phase: 'HAVING_OP', havingCount: st.havingCount, pendingHavingAgg: 'COUNT_ALL' });
      }
      return this._keepCtx(st, { phase: 'HAVING_COL', havingCount: st.havingCount, pendingHavingAgg: tok });
    }

    if (p === 'HAVING_AFTER_OR') {
      if (tok === 'COUNT_ALL') {
        return this._keepCtx(st, { phase: 'HAVING_OP', havingCount: st.havingCount, pendingHavingAgg: 'COUNT_ALL' });
      }
      return this._keepCtx(st, { phase: 'HAVING_COL', havingCount: st.havingCount, pendingHavingAgg: tok });
    }

    if (p === 'HAVING_COL') {
      return this._keepCtx(st, {
        phase: 'HAVING_OP',
        havingCount: st.havingCount,
        pendingHavingAgg: st.pendingHavingAgg,
        pendingHavingCol: Number(tok.slice(2)),
      });
    }

    if (p === 'HAVING_OP') {
      return this._keepCtx(st, {
        phase: 'HAVING_LIT',
        havingCount: st.havingCount,
        pendingHavingAgg: st.pendingHavingAgg,
        pendingHavingCol: st.pendingHavingCol,
      });
    }

    if (p === 'HAVING_LIT') {
      if (tok === 'LIT_SPAN') {
        return this._keepCtx(st, { phase: 'SPAN_START', havingCount: st.havingCount + 1, returnPhaseAfterLit: 'HAVING_ITEM' });
      }
      return this._keepCtx(st, { phase: 'HAVING_ITEM', havingCount: st.havingCount + 1 });
    }

    if (p === 'SPAN_START') {
      return this._keepCtx(st, {
        phase: 'SPAN_END',
        whereCount: st.whereCount,
        havingCount: st.havingCount,
        pendingPredCol: st.pendingPredCol,
        pendingPredOp: st.pendingPredOp,
        inListCount: st.inListCount,
        pendingSpanStart: Number(tok),
        returnPhaseAfterLit: st.returnPhaseAfterLit,
      });
    }

    if (p === 'SPAN_END') {
      return this._keepCtx(st, {
        phase: st.returnPhaseAfterLit,
        whereCount: st.whereCount,
        havingCount: st.havingCount,
        pendingPredCol: st.pendingPredCol,
        pendingPredOp: st.pendingPredOp,
        inListCount: st.inListCount,
      });
    }

    if (p === 'ORDER_ITEM') {
      const closed = this._handleClosing(st, tok);
      if (closed) return closed;
      if (tok === 'LIMIT') return this._keepCtx(st, { phase: 'LIMIT_LIT' });
      if (ORDER_AGG_COLUMN_OPS.includes(tok)) {
        return this._keepCtx(st, { phase: 'ORDER_AGG_COL', orderCount: st.orderCount, pendingAgg: tok });
      }
      return this._keepCtx(st, { phase: 'ORDER_DIR', orderCount: st.orderCount });
    }

    if (p === 'ORDER_AGG_COL') {
      return this._keepCtx(st, { phase: 'ORDER_DIR', orderCount: st.orderCount });
    }

    if (p === 'ORDER_DIR') {
      return this._keepCtx(st, { phase: 'ORDER_ITEM', orderCount: st.orderCount + 1 });
    }

    if (p === 'LIMIT_LIT') {
      if (tok === 'LIT_SPAN') return this._keepCtx(st, { phase: 'SPAN_START', returnPhaseAfterLit: 'AFTER_LIMIT' });
      return this._keepCtx(st, { phase: 'AFTER_LIMIT' });
    }

    if (p === 'AFTER_LIMIT') {
      return this._handleClosing(st, tok);
    }

    throw new Error(`Unhandled transition from phase=${p}, tok=${tok}`);
  }

  allowedTokens(prefix) {
    const tokens = this._expandCompactSpans(prefix);
    let st = makeState({ phase: 'START' });
    for (let idx = 0; idx < tokens.length; idx++) {
      const tok = tokens[idx];
      const allowed = this._allowedFromState(st);
      if (!allowed.has(tok)) {
        throw new Error(`Illegal token ${tok} at step ${idx} in phase ${st.phase}`);
      }
      st = this._transition(st, tok);
    }
    return this._allowedFromState(st);
  }
}
