/**
 * Exact JS port of `tiny_text_to_sql/grammar_mask.py` (`PointerIRGrammarMask`).
 * Enforces 100% syntactically and type-valid Tier-1 Pointer-IR token sequences during decoding.
 */

const AGG_COLUMN_OPS = ['NONE', 'COUNT', 'COUNT_DISTINCT', 'SUM', 'AVG', 'MIN', 'MAX'];
const UNARY_OPS = ['IS_NULL', 'IS_NOT_NULL'];
const LIKE_OPS = ['LIKE_CONTAINS', 'LIKE_PREFIX', 'LIKE_SUFFIX'];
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
    pendingAgg: null,
    pendingPredCol: null,
    pendingPredOp: null,
    inListCount: 0,
    pendingSpanStart: 0,
    returnPhaseAfterLit: null,
    viaCount: 0,
    whereCount: 0,
    orderCount: 0,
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
    } = {}
  ) {
    this.schema = schema;
    this.numQuestionTokens = numQuestionTokens;
    this.typeConstrained = typeConstrained;
    this.maxSelectItems = maxSelectItems;
    this.maxPredicates = maxPredicates;
    this.maxOrderItems = maxOrderItems;
    this.maxInListItems = maxInListItems;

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

  _allowedColsForAgg(agg) {
    if (!this.typeConstrained) return this._allCols;
    if (agg === 'SUM' || agg === 'AVG') return this._numericCols;
    if (agg === 'MIN' || agg === 'MAX') return this._comparableCols;
    return this._allCols;
  }

  _allowedOpsForCol(colIdx) {
    if (!this.typeConstrained) {
      return [...UNARY_OPS, ...BINARY_COMP_OPS, ...LIKE_OPS, 'IN_LIST'];
    }
    const col = this.schema.columns[colIdx];
    const ops = [...UNARY_OPS, 'EQ', 'NEQ', 'IN_LIST'];
    if (isComparableType(col.col_type)) ops.push('LT', 'LTE', 'GT', 'GTE');
    if (col.col_type === 'TEXT') ops.push(...LIKE_OPS);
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

  _allowedFromState(st) {
    const p = st.phase;
    if (p === 'START') return new Set(['<BOS>']);
    if (p === 'AFTER_BOS') return new Set(['SELECT', 'SELECT_DISTINCT', ...ABSTAIN_TOKENS]);
    if (p === 'AFTER_ABSTAIN') return new Set(['<EOS>']);
    if (p === 'DONE') return new Set();

    if (p === 'SELECT_ITEM') {
      const opts = new Set();
      if (st.selectCount < this.maxSelectItems) {
        opts.add('COUNT_ALL');
        for (const agg of AGG_COLUMN_OPS) {
          if (this._allowedColsForAgg(agg).length) opts.add(agg);
        }
      }
      if (st.selectCount > 0) {
        if (this._allTables.length || this._allFks.length) opts.add('VIA');
        opts.add('WHERE');
        opts.add('ORDER');
        opts.add('LIMIT');
        opts.add('<EOS>');
      }
      return opts;
    }

    if (p === 'SELECT_COL') return new Set(this._allowedColsForAgg(st.pendingAgg));

    if (p === 'VIA_ITEM') {
      const opts = new Set([...this._allTables, ...this._allFks]);
      if (st.viaCount > 0) {
        opts.add('WHERE');
        opts.add('ORDER');
        opts.add('LIMIT');
        opts.add('<EOS>');
      }
      return opts;
    }

    if (p === 'WHERE_ITEM') {
      const opts = new Set();
      if (st.whereCount < this.maxPredicates) {
        for (const c of this._allCols) opts.add(c);
      }
      if (st.whereCount > 0) {
        opts.add('ORDER');
        opts.add('LIMIT');
        opts.add('<EOS>');
      }
      return opts;
    }

    if (p === 'WHERE_OP') return new Set(this._allowedOpsForCol(st.pendingPredCol));

    if (p === 'WHERE_LIT') {
      const colType = this.schema.columns[st.pendingPredCol].col_type;
      if (this.typeConstrained && LIKE_OPS.includes(st.pendingPredOp)) {
        return this.numQuestionTokens > 0 ? new Set(['LIT_SPAN']) : new Set();
      }
      return this._allowedLitStarts(colType, false);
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
        if (this.typeConstrained && st.hasAggregate) {
          for (const c of st.bareSelectCols) opts.add(`@C${c}`);
        } else {
          for (const c of this._allCols) opts.add(c);
        }
      }
      if (st.orderCount > 0) {
        opts.add('LIMIT');
        opts.add('<EOS>');
      }
      return opts;
    }

    if (p === 'ORDER_DIR') return new Set(SORT_DIRS);
    if (p === 'LIMIT_LIT') return this._allowedLitStarts('INT', true);
    if (p === 'AFTER_LIMIT') return new Set(['<EOS>']);
    throw new Error(`Unknown grammar state phase: ${p}`);
  }

  _transition(st, tok) {
    const p = st.phase;
    const base = {
      selectCount: st.selectCount,
      hasAggregate: st.hasAggregate,
      bareSelectCols: st.bareSelectCols,
    };

    if (p === 'START') return makeState({ phase: 'AFTER_BOS' });
    if (p === 'AFTER_BOS') {
      if (ABSTAIN_TOKENS.includes(tok)) return makeState({ phase: 'AFTER_ABSTAIN' });
      return makeState({ phase: 'SELECT_ITEM' });
    }
    if (p === 'AFTER_ABSTAIN') return makeState({ phase: 'DONE' });

    if (p === 'SELECT_ITEM') {
      if (tok === '<EOS>') return makeState({ phase: 'DONE' });
      if (tok === 'VIA') return makeState({ ...base, phase: 'VIA_ITEM' });
      if (tok === 'WHERE') return makeState({ ...base, phase: 'WHERE_ITEM' });
      if (tok === 'ORDER') return makeState({ ...base, phase: 'ORDER_ITEM' });
      if (tok === 'LIMIT') return makeState({ ...base, phase: 'LIMIT_LIT' });
      if (tok === 'COUNT_ALL') {
        return makeState({
          ...base,
          phase: 'SELECT_ITEM',
          selectCount: st.selectCount + 1,
          hasAggregate: true,
        });
      }
      return makeState({ ...base, phase: 'SELECT_COL', pendingAgg: tok });
    }

    if (p === 'SELECT_COL') {
      const colIdx = Number(tok.slice(2));
      const isAgg = st.pendingAgg !== 'NONE';
      const bare = isAgg ? st.bareSelectCols : [...st.bareSelectCols, colIdx];
      return makeState({
        phase: 'SELECT_ITEM',
        selectCount: st.selectCount + 1,
        hasAggregate: st.hasAggregate || isAgg,
        bareSelectCols: bare,
      });
    }

    if (p === 'VIA_ITEM') {
      if (tok === '<EOS>') return makeState({ phase: 'DONE' });
      if (tok === 'WHERE') return makeState({ ...base, phase: 'WHERE_ITEM' });
      if (tok === 'ORDER') return makeState({ ...base, phase: 'ORDER_ITEM' });
      if (tok === 'LIMIT') return makeState({ ...base, phase: 'LIMIT_LIT' });
      return makeState({ ...base, phase: 'VIA_ITEM', viaCount: st.viaCount + 1 });
    }

    if (p === 'WHERE_ITEM') {
      if (tok === '<EOS>') return makeState({ phase: 'DONE' });
      if (tok === 'ORDER') return makeState({ ...base, phase: 'ORDER_ITEM' });
      if (tok === 'LIMIT') return makeState({ ...base, phase: 'LIMIT_LIT' });
      return makeState({
        ...base,
        phase: 'WHERE_OP',
        whereCount: st.whereCount,
        pendingPredCol: Number(tok.slice(2)),
      });
    }

    if (p === 'WHERE_OP') {
      if (UNARY_OPS.includes(tok)) {
        return makeState({ ...base, phase: 'WHERE_ITEM', whereCount: st.whereCount + 1 });
      }
      if (tok === 'IN_LIST') {
        return makeState({
          ...base,
          phase: 'WHERE_IN_LIST',
          whereCount: st.whereCount,
          pendingPredCol: st.pendingPredCol,
          pendingPredOp: tok,
          inListCount: 0,
        });
      }
      return makeState({
        ...base,
        phase: 'WHERE_LIT',
        whereCount: st.whereCount,
        pendingPredCol: st.pendingPredCol,
        pendingPredOp: tok,
      });
    }

    if (p === 'WHERE_LIT') {
      if (tok === 'LIT_SPAN') {
        return makeState({
          ...base,
          phase: 'SPAN_START',
          whereCount: st.whereCount + 1,
          returnPhaseAfterLit: 'WHERE_ITEM',
        });
      }
      return makeState({ ...base, phase: 'WHERE_ITEM', whereCount: st.whereCount + 1 });
    }

    if (p === 'WHERE_IN_LIST') {
      if (tok === 'LIT_END') {
        return makeState({ ...base, phase: 'WHERE_ITEM', whereCount: st.whereCount + 1 });
      }
      if (tok === 'LIT_SPAN') {
        return makeState({
          ...base,
          phase: 'SPAN_START',
          whereCount: st.whereCount,
          pendingPredCol: st.pendingPredCol,
          pendingPredOp: st.pendingPredOp,
          inListCount: st.inListCount + 1,
          returnPhaseAfterLit: 'WHERE_IN_LIST',
        });
      }
      return makeState({
        ...base,
        phase: 'WHERE_IN_LIST',
        whereCount: st.whereCount,
        pendingPredCol: st.pendingPredCol,
        pendingPredOp: st.pendingPredOp,
        inListCount: st.inListCount + 1,
      });
    }

    if (p === 'SPAN_START') {
      return makeState({
        ...base,
        phase: 'SPAN_END',
        whereCount: st.whereCount,
        pendingPredCol: st.pendingPredCol,
        pendingPredOp: st.pendingPredOp,
        inListCount: st.inListCount,
        pendingSpanStart: Number(tok),
        returnPhaseAfterLit: st.returnPhaseAfterLit,
      });
    }

    if (p === 'SPAN_END') {
      return makeState({
        ...base,
        phase: st.returnPhaseAfterLit,
        whereCount: st.whereCount,
        pendingPredCol: st.pendingPredCol,
        pendingPredOp: st.pendingPredOp,
        inListCount: st.inListCount,
      });
    }

    if (p === 'ORDER_ITEM') {
      if (tok === '<EOS>') return makeState({ phase: 'DONE' });
      if (tok === 'LIMIT') return makeState({ ...base, phase: 'LIMIT_LIT' });
      return makeState({ ...base, phase: 'ORDER_DIR', orderCount: st.orderCount });
    }

    if (p === 'ORDER_DIR') {
      return makeState({ ...base, phase: 'ORDER_ITEM', orderCount: st.orderCount + 1 });
    }

    if (p === 'LIMIT_LIT') {
      if (tok === 'LIT_SPAN') {
        return makeState({ ...base, phase: 'SPAN_START', returnPhaseAfterLit: 'AFTER_LIMIT' });
      }
      return makeState({ phase: 'AFTER_LIMIT' });
    }

    if (p === 'AFTER_LIMIT') return makeState({ phase: 'DONE' });
    throw new Error(`Unhandled transition from phase=${p}, tok=${tok}`);
  }

  allowedTokens(prefix) {
    const tokens = this._expandCompactSpans(prefix);
    let st = makeState({ phase: 'START' });
    for (let i = 0; i < tokens.length; i++) {
      const allowed = this._allowedFromState(st);
      if (!allowed.has(tokens[i])) {
        throw new Error(`Illegal token ${tokens[i]} at step ${i} in phase ${st.phase}`);
      }
      st = this._transition(st, tokens[i]);
    }
    return this._allowedFromState(st);
  }
}
