/**
 * Strict bit-for-bit Python-to-JS parity test across 30 real Spider & Synthetic v2 fixtures.
 * Verifies:
 *   1. tokenizeQuestion
 *   2. ElectraWordPieceTokenizer + encodeExample (inputIds, anchors, fkPairs, full SxS relMatrix)
 *   3. PointerIRGrammarMask.allowedTokens at every single gold decoding step
 *   4. parseIR + compileIR (exact SQL string & bound parameters)
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { ElectraWordPieceTokenizer } from './wordpiece.js';
import { encodeExample, tokenizeQuestion } from './encoding.js';
import { PointerIRGrammarMask } from './grammar_mask.js';
import { compileIR, parseIR } from './compiler.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const vocab = JSON.parse(fs.readFileSync(path.join(__dirname, '../assets/tokenizer/vocab.json'), 'utf8'));
const fixtures = JSON.parse(fs.readFileSync(path.join(__dirname, 'parity_fixtures.json'), 'utf8'));

const tok = new ElectraWordPieceTokenizer(vocab);
let totalStepsChecked = 0;

for (const fx of fixtures) {
  // 1. Question tokenization
  const qToks = tokenizeQuestion(fx.question);
  assert.deepEqual(qToks, fx.question_tokens, `tokenizeQuestion mismatch on ${fx.id}`);

  // 2. WordPiece + RAT-SQL encoding
  const enc = encodeExample(qToks, fx.schema, tok, 384);
  assert.deepEqual(enc.inputIds, fx.encoded.input_ids, `input_ids mismatch on ${fx.id}`);
  assert.deepEqual(enc.qAnchorPos, fx.encoded.q_anchor_pos, `q_anchor_pos mismatch on ${fx.id}`);
  assert.deepEqual(enc.tAnchorPos, fx.encoded.t_anchor_pos, `t_anchor_pos mismatch on ${fx.id}`);
  assert.deepEqual(enc.cAnchorPos, fx.encoded.c_anchor_pos, `c_anchor_pos mismatch on ${fx.id}`);
  assert.deepEqual(enc.fkPairs, fx.encoded.fk_pairs, `fk_pairs mismatch on ${fx.id}`);
  assert.deepEqual(enc.relMatrix, fx.encoded.rel_matrix, `rel_matrix mismatch on ${fx.id}`);

  // 3. Grammar mask at every decoding step (legacy v1.1 fixtures use allowV12: false)
  const mask = new PointerIRGrammarMask(fx.schema, qToks.length, { typeConstrained: true, allowV12: false });
  for (let s = 1; s < fx.gold_tokens.length; s++) {
    const allowed = [...mask.allowedTokens(fx.gold_tokens.slice(0, s))].sort();
    assert.deepEqual(allowed, fx.gold_step_allowed[s - 1], `mask mismatch on ${fx.id} step ${s}`);
    totalStepsChecked += 1;
  }

  // 4. IR parser + FK Steiner-tree compiler
  const comp = compileIR(parseIR(fx.gold_tokens), fx.schema, qToks);
  assert.equal(comp.abstained, fx.gold_abstained, `abstained mismatch on ${fx.id}`);
  assert.equal(comp.sql, fx.gold_compiled_sql, `compiled SQL mismatch on ${fx.id}`);
  assert.deepEqual(comp.params, fx.gold_compiled_params, `compiled params mismatch on ${fx.id}`);
}

console.log(
  `PASS: 100% bit-for-bit Python-to-JS parity across ${fixtures.length}/${fixtures.length} v1.1 fixtures ` +
    `(${totalStepsChecked} grammar-mask steps, full RAT-SQL matrices, WordPiece IDs, and compiled SQL+params)!`
);

const v12Path = path.join(__dirname, 'parity_fixtures_v12.json');
if (fs.existsSync(v12Path)) {
  const v12Fixtures = JSON.parse(fs.readFileSync(v12Path, 'utf8'));
  let v12Steps = 0;
  for (const fx of v12Fixtures) {
    const qToks = tokenizeQuestion(fx.question);
    assert.deepEqual(qToks, fx.question_tokens, `v1.2 tokenizeQuestion mismatch on ${fx.id}`);
    const mask = new PointerIRGrammarMask(fx.schema, qToks.length, { typeConstrained: true, allowV12: true });
    for (let s = 1; s < fx.gold_tokens.length; s++) {
      const allowed = [...mask.allowedTokens(fx.gold_tokens.slice(0, s))].sort();
      assert.deepEqual(allowed, fx.gold_step_allowed[s - 1], `v1.2 mask mismatch on ${fx.id} step ${s}`);
      v12Steps += 1;
    }
    const comp = compileIR(parseIR(fx.gold_tokens), fx.schema, qToks);
    assert.equal(comp.abstained, fx.gold_abstained, `v1.2 abstained mismatch on ${fx.id}`);
    assert.equal(comp.sql, fx.gold_compiled_sql, `v1.2 compiled SQL mismatch on ${fx.id}`);
    assert.deepEqual(comp.params, fx.gold_compiled_params, `v1.2 compiled params mismatch on ${fx.id}`);
  }
  console.log(
    `PASS: 100% bit-for-bit Python-to-JS v1.2 parity across ${v12Fixtures.length}/${v12Fixtures.length} Tier-1.5 fixtures (${v12Steps} grammar-mask steps + compiled SQL+params)!`
  );
}
