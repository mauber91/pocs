/**
 * Exact BERT / ELECTRA uncased WordPiece tokenizer in pure ES2022 JS.
 * Matches HuggingFace `AutoTokenizer("google/electra-small-discriminator")` bit-for-bit.
 */

function isWhitespace(ch) {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r' || /\s/.test(ch);
}

function isControl(ch) {
  if (ch === '\t' || ch === '\n' || ch === '\r') return false;
  const code = ch.charCodeAt(0);
  if (code === 0 || code === 0xfffd) return true;
  return /\p{Cc}|\p{Cf}/u.test(ch);
}

function isPunctuation(ch) {
  const cp = ch.codePointAt(0);
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return /\p{P}/u.test(ch);
}

function isChineseChar(cp) {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

function stripAccents(str) {
  return str.normalize('NFD').replace(/\p{Mn}/gu, '');
}

function basicTokenize(text) {
  // Clean control chars, pad CJK, lowercase & strip accents, split whitespace + punctuation
  let cleaned = '';
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp === 0 || cp === 0xfffd || isControl(ch)) continue;
    if (isWhitespace(ch)) {
      cleaned += ' ';
    } else if (isChineseChar(cp)) {
      cleaned += ` ${ch} `;
    } else {
      cleaned += ch;
    }
  }

  const out = [];
  for (const rawTok of cleaned.trim().split(/\s+/)) {
    if (!rawTok) continue;
    const norm = stripAccents(rawTok.toLowerCase());
    let buf = '';
    for (const ch of norm) {
      if (isPunctuation(ch)) {
        if (buf) {
          out.push(buf);
          buf = '';
        }
        out.push(ch);
      } else {
        buf += ch;
      }
    }
    if (buf) out.push(buf);
  }
  return out;
}

export class ElectraWordPieceTokenizer {
  /**
   * @param {string[]} vocabList Array of tokens indexed by integer token ID.
   */
  constructor(vocabList) {
    this.vocab = new Map();
    for (let i = 0; i < vocabList.length; i++) {
      this.vocab.set(vocabList[i], i);
    }
    this.padTokenId = this.vocab.get('[PAD]') ?? 0;
    this.unkTokenId = this.vocab.get('[UNK]') ?? 100;
    this.clsTokenId = this.vocab.get('[CLS]') ?? 101;
    this.sepTokenId = this.vocab.get('[SEP]') ?? 102;
    this.maxInputCharsPerWord = 100;
  }

  /**
   * Matches `HFWordPieceWrapper.encode_word(text)` (`encode(text, add_special_tokens=False)`).
   * @param {string} text
   * @returns {number[]}
   */
  encodeWord(text) {
    const basicTokens = basicTokenize(text);
    const ids = [];
    for (const token of basicTokens) {
      if (token.length > this.maxInputCharsPerWord) {
        ids.push(this.unkTokenId);
        continue;
      }
      let isBad = false;
      let start = 0;
      const subIds = [];
      while (start < token.length) {
        let end = token.length;
        let curId = null;
        while (start < end) {
          let substr = token.slice(start, end);
          if (start > 0) substr = '##' + substr;
          const id = this.vocab.get(substr);
          if (id !== undefined) {
            curId = id;
            break;
          }
          end -= 1;
        }
        if (curId === null) {
          isBad = true;
          break;
        }
        subIds.push(curId);
        start = end;
      }
      if (isBad) {
        ids.push(this.unkTokenId);
      } else {
        for (const id of subIds) ids.push(id);
      }
    }
    return ids;
  }
}
