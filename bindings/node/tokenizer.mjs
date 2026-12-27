// code-v1: ordered exactly as in ecs/tokenizer.py and sdk/go/tokenizer.go.
// Match one Unicode scalar (including newline and NUL) when no subword fits.
const pieces = / ?(?:[A-Z][a-z]{1,4}|[A-Z]{1,5}|[a-z]{1,5})|[0-9]{1,3}|[=!<>+*\/-]=|=>|->|::|&&|\|\||\/\/|\*\*|<<|>>|./gsu;
const encoder = new TextEncoder();

function checkText(text) {
  if (typeof text !== 'string' || /[\uD800-\uDFFF]/u.test(text)) {
    throw new TypeError('tokenizer input must be well-formed Unicode text');
  }
}

/** One ID per UTF-8 byte for reproducing legacy KV plans. */
export class ByteTokenizer {
  id = 'byte';

  encode(text) {
    checkText(text);
    return encoder.encode(text);
  }
}

/** Lossless local subwords, independent of any model or billing tokenizer. */
export class CodeTokenizer {
  id = 'code-v1';

  encode(text) {
    checkText(text);
    const ids = [];
    for (const [piece] of text.matchAll(pieces)) {
      const start = piece.length > 1 && piece[0] === ' ' ? 1 : 0;
      const first = piece.charCodeAt(start);
      if ((first >= 65 && first <= 90) || (first >= 97 && first <= 122)) {
        // Five nonzero six-bit letters, with the high bits tagging the
        // word and optional space. Use addition to retain unsigned values.
        let value = 0;
        for (let i = start; i < piece.length; i += 1) value = (value << 6) | (piece.charCodeAt(i) & 63);
        ids.push((start ? 0xc0000000 : 0x80000000) + value);
      } else if (first >= 48 && first <= 57) {
        let value = 0;
        for (let i = 0; i < piece.length; i += 1) value = (value << 4) | (piece.charCodeAt(i) - 47);
        ids.push(0x10000000 | value);
      } else if (first < 128 && piece.length === 2) {
        ids.push(0x20000000 | (first << 8) | piece.charCodeAt(1));
      } else {
        ids.push(0x01000000 | piece.codePointAt(0));
      }
    }
    return Uint32Array.from(ids);
  }
}

// Validate before conversion. Typed-array coercion would silently wrap or
// truncate invalid model IDs, including those in an unhashed partial tail.
export function checkedTokenIds(ids) {
  if (ids instanceof Uint8Array || ids instanceof Uint32Array) return ids;
  if (!Array.isArray(ids)) throw new TypeError('expected a token ID array');
  return Uint32Array.from(ids, id => {
    if (!Number.isInteger(id) || id < 0 || id > 0xffffffff) {
      throw new RangeError('expected unsigned 32-bit token IDs');
    }
    return id;
  });
}
