// sklearn's HashingVectorizer as stage 1 uses it (antiphish/stage1.py): murmurhash3_32 (seed 0, signed) of each
// token's UTF-8 bytes, column abs(h) mod n_features, sign of h as the value, duplicates summed, rows L2-normalized.

const encoder = new TextEncoder();

/** MurmurHash3 x86 32-bit of a string's UTF-8 bytes, signed, as sklearn's murmurhash3_32(s, seed). */
export function murmur3(s, seed = 0) {
  const data = encoder.encode(s);
  const n = data.length, nblocks = n >> 2;
  let h = seed | 0;
  const c1 = 0xcc9e2d51, c2 = 0x1b873593;
  for (let i = 0; i < nblocks; i++) {
    const o = i << 2;
    let k = data[o] | (data[o + 1] << 8) | (data[o + 2] << 16) | (data[o + 3] << 24);
    k = Math.imul(k, c1); k = (k << 15) | (k >>> 17); k = Math.imul(k, c2);
    h ^= k; h = (h << 13) | (h >>> 19); h = (Math.imul(h, 5) + 0xe6546b64) | 0;
  }
  let k = 0;
  const o = nblocks << 2;
  switch (n & 3) {
    case 3: k ^= data[o + 2] << 16; // fallthrough
    case 2: k ^= data[o + 1] << 8; // fallthrough
    case 1: k ^= data[o]; k = Math.imul(k, c1); k = (k << 15) | (k >>> 17); k = Math.imul(k, c2); h ^= k;
  }
  h ^= n;
  h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
  return h | 0;
}

/** sklearn.utils.murmurhash3_32(s, positive=True), the unsigned hash. */
export const murmur3Positive = (s) => murmur3(s) >>> 0;

/** Add one token's hashed value to a sparse row (a Map from column to value). */
function add(row, token, nFeatures) {
  const h = murmur3(token);
  const col = h === -2147483648 ? (2147483647 - (nFeatures - 1)) % nFeatures : Math.abs(h) % nFeatures;
  row.set(col, (row.get(col) || 0) + (h >= 0 ? 1 : -1));
}

function normalized(row) {
  let ss = 0;
  for (const v of row.values()) ss += v * v;
  if (ss === 0) return row;
  const norm = Math.sqrt(ss);
  for (const [k, v] of row) row.set(k, v / norm);
  return row;
}

// Python's \s for str patterns, which differs from JavaScript's \s (U+FEFF, U+1C..1F, U+85).
const PY_WS = '\\t\\n\\v\\f\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';
const WHITE_SPACES = new RegExp(`[${PY_WS}][${PY_WS}]+`, 'g');
// Python's \w for str patterns: str.isalnum() or '_'. Unicode letters and numbers, as \p{L} and \p{N}.
const WORD = /(?<![\p{L}\p{N}_])[\p{L}\p{N}_]{2,}(?![\p{L}\p{N}_])/gu;

/** analyzer="char", ngram_range=(lo, hi), lowercase: the character n-grams over code points. */
export function charNgrams(text, lo, hi) {
  const cps = Array.from(text.toLowerCase().replace(WHITE_SPACES, ' '));
  const out = [];
  for (let n = lo; n <= Math.min(hi, cps.length); n++) {
    for (let i = 0; i + n <= cps.length; i++) out.push(cps.slice(i, i + n).join(''));
  }
  return out;
}

/** The default word analyzer: token_pattern (?u)\b\w\w+\b over the lowercased text. */
export function words(text) {
  return text.toLowerCase().match(WORD) || [];
}

/** sklearn's _word_ngrams(words(text), ngram_range=(lo, hi)). */
export function wordNgrams(text, lo = 1, hi = 2) {
  const toks = words(text);
  if (hi === 1) return lo === 1 ? toks : [];
  const out = lo === 1 ? toks.slice() : [];
  const startN = lo === 1 ? 2 : lo;
  for (let n = startN; n <= Math.min(hi, toks.length); n++) {
    for (let i = 0; i + n <= toks.length; i++) out.push(toks.slice(i, i + n).join(' '));
  }
  return out;
}

/** sklearn's _char_wb_ngrams(text.lower(), ngram_range=(lo, hi)): code-point char n-grams inside word boundaries. */
export function charWbNgrams(text, lo = 2, hi = 5) {
  const norm = text.toLowerCase().replace(WHITE_SPACES, ' ');
  const parts = norm.split(new RegExp(`[${PY_WS}]+`)).filter(Boolean);
  const out = [];
  for (const part of parts) {
    const cps = [' ', ...Array.from(part), ' '];
    const wLen = cps.length;
    for (let n = lo; n <= hi; n++) {
      let offset = 0;
      out.push(cps.slice(offset, offset + n).join(''));
      while (offset + n < wLen) {
        offset++;
        out.push(cps.slice(offset, offset + n).join(''));
      }
      if (offset === 0) break;
    }
  }
  return out;
}

/** token_pattern \S+ without lowercasing, the stage-1 domain blocks. */
export function spaceTokens(text) {
  return text.match(new RegExp(`[^${PY_WS}]+`, 'gu')) || [];
}

/** One HashingVectorizer row: a Map from column to value. */
export function hashRow(tokens, nFeatures) {
  const row = new Map();
  for (const t of tokens) add(row, t, nFeatures);
  return normalized(row);
}
