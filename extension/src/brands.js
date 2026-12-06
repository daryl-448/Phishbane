// Brand claims as antiphish/brands.py's Matcher makes them at U2's pick (scripts/brand_check.py features()).
//
// scripts/export_brands.py writes model/brands.json, read from the Python Matcher (keys, brands, domains), and
// model/fold.json, the Python Unicode tables fold() and _words() read: the _NON_WORD, _INVISIBLE and _UNSPACED
// classes, str.isspace(), str.casefold(), NFKD and combining classes. So nothing here relies on the browser's
// Unicode data, which can be a different version from Python's. Registered domains go through domains.js, whose
// suffix list the caller loads (loadSuffixes) before the first claim.

import { extract } from './domains.js';

const NON_WORD = 1, INVISIBLE = 2, UNSPACED = 4;
const ASCII = /^[\x00-\x7f]*$/;
const SIGNS = /[\u2120\u2122]/g; // the service mark and trademark signs, which NFKD would spell "SM" and "TM"
const UNDERSCORE = 0x5f, SPACE = 0x20;
const S_BASE = 0xac00, S_COUNT = 11172, L_BASE = 0x1100, V_BASE = 0x1161, T_BASE = 0x11a7, N_COUNT = 588, T_COUNT = 28;

let flags = null; // Uint8Array over every code point: NON_WORD | INVISIBLE | UNSPACED
let ccc = null; // Uint8Array over every code point: canonical combining class
let casefolds = null; // Map code point -> str.casefold() of it, where that differs
let nfkd = null; // Map code point -> its full NFKD decomposition, where that differs; Hangul syllables by algorithm
let pySpace = null; // runs of the characters str.isspace() accepts

function setRanges(table, flat, bit) {
  for (let i = 0; i < flat.length; i += 2) {
    for (let c = flat[i]; c <= flat[i + 1]; c++) table[c] |= bit;
  }
}

/** Load model/fold.json. */
export function loadFolding(t) {
  flags = new Uint8Array(0x110000);
  setRanges(flags, t.non_word, NON_WORD);
  setRanges(flags, t.invisible, INVISIBLE);
  setRanges(flags, t.unspaced, UNSPACED);
  ccc = new Uint8Array(0x110000);
  for (const [c, k] of t.ccc) ccc[c] = k;
  casefolds = new Map(t.casefold);
  nfkd = new Map(t.nfkd);
  const hex = (c) => `\\u{${c.toString(16)}}`;
  const parts = [];
  for (let i = 0; i < t.space.length; i += 2) parts.push(`${hex(t.space[i])}-${hex(t.space[i + 1])}`);
  pySpace = new RegExp(`[${parts.join('')}]+`, 'u');
}

function decompose(c, out) {
  const s = c - S_BASE;
  if (s >= 0 && s < S_COUNT) {
    out.push(L_BASE + Math.floor(s / N_COUNT), V_BASE + Math.floor((s % N_COUNT) / T_COUNT));
    if (s % T_COUNT) out.push(T_BASE + (s % T_COUNT));
    return;
  }
  const d = nfkd.get(c);
  if (d === undefined) out.push(c);
  else for (const x of d) out.push(x);
}

/** unicodedata.normalize('NFKD', s) as code points: full decompositions, then the canonical ordering, an insertion
 * sort of each run of non-starters by combining class, as CPython's nfd_nfkd does. */
function nfkdCodePoints(s) {
  const cps = [];
  for (const ch of s) decompose(ch.codePointAt(0), cps);
  for (let i = 1; i < cps.length; i++) {
    const v = cps[i], k = ccc[v];
    if (k === 0) continue;
    let j = i;
    while (j > 0 && ccc[cps[j - 1]] > k) { cps[j] = cps[j - 1]; j--; }
    cps[j] = v;
  }
  return cps;
}

/** brands.fold: lowercase, without diacritics, width variants or invisible characters, as code points. */
function foldCodePoints(text) {
  if (ASCII.test(text)) {
    const out = new Array(text.length);
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i);
      out[i] = c >= 0x41 && c <= 0x5a ? c + 32 : c;
    }
    return out;
  }
  const out = [];
  for (const c of nfkdCodePoints(text.replace(SIGNS, ' '))) {
    if (flags[c] & INVISIBLE) continue;
    const f = casefolds.get(c);
    if (f === undefined) out.push(c);
    else for (const ch of f) out.push(ch.codePointAt(0));
  }
  return out;
}

function fromCodePoints(cps) {
  let s = '';
  for (let i = 0; i < cps.length; i += 4096) s += String.fromCodePoint(...cps.slice(i, i + 4096));
  return s;
}

/** brands.fold(text). */
export function fold(text) {
  return fromCodePoints(foldCodePoints(text));
}

/** brands._words(text): folded text with each word boundary written as one space, including both ends. Underscores
 * and runs of non-word characters become one space, and a space goes wherever an unspaced script meets another. */
export function words(text) {
  const out = [SPACE];
  let pending = false, prevUnspaced = false;
  for (const c of foldCodePoints(text)) {
    if (c === UNDERSCORE || flags[c] & NON_WORD) {
      pending = out.length > 1;
      continue;
    }
    const unspaced = (flags[c] & UNSPACED) !== 0;
    if (pending || (out.length > 1 && unspaced !== prevUnspaced)) out.push(SPACE);
    pending = false;
    prevUnspaced = unspaced;
    out.push(c);
  }
  out.push(SPACE);
  return fromCodePoints(out);
}

/** Python's str.split() with no separator. */
function pySplit(s) {
  return s.split(pySpace).filter((x) => x !== '');
}

/** An Aho-Corasick automaton over UTF-16 code units that reports every occurrence of every key, overlapping and
 * nested ones included, as pyahocorasick's Automaton.iter does. The keys hold no surrogates, so matching code units
 * finds the same occurrences as matching code points. Nodes are numbered in depth-first order of the sorted keys, so
 * each node's children are contiguous in `edges` and ascend by code unit. */
class Automaton {
  constructor(keys) {
    const lcp = new Int32Array(keys.length);
    let n = 1, longest = 0, prev = '';
    keys.forEach((k, i) => {
      if (i && !(prev < k)) throw new Error('keys must be distinct and sorted by UTF-16 code unit');
      let j = 0;
      while (j < prev.length && j < k.length && prev.charCodeAt(j) === k.charCodeAt(j)) j++;
      lcp[i] = j;
      n += k.length - j;
      longest = Math.max(longest, k.length);
      prev = k;
    });
    const parent = new Int32Array(n), unit = new Uint16Array(n), term = new Int32Array(n).fill(-1);
    const path = new Int32Array(longest + 1);
    let next = 1;
    keys.forEach((k, i) => {
      for (let j = lcp[i]; j < k.length; j++) {
        parent[next] = path[j];
        unit[next] = k.charCodeAt(j);
        path[j + 1] = next++;
      }
      term[path[k.length]] = i;
    });
    const start = new Int32Array(n + 1);
    for (let v = 1; v < n; v++) start[parent[v] + 1]++;
    for (let v = 0; v < n; v++) start[v + 1] += start[v];
    const edges = new Int32Array(n - 1), fill = start.slice(0, n);
    for (let v = 1; v < n; v++) edges[fill[parent[v]]++] = v;
    this.unit = unit; this.start = start; this.edges = edges; this.term = term;
    this.root = new Int32Array(0x10000);
    for (let e = start[0]; e < start[1]; e++) this.root[unit[edges[e]]] = edges[e];

    const fail = new Int32Array(n), dict = new Int32Array(n), queue = new Int32Array(n);
    dict[0] = -1;
    let head = 0, tail = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const u = queue[head++];
      for (let e = start[u]; e < start[u + 1]; e++) {
        const v = edges[e];
        fail[v] = u === 0 ? 0 : this.step(fail[u], unit[v], fail);
        dict[v] = term[fail[v]] >= 0 ? fail[v] : dict[fail[v]];
        queue[tail++] = v;
      }
    }
    this.fail = fail; this.dict = dict;
  }

  child(s, c) {
    const { unit, edges } = this;
    let lo = this.start[s], hi = this.start[s + 1] - 1;
    while (lo <= hi) {
      const m = (lo + hi) >> 1, x = unit[edges[m]];
      if (x === c) return edges[m];
      if (x < c) lo = m + 1; else hi = m - 1;
    }
    return -1;
  }

  step(s, c, fail = this.fail) {
    while (s !== 0) {
      const t = this.child(s, c);
      if (t >= 0) return t;
      s = fail[s];
    }
    return this.root[c];
  }

  /** Call onKey(key index) once per occurrence of a key in s. */
  scan(s, onKey) {
    const { term, dict } = this;
    let node = 0;
    for (let i = 0; i < s.length; i++) {
      node = this.step(node, s.charCodeAt(i));
      for (let o = term[node] >= 0 ? node : dict[node]; o >= 0; o = dict[o]) onKey(term[o]);
    }
  }
}

function lastLabelLength(suffix) {
  return Array.from(suffix.slice(suffix.lastIndexOf('.') + 1)).length;
}

/** brands.is_legit's test past exact ownership: the ICANN label of regDomain is a label of one of the brand's domains
 * (hasLabel), under com, net, org or a two-letter TLD, with no subdomain. */
function isVariant(regDomain, generic, hasLabel) {
  const e = extract(regDomain, false);
  if (e.subdomain || !e.domain) return false;
  if (!generic.includes(e.suffix) && lastLabelLength(e.suffix) !== 2) return false;
  return hasLabel(e.domain);
}

const GENERIC_SUFFIXES = ['com', 'net', 'org'];

/** brands._label: the second-level label of a registered domain under its ICANN suffix; '' on a private suffix. */
export function label(domain) {
  const e = extract(domain, false);
  return e.subdomain ? '' : e.domain;
}

/** brands.is_legit(regDomain, domains): regDomain is one of the domains, or the same label under com/net/org or a
 * ccTLD. The Matcher uses the labels export_brands.py computed instead of calling this. */
export function isLegit(regDomain, domains) {
  const all = [...domains];
  if (all.includes(regDomain)) return true;
  return isVariant(regDomain, GENERIC_SUFFIXES, (l) => all.some((d) => label(d) === l));
}

export class Matcher {
  /** spec: model/brands.json. loadFolding must have run. */
  constructor(spec) {
    if (!flags) throw new Error('loadFolding first');
    this.spec = spec;
    this.brands = spec.brands;
    this.rank = spec.rank;
    this.byDomain = new Map();
    this.labels = spec.brands.map(() => new Set());
    for (const [d, l, owners] of spec.domains) {
      this.byDomain.set(d, owners);
      if (l) for (const b of owners) this.labels[b].add(l);
    }
    this.keyBrands = spec.key_brands;
    this.keyFields = spec.key_fields;
    this.bits = spec.field_bits;
    this.automaton = new Automaton(spec.keys);
  }

  /** Each key occurrence in a field's words that counts in that field, as the brand list it names. */
  hits(value, field, onBrands) {
    const bit = this.bits[field];
    this.automaton.scan(words(value), (k) => {
      if (this.keyFields[k] & bit) onBrands(this.keyBrands[k]);
    });
  }

  /** brands.is_legit for brand index b. */
  isLegit(regDomain, b) {
    if (this.owns(regDomain, b)) return true;
    return isVariant(regDomain, this.spec.generic_suffixes, (l) => this.labels[b].has(l));
  }

  owns(regDomain, b) {
    const owners = this.byDomain.get(regDomain);
    return owners !== undefined && owners.includes(b);
  }

  /** Matcher.claim: the brand a StaticView row (title, text, form_actions, reg_domain) names most strongly, as
   * {brand, score, legit, owned}, or null when no brand reaches min_score. Ties go to the lower rank, then to the
   * brand earlier in the table. */
  claim(view) {
    const { weights } = this.spec;
    const score = new Map();
    const add = (b, x) => score.set(b, (score.get(b) || 0) + x);
    const title = new Set();
    this.hits(view.title, 'title', (bs) => { for (const b of bs) title.add(b); });
    for (const b of title) add(b, weights.title);
    const form = new Set();
    for (const d of pySplit(view.form_actions)) for (const b of this.byDomain.get(d) || []) form.add(b);
    this.hits(view.form_actions, 'form', (bs) => { for (const b of bs) form.add(b); });
    for (const b of form) add(b, weights.form);
    const text = new Map();
    this.hits(view.text, 'text', (bs) => { for (const b of bs) text.set(b, (text.get(b) || 0) + 1); });
    for (const [b, n] of text) add(b, weights.text * Math.min(n, this.spec.text_max_hits));
    const { rank } = this;
    let best = -1, top = 0;
    for (const [b, x] of score) {
      if (best < 0 || x > top || (x === top && (rank[b] < rank[best] || (rank[b] === rank[best] && b < best)))) {
        best = b; top = x;
      }
    }
    if (best < 0 || top < this.spec.min_score) return null;
    const reg = view.reg_domain;
    return { brand: this.brands[best], score: top, legit: this.isLegit(reg, best), owned: this.owns(reg, best) };
  }
}

let matcher = null;

/** Load model/brands.json and model/fold.json for claim(). */
export function loadBrands(spec, folding) {
  loadFolding(folding);
  matcher = new Matcher(spec);
  return matcher;
}

/** Fetch brands.json and fold.json from base (a URL ending in '/') and load them. */
export async function fetchBrands(base) {
  const get = async (name) => {
    const r = await fetch(new URL(name, base));
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    return r.json();
  };
  const [spec, folding] = await Promise.all([get('brands.json'), get('fold.json')]);
  return loadBrands(spec, folding);
}

/** The loaded Matcher's claim. */
export function claim(view) {
  if (!matcher) throw new Error('loadBrands first');
  return matcher.claim(view);
}
