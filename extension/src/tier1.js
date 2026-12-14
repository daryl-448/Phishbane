// Unit 9 Tier 1 lexical + offline-distilled EmbeddingGemma feature extractor (antiphish/u9.py Tier1Extractor).
//
// Runs on CPU in <1 ms on 100% of decision points with zero EmbeddingGemma runtime cost:
//   - word TF-IDF: 25k word (1,2)-grams over pageContext(title, text), sublinear TF, L2-normalized
//   - host TF-IDF: 15k host char_wb (2,5)-grams over host, sublinear TF, L2-normalized
//   - produces pruned_w, pruned_h, pruned_ss (offline-distilled soft-label head), and pruned_s0..pruned_s15
//     (16 unsupervised EmbeddingGemma PCA surrogate axes).

import { charWbNgrams, wordNgrams } from './hashing.js';

export const TEXT_CHARS = 1000;

/** antiphish/u9.py page_context: title and first TEXT_CHARS code points of text, as Python slices a str. */
export function pageContext(title, text) {
  const t = title || '';
  const x = text || '';
  if (x.length <= TEXT_CHARS) return `Title: ${t}\nText: ${x}`;
  let n = 0, i = 0;
  while (i < x.length && n < TEXT_CHARS) {
    i += x.codePointAt(i) > 0xffff ? 2 : 1;
    n++;
  }
  return `Title: ${t}\nText: ${x.slice(0, i)}`;
}

/** antiphish/u9.py host_context: "Website: <host>". */
export function hostContext(host) {
  return `Website: ${host || ''}`;
}

/** Sublinear TF-IDF (1 + log(tf)) * idf, L2-normalized, returning arrays of (indices, values). */
function tfidfRow(tokens, vocab, idf) {
  const counts = new Map();
  for (const tok of tokens) {
    const idx = vocab.get(tok);
    if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
  }
  const k = counts.size;
  if (k === 0) return { indices: [], values: [] };
  const indices = new Int32Array(k);
  const values = new Float64Array(k);
  let i = 0, ss = 0;
  for (const [idx, c] of counts) {
    const v = (1.0 + Math.log(c)) * idf[idx];
    indices[i] = idx;
    values[i] = v;
    ss += v * v;
    i++;
  }
  if (ss > 0) {
    const inv = 1.0 / Math.sqrt(ss);
    for (let j = 0; j < k; j++) values[j] *= inv;
  }
  return { indices, values };
}

export class Tier1 {
  constructor(spec, buffer) {
    this.nW = spec.n_w;
    this.nH = spec.n_h;
    this.nSurr = spec.n_surr;
    this.wordRange = spec.word_ngram_range || [1, 2];
    this.hostRange = spec.host_ngram_range || [2, 5];
    this.intercepts = spec.intercepts;

    this.wordVocab = new Map();
    for (let i = 0; i < spec.word_vocab.length; i++) this.wordVocab.set(spec.word_vocab[i], i);
    this.hostVocab = new Map();
    for (let i = 0; i < spec.host_vocab.length; i++) this.hostVocab.set(spec.host_vocab[i], i);

    const nTotal = this.nW + this.nH;
    let byteOff = 0;
    const take = (len) => {
      const arr = new Float32Array(buffer, byteOff, len);
      byteOff += len * 4;
      return arr;
    };
    this.wordIdf = take(this.nW);
    this.hostIdf = take(this.nH);
    this.wCoef = take(this.nW);
    this.hCoef = take(this.nH);
    this.ssCoef = take(nTotal);
    this.surrCoef = take(nTotal * this.nSurr);  // row-major [nTotal, nSurr]
  }

  static async load(base) {
    const [spec, buffer] = await Promise.all([
      fetch(`${base}/tier1.json`).then((r) => r.json()),
      fetch(`${base}/tier1.bin`).then((r) => r.arrayBuffer()),
    ]);
    return new Tier1(spec, buffer);
  }

  /** Compute pruned_w, pruned_h, pruned_ss, and pruned_s0..pruned_s15 for a StaticView. */
  features(view) {
    const ctx = pageContext(view.title, view.text);
    const host = view.host || '';
    const wRow = tfidfRow(wordNgrams(ctx, this.wordRange[0], this.wordRange[1]), this.wordVocab, this.wordIdf);
    const hRow = tfidfRow(charWbNgrams(host, this.hostRange[0], this.hostRange[1]), this.hostVocab, this.hostIdf);

    let wScore = this.intercepts.w;
    let hScore = this.intercepts.h;
    let ssScore = this.intercepts.ss;
    const nS = this.nSurr;
    const surr = new Float64Array(this.intercepts.surr);

    const wIdx = wRow.indices, wVal = wRow.values;
    for (let i = 0; i < wIdx.length; i++) {
      const col = wIdx[i], v = wVal[i];
      wScore += v * this.wCoef[col];
      ssScore += v * this.ssCoef[col];
      const base = col * nS;
      for (let j = 0; j < nS; j++) surr[j] += v * this.surrCoef[base + j];
    }

    const hIdx = hRow.indices, hVal = hRow.values;
    const hOff = this.nW;
    for (let i = 0; i < hIdx.length; i++) {
      const col = hIdx[i], v = hVal[i];
      const joint = hOff + col;
      hScore += v * this.hCoef[col];
      ssScore += v * this.ssCoef[joint];
      const base = joint * nS;
      for (let j = 0; j < nS; j++) surr[j] += v * this.surrCoef[base + j];
    }

    const out = { pruned_w: wScore, pruned_h: hScore, pruned_ss: ssScore };
    for (let j = 0; j < nS; j++) out[`pruned_s${j}`] = surr[j];
    return out;
  }
}
