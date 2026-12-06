// Stage 1, the `url_html` run of antiphish/stage1.py: a logistic regression on hashed blocks of a StaticView. The
// model is extension/model/stage1.json (blocks, intercept, the dom block's scaler) and stage1.bin (the non-zero
// weights as uint32 columns, then float32 values), from scripts/export_extension.py.

import { charNgrams, hashRow, spaceTokens, words } from './hashing.js';

const ANALYZERS = {
  char: (b) => (s) => charNgrams(s, b.ngram_range[0], b.ngram_range[1]),
  word: () => words,
  space: () => spaceTokens,
};

export class Stage1 {
  constructor(spec, buffer) {
    this.spec = spec;
    const n = spec.nonzero;
    const cols = new Uint32Array(buffer, 0, n);
    const vals = new Float32Array(buffer, 4 * n, n);
    this.weights = new Float32Array(spec.n_features);  // dense: 16 MB, against about 100 MB for a Map
    for (let i = 0; i < n; i++) this.weights[cols[i]] = vals[i];
    this.blocks = spec.blocks.map((b) => (b.kind === 'numeric' ? b : { ...b, analyze: ANALYZERS[b.kind](b) }));
  }

  static async load(base) {
    const [spec, buffer] = await Promise.all([
      fetch(`${base}/stage1.json`).then((r) => r.json()),
      fetch(`${base}/stage1.bin`).then((r) => r.arrayBuffer()),
    ]);
    return new Stage1(spec, buffer);
  }

  /** The decision function (log-odds) of a StaticView. */
  score(view) {
    let margin = this.spec.intercept;
    for (const b of this.blocks) {
      if (b.kind === 'numeric') {
        b.columns.forEach((name, i) => {
          const x = (Math.log1p(view[name]) - b.mean[i]) / b.scale[i];
          margin += x * this.weights[b.offset + i];
        });
        continue;
      }
      for (const [col, v] of hashRow(b.analyze(view[b.column]), b.n_features)) {
        margin += v * this.weights[b.offset + col];
      }
    }
    return margin;
  }
}
