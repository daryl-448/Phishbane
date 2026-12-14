// sklearn HistGradientBoostingClassifier's decision_function for numeric features, from the node arrays that
// scripts/export_extension.py writes: per tree, parallel arrays of feature, threshold, missing_go_to_left, left,
// right, leaf flag, and value. A NaN goes the way the node learned for missing values; else x <= threshold goes left.

export class Trees {
  constructor(spec) {
    this.spec = spec;
    this.columns = spec.columns;
    this.baseline = spec.baseline;
    this.trees = spec.trees.map((t) => ({
      ...t,
      threshold: t.threshold.map((v) => (v === 'Infinity' ? Infinity : v === '-Infinity' ? -Infinity : v)),
    }));
    this.thresholds = spec.thresholds;
  }

  /** The raw score of one row, given as an array in `columns` order. */
  score(x) {
    let raw = this.baseline;
    for (const t of this.trees) {
      let i = 0;
      while (!t.leaf[i]) {
        const v = x[t.feature[i]];
        i = Number.isNaN(v) ? (t.missing_left[i] ? t.left[i] : t.right[i]) : v <= t.threshold[i] ? t.left[i] : t.right[i];
      }
      raw += t.value[i];
    }
    return raw;
  }

  /** The raw score of a row given as an object keyed by column name; a missing or null value is NaN. */
  scoreNamed(row) {
    return this.score(this.columns.map((c) => (row[c] === null || row[c] === undefined ? NaN : row[c])));
  }
}
