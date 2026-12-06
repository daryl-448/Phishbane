// One decision point's risk under U5's `event` model: the snapshot's StaticView and stage-1 score, the brand
// features, and the event features of the record so far. Shared by the offscreen document and the tests.

import { loadSuffixes } from './domains.js';
import { eventFeatures } from './events.js';
import { Stage1 } from './stage1.js';
import { Trees } from './trees.js';
import { viewOfHtml } from './view.js';

// The event model reads these when the page claims no brand (antiphish/u5.py BRAND).
export const NO_CLAIM = { no_claim: 1, brand_score: NaN, brand_legit: NaN, brand_owned: NaN, brand_p: NaN,
  brand_p_signin: NaN };

export class Scorer {
  constructor(stage1, trees, brand) {
    this.stage1 = stage1;
    this.trees = trees;
    this.brand = brand;  // view -> the BRAND columns, or null while the extension has no brand check
    this.threshold = trees.thresholds['0.001'].threshold;
  }

  static async load(base, brand = null) {
    const json = (name) => fetch(`${base}/${name}`).then((r) => r.json());
    const [suffixes, stage1, event] = await Promise.all([json('suffixes.json'), Stage1.load(base), json('event.json')]);
    loadSuffixes(suffixes);
    return new Scorer(stage1, new Trees(event), brand);
  }

  score(url, html, record) {
    const t0 = performance.now();
    const view = viewOfHtml(url, html);
    const t1 = performance.now();
    const s1 = this.stage1.score(view);
    const t2 = performance.now();
    const brand = this.brand ? this.brand(view) : NO_CLAIM;
    const t3 = performance.now();
    const events = eventFeatures(record, record.events.length);
    const risk = this.trees.scoreNamed({ [this.trees.columns[0]]: s1, ...brand, ...events });
    const t4 = performance.now();
    return {
      risk, stage1: s1, threshold: this.threshold, brandChecked: Boolean(this.brand),
      events, view: { ...view, text: undefined },
      ms: { view: t1 - t0, stage1: t2 - t1, brand: t3 - t2, events_trees: t4 - t3 },
    };
  }
}
