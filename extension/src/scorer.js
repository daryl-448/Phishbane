// One decision point's risk under the exported `event` model (U5's inputs, U6's refit): the snapshot's StaticView
// and stage-1 score, the brand features, and the event features of the record so far. Shared by the offscreen
// document and the tests.
//
// The brand features are U2's alias claim (brands.js) and two verifier answers (verifier.js). The verifier runs only
// on a hardware WebGPU adapter. Without one, `brand_p` and `brand_p_signin` are missing, which the trees route as
// they learned for missing values; on val that lowered U5's TPR at the 1e-3 threshold from 0.593 to 0.528 (docs/PLAN.md, U6).

import { fetchBrands } from './brands.js';
import { loadSuffixes } from './domains.js';
import { eventFeatures } from './events.js';
import { Stage1 } from './stage1.js';
import { Trees } from './trees.js';
import { viewOfHtml } from './view.js';

const num = (b) => (b === null || b === undefined ? NaN : Number(b));

export class Brand {
  constructor(matcher, verifier = null) {
    this.matcher = matcher;
    this.verifier = verifier;
    this.cache = new Map();  // the verifier's answers by question and input, as brand_check.py caches them
  }

  async ask(key, question) {
    if (!this.cache.has(key)) {
      if (this.cache.size > 4096) this.cache.clear();
      this.cache.set(key, question());
    }
    return this.cache.get(key);
  }

  /** antiphish/u5.py BRAND for a view: no_claim, brand_score, brand_legit, brand_owned, brand_p, brand_p_signin. */
  async features(view) {
    const c = this.matcher.claim(view);
    const v = this.verifier;
    let p = NaN, pSignin = NaN;
    if (v) {
      pSignin = await this.ask(`s\x1f${view.title}\x1f${view.text}`, () => v.pSignin(view.title, view.text));
      if (c) {
        const i = this.matcher.brands.indexOf(c.brand);
        const name = this.matcher.spec.names[i], description = this.matcher.spec.descriptions[i] || '';
        p = await this.ask(`b\x1f${view.title}\x1f${view.text}\x1f${name}\x1f${description}`,
          () => v.pBrand(view.title, view.text, name, description));
      }
    }
    return {
      no_claim: c ? 0 : 1, brand_score: c ? c.score : NaN, brand_legit: c ? num(c.legit) : NaN,
      brand_owned: c ? num(c.owned) : NaN, brand_p: p, brand_p_signin: pSignin, claim: c ? c.brand : null,
    };
  }
}

export class Scorer {
  constructor(stage1, trees, brand) {
    this.stage1 = stage1;
    this.trees = trees;
    this.brand = brand;
    this.threshold = trees.thresholds['0.001'].threshold;
  }

  /** base: the model folder. verifier: a Verifier, or null where no hardware WebGPU adapter exists. */
  static async load(base, verifier = null) {
    const json = (name) => fetch(`${base}/${name}`).then((r) => r.json());
    const [suffixes, stage1, event] = await Promise.all([json('suffixes.json'), Stage1.load(base), json('event.json')]);
    loadSuffixes(suffixes);
    const matcher = await fetchBrands(new URL(`${base}/`, location.href));
    return new Scorer(stage1, new Trees(event), new Brand(matcher, verifier));
  }

  async score(url, html, record) {
    const t0 = performance.now();
    const view = viewOfHtml(url, html);
    const t1 = performance.now();
    const s1 = this.stage1.score(view);
    const t2 = performance.now();
    const { claim, ...brand } = await this.brand.features(view);
    const t3 = performance.now();
    const events = eventFeatures(record, record.events.length);
    const risk = this.trees.scoreNamed({ [this.trees.columns[0]]: s1, ...brand, ...events });
    const t4 = performance.now();
    return {
      risk, stage1: s1, threshold: this.threshold, claim, brand, verifier: Boolean(this.brand.verifier),
      events, view: { ...view, text: undefined },
      ms: { view: t1 - t0, stage1: t2 - t1, brand: t3 - t2, events_trees: t4 - t3 },
    };
  }
}
