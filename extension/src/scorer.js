// Unit 9 two-tier scorer (brand-free):
//   - Tier 1 (CPU, <2 ms, 100% of points): StaticView + Stage 1 + Tier1 pruned TF-IDF & offline-distilled EG
//     surrogates + 46 event features -> tier1Trees.
//   - Tier 2 (WebGPU via @litert-lm/core, ~73 ms, invoked ONLY when tier1Risk > gateThreshold, ~5% of benign):
//     2-pass EmbeddingGemma + EgMlp -> tier2Trees.
//   - Without a WebGPU embedder, falls back cleanly to Tier 1 CPU with tier1Trees' own 1e-3 threshold.

import { loadSuffixes } from './domains.js';
import { EgMlp } from './embedder.js';
import { eventFeatures } from './events.js';
import { Stage1 } from './stage1.js';
import { Tier1 } from './tier1.js';
import { Trees } from './trees.js';
import { viewOfHtml } from './view.js';

export const CASCADE_OFFSET = 100.0;

export class Scorer {
  /**
   * embedderOrFactory: an Embedder instance, an async () => Embedder|null factory (invoked lazily on first gate
   * crossing), or null when WebGPU is unavailable.
   */
  constructor(stage1, tier1, tier1Trees, tier2Trees, egMlp, embedderOrFactory = null) {
    this.stage1 = stage1;
    this.tier1 = tier1;
    this.tier1Trees = tier1Trees;
    this.tier2Trees = tier2Trees;
    this.egMlp = egMlp;
    this.gateThreshold = tier1Trees.spec.gate_threshold;
    this.tier1Threshold = tier1Trees.thresholds['0.001'].threshold;
    this.cascadeThreshold = tier2Trees.thresholds['0.001'].threshold;
    if (typeof embedderOrFactory === 'function') {
      this._embedderFactory = embedderOrFactory;
      this._embedderPromise = null;
      this.embedderAvailable = true;
    } else {
      this._embedderFactory = null;
      this._embedderPromise = embedderOrFactory ? Promise.resolve(embedderOrFactory) : null;
      this.embedderAvailable = Boolean(embedderOrFactory);
    }
  }

  static async load(base, embedderOrFactory = null) {
    const json = (name) => fetch(`${base}/${name}`).then((r) => r.json());
    const [suffixes, stage1, tier1, t1Spec, t2Spec, egMlp] = await Promise.all([
      json('suffixes.json'),
      Stage1.load(base),
      Tier1.load(base),
      json('event_tier1.json'),
      json('event_tier2.json'),
      EgMlp.load(base),
    ]);
    loadSuffixes(suffixes);
    return new Scorer(stage1, tier1, new Trees(t1Spec), new Trees(t2Spec), egMlp, embedderOrFactory);
  }

  async _getEmbedder() {
    if (!this._embedderPromise && this._embedderFactory) {
      this._embedderPromise = Promise.resolve().then(() => this._embedderFactory()).catch((err) => {
        console.warn('anti-phish: tier 2 embedder unavailable, falling back to tier 1', err);
        this.embedderAvailable = false;
        return null;
      });
    }
    return this._embedderPromise ? await this._embedderPromise : null;
  }

  async score(url, html, record) {
    const t0 = performance.now();
    const view = viewOfHtml(url, html);
    const t1 = performance.now();
    const s1 = this.stage1.score(view);
    const t2 = performance.now();
    const t1Feat = this.tier1.features(view);
    const t3 = performance.now();
    const events = eventFeatures(record, record.events.length);
    const baseRow = { [this.tier1Trees.columns[0]]: s1, ...t1Feat, ...events };
    const t1Risk = this.tier1Trees.scoreNamed(baseRow);
    const t4 = performance.now();

    const invoked = t1Risk > this.gateThreshold;
    let tier2 = null;
    let egMlpScore = null;
    let risk = t1Risk;
    let threshold = this.tier1Threshold;
    let tier = 1;

    if (this.embedderAvailable) {
      if (invoked) {
        const embedder = await this._getEmbedder();
        if (embedder) {
          const xp = await embedder.embedPage(view.title, view.text);
          const xh = await embedder.embedHost(view.host);
          egMlpScore = this.egMlp.score(xp, xh);
          tier2 = this.tier2Trees.scoreNamed({ ...baseRow, eg_mlp: egMlpScore });
          risk = tier2;
          threshold = this.cascadeThreshold;
          tier = 2;
        }
      } else {
        risk = t1Risk - this.gateThreshold - CASCADE_OFFSET;
        threshold = this.cascadeThreshold;
      }
    }
    const t5 = performance.now();

    return {
      risk,
      tier1: t1Risk,
      tier2,
      egMlp: egMlpScore,
      stage1: s1,
      threshold,
      gateThreshold: this.gateThreshold,
      invoked,
      tier,
      embedder: this.embedderAvailable,
      events,
      view: { ...view, text: undefined },
      ms: {
        view: t1 - t0,
        stage1: t2 - t1,
        tier1: t3 - t2,
        events_trees: t4 - t3,
        tier2: t5 - t4,
      },
    };
  }
}
