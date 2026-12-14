// Unit 9 Tier 2 EmbeddingGemma 2-pass embedder (@litert-lm/core) + compact 2-layer EgMlp (antiphish/u9.py).
//
// Runs strictly offline inside the extension (zero Google telemetry, strict connect-src 'self'), invoked only on
// the ~5% of pages where Tier 1 crosses gateThreshold.

import { Backend, EmbeddingEngine, getOrLoadGlobalLiteRtLm } from '../vendor/litertlm/index.js';
import { hostContext, pageContext } from './tier1.js';

export const EMBED_PREFIX = 'task: classification | query: ';
export const MIN_INPUT_LENGTH = 64;
export const MAX_INPUT_LENGTH = 1024;
const CACHE_LIMIT = 4096;

function normalizeL2(v) {
  let ss = 0;
  for (let i = 0; i < v.length; i++) ss += v[i] * v[i];
  const inv = 1.0 / Math.max(Math.sqrt(ss), 1e-12);
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] * inv;
  return out;
}

export class Embedder {
  static async create({ wasmBase, model, backend = 'GPU' }) {
    await getOrLoadGlobalLiteRtLm(wasmBase);
    const engine = await EmbeddingEngine.create({
      model,
      backend: backend === 'CPU' ? Backend.CPU : Backend.GPU,
      minInputLength: MIN_INPUT_LENGTH,
      maxInputLength: MAX_INPUT_LENGTH,
    });
    return new Embedder(engine, backend);
  }

  constructor(engine, backend) {
    this.engine = engine;
    this.backend = backend;
    this.cache = new Map();
    this._queue = Promise.resolve();
  }

  /** Serialize computeEmbedding calls on one EmbeddingEngine instance, halving on token-cap overflow like Python. */
  async embed(text) {
    const cached = this.cache.get(text);
    if (cached) return cached;
    const job = this._queue.then(async () => {
      const again = this.cache.get(text);
      if (again) return again;
      let cur = text;
      while (true) {
        try {
          const res = await this.engine.computeEmbedding(EMBED_PREFIX + cur, { normalize: true });
          const vec = normalizeL2(res.embedding);
          if (this.cache.size >= CACHE_LIMIT) this.cache.clear();
          this.cache.set(text, vec);
          return vec;
        } catch (err) {
          if (cur.length < 50 || !/exceed|max|length|token/i.test(String(err))) throw err;
          cur = cur.slice(0, Math.floor(cur.length / 2));
        }
      }
    });
    this._queue = job.catch(() => {});
    return job;
  }

  async embedPage(title, text) {
    return this.embed(pageContext(title, text));
  }

  async embedHost(host) {
    return this.embed(hostContext(host));
  }

  async close() {
    await this.engine.delete();
  }
}

export class EgMlp {
  constructor(spec, buffer) {
    this.inputDim = spec.input_dim;
    this.hiddenDim = spec.hidden_dim;
    this.eps = spec.eps;
    this.scale = spec.scale;
    this.prodScale = spec.prod_scale;

    let byteOff = 0;
    const take = (len) => {
      const arr = new Float32Array(buffer, byteOff, len);
      byteOff += len * 4;
      return arr;
    };
    this.w1 = take(this.hiddenDim * this.inputDim);  // [hiddenDim, inputDim] row-major
    this.b1 = take(this.hiddenDim);
    this.lnW = take(this.hiddenDim);
    this.lnB = take(this.hiddenDim);
    this.w2 = take(this.hiddenDim);
    this.b2 = take(1)[0];
  }

  static async load(base) {
    const [spec, buffer] = await Promise.all([
      fetch(`${base}/eg_mlp.json`).then((r) => r.json()),
      fetch(`${base}/eg_mlp.bin`).then((r) => r.arrayBuffer()),
    ]);
    return new EgMlp(spec, buffer);
  }

  /** Score two 768-d vectors (xp, xh): Linear(2304, 128) -> LayerNorm -> SiLU -> Linear(128, 1). */
  score(xpRaw, xhRaw) {
    const xp = normalizeL2(xpRaw);
    const xh = normalizeL2(xhRaw);
    const d = xp.length;
    const x = new Float32Array(d * 3);
    const s = this.scale;
    const ps = this.prodScale * s;
    for (let i = 0; i < d; i++) {
      x[i] = xp[i] * s;
      x[d + i] = xh[i] * s;
      x[2 * d + i] = xp[i] * xh[i] * ps;
    }

    const H = this.hiddenDim;
    const D = this.inputDim;
    const h = new Float32Array(H);
    let mean = 0;
    for (let i = 0; i < H; i++) {
      let acc = this.b1[i];
      const row = i * D;
      for (let j = 0; j < D; j++) acc += this.w1[row + j] * x[j];
      h[i] = acc;
      mean += acc;
    }
    mean /= H;

    let varSum = 0;
    for (let i = 0; i < H; i++) {
      const diff = h[i] - mean;
      varSum += diff * diff;
    }
    const invStd = 1.0 / Math.sqrt(varSum / H + this.eps);

    let out = this.b2;
    for (let i = 0; i < H; i++) {
      const z = (h[i] - mean) * invStd * this.lnW[i] + this.lnB[i];
      const clamped = z < -40 ? -40 : z > 40 ? 40 : z;
      const silu = z / (1.0 + Math.exp(-clamped));
      out += silu * this.w2[i];
    }
    return out;
  }
}
