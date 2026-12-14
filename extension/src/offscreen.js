// The offscreen document: holds the U9 two-tier models and scores one decision point per message.
// Tier 1 runs on CPU in <2 ms on 100% of pages. Tier 2 (@litert-lm/core EmbeddingEngine on WebGPU) is created
// lazily only when a page crosses Tier 1's 5% gate threshold, so normal browsing pays 0 ms and 0 GPU VRAM.

import { Scorer } from './scorer.js';

async function hasHardwareWebGpu() {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    return Boolean(adapter && !adapter.info?.isFallbackAdapter);
  } catch (err) {
    console.warn('anti-phish: WebGPU check failed', err);
    return false;
  }
}

async function createEmbedder() {
  const { Embedder } = await import('./embedder.js');
  return await Embedder.create({
    wasmBase: '../node_modules/@litert-lm/core/wasm/',
    model: '../model/embedder.litertlm',
    backend: 'GPU',
  });
}

const ready = hasHardwareWebGpu().then((gpu) => Scorer.load('../model', gpu ? createEmbedder : null));

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.target !== 'offscreen' || msg.kind !== 'score') return false;
  ready.then((scorer) => scorer.score(msg.url, msg.html, msg.record)).then(reply)
    .catch((err) => reply({ error: String(err) }));
  return true;
});
