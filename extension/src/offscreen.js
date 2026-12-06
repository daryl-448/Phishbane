// The offscreen document: it holds the models and scores one decision point per message. It runs here, not in the
// service worker, because DOMParser exists only in a document, and a document stays loaded while the worker sleeps.

import { Scorer } from './scorer.js';

/** The brand verifier, on a hardware WebGPU adapter only: the model's external weights need WebGPU, and the bundle
 * rejects software adapters. Its usage logger's request is blocked by the manifest's connect-src 'self'. */
async function verifier() {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter || adapter.info?.isFallbackAdapter) return null;
    const { Verifier } = await import('./verifier.js');
    return await Verifier.create({ wasmBase: '../node_modules/@mediapipe/tasks-decision/wasm',
      model: '../model/verifier.litertlm' });
  } catch (err) {
    console.warn('anti-phish: no brand verifier', err);
    return null;
  }
}

const ready = verifier().then((v) => Scorer.load('../model', v));

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.target !== 'offscreen' || msg.kind !== 'score') return false;
  ready.then((scorer) => scorer.score(msg.url, msg.html, msg.record)).then(reply)
    .catch((err) => reply({ error: String(err) }));
  return true;
});
