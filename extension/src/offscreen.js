// The offscreen document: it holds the models and scores one decision point per message. It runs here, not in the
// service worker, because DOMParser exists only in a document, and a document stays loaded while the worker sleeps.

import { Scorer } from './scorer.js';

const ready = Scorer.load('../model');

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.target !== 'offscreen' || msg.kind !== 'score') return false;
  ready.then((scorer) => reply(scorer.score(msg.url, msg.html, msg.record)))
    .catch((err) => reply({ error: String(err) }));
  return true;
});
