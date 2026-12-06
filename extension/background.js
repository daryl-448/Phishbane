// Service worker: keeps each tab's visit (src/live.js), routes decision points to the offscreen scorer, and shows the
// verdict. It makes no network request of its own; the manifest's CSP allows connect-src 'self' only.

import { Visit } from './src/live.js';

const visits = new Map();   // tabId -> Visit
const pending = new Map();  // tabId -> URL of a main-frame navigation that has not committed
const ports = new Map();    // tabId -> the top frame's port

const visitOf = (tabId) => visits.get(tabId);

chrome.webNavigation.onBeforeNavigate.addListener((d) => {
  if (d.frameId === 0) pending.set(d.tabId, d.url);
});

chrome.webNavigation.onCommitted.addListener((d) => {
  if (d.frameId !== 0) return;
  const start = pending.get(d.tabId) || d.url;
  pending.delete(d.tabId);
  const current = visitOf(d.tabId);
  if (!current || !d.transitionQualifiers.includes('client_redirect')) visits.set(d.tabId, new Visit(start, d.timeStamp));
  visitOf(d.tabId).nav(d.url, d.timeStamp);
});

for (const ev of [chrome.webNavigation.onHistoryStateUpdated, chrome.webNavigation.onReferenceFragmentUpdated]) {
  ev.addListener((d) => { if (d.frameId === 0) visitOf(d.tabId)?.nav(d.url, d.timeStamp); });
}

chrome.webRequest.onBeforeRequest.addListener((d) => {
  if (d.tabId < 0) return;
  // A main-frame request starts the next visit; the old page's visit must not count it.
  if (d.type === 'main_frame') return;
  visitOf(d.tabId)?.request(d);
}, { urls: ['<all_urls>'] });

chrome.webNavigation.onCommitted.addListener((d) => {
  // The main-frame document request of a committed visit, as the crawler's first request.
  if (d.frameId === 0) visitOf(d.tabId)?.request({ timeStamp: d.timeStamp, url: d.url, method: 'GET', type: 'main_frame' });
});

chrome.tabs.onRemoved.addListener((tabId) => { visits.delete(tabId); pending.delete(tabId); ports.delete(tabId); });

chrome.runtime.onConnect.addListener((port) => {
  const tabId = port.sender?.tab?.id;
  if (tabId === undefined) return;
  if (port.name === 'top') {
    ports.set(tabId, port);
    port.onDisconnect.addListener(() => { if (ports.get(tabId) === port) ports.delete(tabId); });
  }
  port.onMessage.addListener((msg) => onMessage(tabId, port, msg));
});

function onMessage(tabId, port, msg) {
  const visit = visitOf(tabId);
  if (!visit) return;
  if (msg.kind === 'event') {
    let e;
    try { e = JSON.parse(msg.detail); } catch (err) { return; }
    if (e && typeof e === 'object' && !Array.isArray(e)) visit.push(e);
  } else if (msg.kind === 'fetches') {
    visit.sawFetches(msg.urls);
  } else if (msg.kind === 'point' && port.name === 'top') {
    score(tabId, visit, msg);
  }
}

let offscreen = null;
async function ensureOffscreen() {
  if (!offscreen) {
    offscreen = (async () => {
      if (!(await chrome.offscreen.hasDocument())) {
        await chrome.offscreen.createDocument({ url: 'offscreen.html', reasons: ['DOM_PARSER'],
          justification: 'Parse page snapshots and run the phishing models on the device.' });
      }
    })();
  }
  return offscreen;
}

async function score(tabId, visit, msg) {
  const t0 = performance.now();
  await ensureOffscreen();
  // A snapshot of the record: the scorer reads every event and request seen so far, as U5's `last` point does.
  const record = { task: visit.record.task, events: visit.record.events.slice(), requests: visit.record.requests.slice() };
  const out = await chrome.runtime.sendMessage({ target: 'offscreen', kind: 'score', record, url: msg.url, html: msg.html });
  if (!out || out.error || visitOf(tabId) !== visit) return;
  visit.risk[msg.name] = out.risk;
  const risk = visit.maxRisk();
  const flagged = risk > out.threshold;
  const timing = { serialize: msg.serializeMs, total: Date.now() - msg.at, worker: performance.now() - t0, ...out.ms };
  chrome.action.setBadgeText({ tabId, text: flagged ? '!' : '' });
  chrome.action.setBadgeBackgroundColor({ tabId, color: '#a00' });
  chrome.action.setTitle({ tabId, title: `anti-phish: risk ${risk.toFixed(2)} (warns above ${out.threshold.toFixed(2)})` });
  ports.get(tabId)?.postMessage({ kind: 'verdict', point: msg.name, risk, flagged, stage1: out.stage1, timing });
  self.__antiphishLog?.push({ tabId, point: msg.name, url: msg.url, risk, flagged, out, timing });
}

// Tests read this log through the service worker; it holds only what the scorer returned.
self.__antiphishLog = [];
self.__antiphishState = { visits, ports, pending };
