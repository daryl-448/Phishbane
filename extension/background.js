import { Visit } from './src/live.js';
import { settings, warningPage, warningKey, webOrigin } from './src/settings.js';

const tabs = new Map();
const pending = new Map();
const ports = new Set();
let prefs;
chrome.storage.local.setAccessLevel({ accessLevel: 'TRUSTED_CONTEXTS' });
const ready = settings().then(applySettings);

function enabled(origin) {
  return origin && !prefs.paused && !prefs.allowed.has(origin);
}

function badge(tabId, text, color, status) {
  const target = tabId === undefined ? {} : { tabId };
  return Promise.all([
    chrome.action.setBadgeBackgroundColor({ ...target, color }),
    chrome.action.setBadgeText({ ...target, text }),
    chrome.action.setTitle({ ...target, title: 'Phishbane' + (status ? ': ' + status : '') }),
  ]).catch(() => {}); // Tab closed during the update.
}

function applySettings(next) {
  prefs = next;
  if (prefs.paused) pending.clear();
  badge(undefined, prefs.paused ? 'II' : '', '#7a4800', prefs.paused ? 'Paused' : '');
  for (const [id, tab] of tabs) {
    if (Boolean(tab.visit) === Boolean(enabled(tab.origin))) {
      if (!tab.visit) showStatus(id, tab);
      continue;
    }
    delete tab.warning;
    tab.visit = enabled(tab.origin) ? new Visit(tab.origin, Date.now()) : null;
    showStatus(id, tab);
    for (const port of ports) {
      if (port.sender.tab.id === id) notify(port, tab);
    }
  }
}

function showStatus(id, tab) {
  if (prefs.paused) return badge(id, 'II', '#7a4800', 'Paused');
  if (!tab.visit) return badge(id, 'Off', '#52606c', 'Allowed site');
  return badge(id, '', '#08755c', '');
}

chrome.storage.local.onChanged.addListener(async () => {
  await ready;
  applySettings(await settings());
  // A previous worker's idle ports are gone. Reconnect existing documents on changes.
  for (const tab of await chrome.tabs.query({ url: ['http://*/*', 'https://*/*'] })) {
    chrome.tabs.sendMessage(tab.id, { kind: 'refresh' }).catch(() => {});
  }
});

chrome.webNavigation.onBeforeNavigate.addListener(async (d) => {
  if (d.frameId !== 0) return;
  await ready;
  if (enabled(webOrigin(d.url))) pending.set(d.tabId, d.url);
  else pending.delete(d.tabId);
});

chrome.webNavigation.onErrorOccurred.addListener((d) => {
  if (d.frameId === 0) pending.delete(d.tabId);
});

chrome.webNavigation.onCommitted.addListener(async (d) => {
  if (d.frameId !== 0 || d.documentLifecycle !== 'active') return;
  await ready;
  const id = d.tabId;
  const start = pending.get(id) || d.url;
  pending.delete(id);
  const previous = tabs.get(id);
  tabs.delete(id);
  if (d.url.startsWith(warningPage + '#')) return;
  chrome.storage.session.remove(warningKey(id));
  const origin = webOrigin(d.url);
  if (!origin) return;
  const redirect = d.transitionQualifiers.includes('client_redirect');
  const visit = enabled(origin) ? (redirect && previous?.visit) || new Visit(start, d.timeStamp) : null;
  visit?.nav(d.url, d.timeStamp);
  visit?.request({ timeStamp: d.timeStamp, url: d.url, method: 'GET', type: 'main_frame' });
  const tab = { documentId: d.documentId, origin, visit };
  tabs.set(id, tab);
  showStatus(id, tab);
});

for (const ev of [chrome.webNavigation.onHistoryStateUpdated, chrome.webNavigation.onReferenceFragmentUpdated]) {
  ev.addListener((d) => {
    const tab = tabs.get(d.tabId);
    if (d.frameId === 0 && tab?.documentId === d.documentId) tab.visit?.nav(d.url, d.timeStamp);
  });
}

chrome.webRequest.onBeforeRequest.addListener((d) => {
  if (d.type !== 'main_frame') tabs.get(d.tabId)?.visit?.request(d);
}, { urls: ['http://*/*', 'https://*/*'] });

chrome.tabs.onRemoved.addListener((id) => {
  tabs.delete(id);
  pending.delete(id);
  chrome.storage.session.remove(warningKey(id));
});

function notify(port, tab) {
  try { port.postMessage({ enabled: Boolean(tab?.visit) }); } catch { ports.delete(port); }
}

chrome.runtime.onConnect.addListener((port) => {
  const sender = port.sender;
  if (!sender.tab || !['top', 'frame'].includes(port.name)) return;
  const id = sender.tab.id;
  ports.add(port);
  port.onDisconnect.addListener(() => ports.delete(port));
  const connected = ready.then(async () => {
    // A suspended worker may have missed the start of an already open document.
    if (!tabs.has(id)) {
      const frame = await chrome.webNavigation.getFrame({ tabId: id, frameId: 0 }).catch(() => null);
      const origin = webOrigin(frame?.url);
      if (origin && !tabs.has(id) && ports.has(port)) {
        tabs.set(id, { documentId: frame.documentId, origin,
          visit: enabled(origin) ? new Visit(frame.url, Date.now()) : null });
        showStatus(id, tabs.get(id));
      }
    }
    notify(port, tabs.get(id));
  });
  port.onMessage.addListener(async (msg) => {
    await connected;
    const tab = tabs.get(id);
    if (!tab?.visit || (sender.frameId === 0 && tab.documentId !== sender.documentId)) return;
    if (msg.kind === 'event') tab.visit.push(msg.event);
    if (msg.kind === 'fetches') tab.visit.sawFetches(msg.urls);
    if (msg.kind === 'point' && sender.frameId === 0 && webOrigin(msg.url) === tab.origin) {
      score(id, tab, msg).catch(() => {
        if (tabs.get(id) === tab && tab.visit) badge(id, '?', '#7a4800', 'Check unavailable');
      });
    }
  });
});

let creating;
async function ensureOffscreen() {
  if (!(await chrome.offscreen.hasDocument())) {
    creating ??= chrome.offscreen.createDocument({
      url: 'offscreen.html', reasons: ['DOM_PARSER'],
      justification: 'Parse page snapshots and run the phishing models on the device.',
    }).finally(() => { creating = null; });
    await creating;
  }
}

async function score(id, tab, msg) {
  const visit = tab.visit;
  const current = () => tabs.get(id) === tab && tab.visit === visit && !tab.warning;
  const t0 = performance.now();
  await ensureOffscreen();
  if (!current()) return;
  const out = await chrome.runtime.sendMessage({
    target: 'offscreen', kind: 'score', record: visit.record, url: msg.url, html: msg.html,
  });
  if (!current()) return;
  if (!out || out.error) throw new Error('Scoring failed');
  visit.risk[msg.name] = out.risk;
  const risk = visit.maxRisk();
  const flagged = risk > out.threshold;
  // Only local test harnesses opt into collecting diagnostics.
  self.__antiphishLog?.push({ tabId: id, point: msg.name, url: msg.url, risk, flagged, out,
    timing: { serialize: msg.serializeMs, total: Date.now() - msg.at, worker: performance.now() - t0, ...out.ms } });
  if (!flagged) return;

  // The page cannot supply a destination, dismiss the warning or grant itself an exception.
  // Keep the return URL out of the address bar, synced history and persistent storage.
  const frame = await chrome.webNavigation.getFrame({ tabId: id, frameId: 0 });
  if (!current() || frame?.documentId !== tab.documentId || webOrigin(frame.url) !== tab.origin) return;
  const token = crypto.randomUUID();
  tab.warning = token;
  const key = warningKey(id);
  try {
    await chrome.storage.session.set({ [key]: { token, url: frame.url } });
    if (tabs.get(id) !== tab || tab.visit !== visit) {
      await chrome.storage.session.remove(key);
      return;
    }
    await chrome.tabs.update(id, { url: warningPage + '#' + token });
    badge(id, '!', '#ad301e', 'Possible phishing');
  } catch (err) {
    delete tab.warning;
    await chrome.storage.session.remove(key);
    throw err;
  }
}
