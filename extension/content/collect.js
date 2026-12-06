// Isolated-world content script, in every frame. It forwards capture/instrument.js's events to the service worker,
// and in the top frame it asks for a risk at U5's decision points with a snapshot of the page:
// - `loaded`: 3 s after `load`, or 18 s after DOMContentLoaded without one, as the crawler's `loaded` snapshot;
// - `credential`: a visible credential field appears (debounced), so a risk is ready before the user reaches it;
// - `focus`: focus enters a credential field, before the first keystroke, the crawler's cutoff.
// The snapshot is the page serialized as Playwright's page.content() does, which U5's HTML snapshots are.
(() => {
  const TOP = window === window.top;
  const EVENT = '__antiphish';
  let port = null;
  const queue = [];

  const connect = () => {
    try {
      port = chrome.runtime.connect({ name: TOP ? 'top' : 'frame' });
    } catch (e) { port = null; return; }  // the extension was reloaded; this page's script is orphaned
    port.onDisconnect.addListener(() => { port = null; });
    if (TOP) port.onMessage.addListener(onVerdict);
  };
  const post = (msg) => {
    if (!port) connect();
    if (!port) return;
    try { port.postMessage(msg); } catch (e) { port = null; queue.push(msg); }
    while (port && queue.length) port.postMessage(queue.shift());
  };

  // The crawler injected instrument.js before the document had any node, so its mutation observer counted the
  // doctype and <html> that a content script finds already there. Those nodes are added to this document's first
  // `mutations` event, so `mut_added` counts what the crawler's did.
  let preexisting = 0;
  for (const walker = document.createTreeWalker(document, NodeFilter.SHOW_ALL); walker.nextNode();) preexisting++;
  let firstDoc = null;
  let ownNodes = 0;

  window.addEventListener(EVENT, (e) => {
    if (typeof e.detail !== 'string') return;
    let detail = e.detail;
    if ((preexisting || ownNodes) && (firstDoc === null || detail.includes('"mutations"'))) {
      try {
        const ev = JSON.parse(detail);
        if (firstDoc === null && ev.type === 'doc_start') firstDoc = ev.doc;
        if (preexisting && ev.type === 'mutations' && ev.doc === firstDoc && typeof ev.added === 'number') {
          ev.added += preexisting;
          preexisting = 0;
          detail = JSON.stringify(ev);
        } else if (ev.type === 'mutations' && ev.doc === firstDoc && ownNodes && typeof ev.added === 'number') {
          ev.added -= ownNodes;  // the warning's host element is ours, not the page's
          ownNodes = 0;
          detail = JSON.stringify(ev);
        }
      } catch (err) { /* forward the event as it came */ }
    }
    post({ kind: 'event', detail, at: Date.now() });
    if (TOP) watch(detail);
  }, true);

  // fetch() and XMLHttpRequest are both `xmlhttprequest` to webRequest, but U5's features count them apart. The
  // resource timing entry names the initiator once a response ends.
  try {
    new PerformanceObserver((list) => {
      const urls = list.getEntries().filter((r) => r.initiatorType === 'fetch').map((r) => r.name);
      if (urls.length) post({ kind: 'fetches', urls });
    }).observe({ type: 'resource', buffered: true });
  } catch (e) { /* no resource timing in this frame */ }

  if (!TOP) return;

  // The worker keeps a tab's timeline in memory, and Chrome stops an idle worker after 30 s.
  setInterval(() => { if (document.visibilityState === 'visible') post({ kind: 'alive' }); }, 20000);

  const snapshot = () => {
    let html = '';
    if (document.doctype) html = new XMLSerializer().serializeToString(document.doctype);
    if (document.documentElement) html += document.documentElement.outerHTML;
    return overlay ? html.replace(overlay.outerHTML, '') : html;  // the warning is ours, not the page's
  };
  const asked = new Set();
  const ask = (name) => {
    const t0 = performance.now();
    const html = snapshot();
    post({ kind: 'point', name, url: location.href, html, at: Date.now(), serializeMs: performance.now() - t0 });
  };

  let loadedTimer = null;
  const loaded = (delay) => {
    if (asked.has('loaded')) return;
    clearTimeout(loadedTimer);
    loadedTimer = setTimeout(() => { asked.add('loaded'); ask('loaded'); }, delay);
  };
  document.addEventListener('DOMContentLoaded', () => loaded(18000), { once: true });
  window.addEventListener('load', () => loaded(3000), { once: true });

  let credentialTimer = null;
  function watch(detail) {
    let e;
    try { e = JSON.parse(detail); } catch (err) { return; }
    if (e.type === 'credential_field' && e.visible === true) {
      clearTimeout(credentialTimer);
      credentialTimer = setTimeout(() => ask('credential'), 300);
    } else if (e.type === 'focus' && e.credential === true && !asked.has('focus')) {
      asked.add('focus');
      ask('focus');
    }
  }

  // The warning: a closed shadow root, so page styles and scripts cannot reach into it. The risk is a maximum over
  // points, so once a page is flagged later points cannot clear it, and the overlay's own DOM changes do not matter.
  let overlay = null;
  function onVerdict(msg) {
    if (msg.kind !== 'verdict' || !msg.flagged || overlay) return;
    const host = overlay = document.createElement('div');
    host.style.cssText = 'position:fixed;inset:0;z-index:2147483647';
    const root = host.attachShadow({ mode: 'closed' });
    root.innerHTML = `
      <style>
        .back{position:fixed;inset:0;background:rgba(20,0,0,.55);display:flex;align-items:center;justify-content:center;
          font:15px/1.45 system-ui,sans-serif}
        .card{background:#fff;color:#111;max-width:460px;margin:16px;padding:22px 24px;border-radius:10px;
          box-shadow:0 10px 40px rgba(0,0,0,.4)}
        h1{font-size:19px;margin:0 0 8px;color:#a00}
        p{margin:0 0 14px}
        button{font:inherit;padding:7px 14px;border-radius:6px;border:1px solid #888;background:#f4f4f4;cursor:pointer}
        button.leave{background:#a00;color:#fff;border-color:#a00;margin-right:8px}
      </style>
      <div class="back"><div class="card">
        <h1>This page may be phishing</h1>
        <p>The page's content and behaviour look like a phishing kit's. Do not enter a password, code, or card number
        here unless you are sure of the site.</p>
        <button class="leave">Leave the page</button><button class="stay">Continue anyway</button>
      </div></div>`;
    root.querySelector('.leave').addEventListener('click', () => { location.href = 'about:blank'; });
    root.querySelector('.stay').addEventListener('click', () => host.remove());
    ownNodes = 1;
    (document.body || document.documentElement).appendChild(host);
  }
})();
