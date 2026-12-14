// Keep field detection and all scoring triggers isolated from the page. Only aggregate
// API counts cross the page-world boundary; they are untrusted features, never commands.
(() => {
  const topFrame = window === window.top;
  const doc = crypto.randomUUID?.() || String(Math.random());
  let port;
  let enabled = false;
  let loadedTimer, credentialTimer, hiddenTimer, mutationTimer;
  let focused = false;
  const send = (msg) => {
    if (!enabled || !port) return;
    try { port.postMessage(msg); } catch { configure(false); }
  };
  const event = (type, fields) => send({ kind: 'event', event: {
    type, doc, src: 'page', t: performance.timeOrigin + performance.now(), ...fields,
  } });
  const ask = (name) => {
    if (!enabled || !topFrame) return;
    const at = Date.now();
    const t0 = performance.now();
    let html = document.doctype ? new XMLSerializer().serializeToString(document.doctype) : '';
    html += document.documentElement?.outerHTML || '';
    send({ kind: 'point', name, at, html, url: location.href, serializeMs: performance.now() - t0 });
  };

  // Credential fields. This is the exact rule DESIGN.md defers to. Precedence: password, otp, card, identifier.
  const FIELD_TYPES = Object.assign(Object.create(null), { text: 1, email: 1, tel: 1, number: 1, search: 1, url: 1 });
  const ID_NAME = /user|log[\s_-]?in|e-?mail|account|phone/i;
  const OTP_NAME = /one[\s_-]?time|(^|[^a-z])otp|(^|[^a-z])pin([^a-z]|$)|passcode|verification[\s_-]?code|2fa|mfa|totp/i;
  const CARD_NAME = /card[\s_-]?(number|num|no)|cc[\s_-]?(number|num|no)|cvv|cvc/i;
  const isInput = (el) => el && el.nodeType === 1 && el.localName === 'input' && el.namespaceURI === 'http://www.w3.org/1999/xhtml';
  const attr = (el, name) => el.getAttribute(name);
  const kindOf = (el) => {
    const type = el.type;
    if (type === 'password') return 'password';
    if (!FIELD_TYPES[type]) return null;
    const tokens = (attr(el, 'autocomplete') || '').toLowerCase().split(/\s+/);
    let label = '';
    const labels = el.labels;
    for (let i = 0; labels && i < labels.length; i++) label += ' ' + (labels[i].textContent || '').slice(0, 200);
    const names = [attr(el, 'name'), attr(el, 'id'), attr(el, 'placeholder'), attr(el, 'aria-label'), label].join(' ');
    let ac = '';
    for (let i = 0; i < tokens.length; i++) {
      const t = tokens[i];
      if (t === 'one-time-code') return 'otp';
      if (t.slice(0, 3) === 'cc-') ac = ac || 'card';
      else if (t === 'username' || t === 'email' || t.slice(0, 3) === 'tel') ac = ac || 'identifier';
    }
    if (OTP_NAME.test(names)) return 'otp';
    if (ac === 'card' || CARD_NAME.test(names)) return 'card';
    if (ac === 'identifier' || type === 'email' || type === 'tel' || (type === 'text' && ID_NAME.test(names))) return 'identifier';
    return null;
  };
  const visible = (el) => {
    if (!el.isConnected) return false;
    if (!el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) return false;
    const r = el.getBoundingClientRect();
    return r.width >= 2 && r.height >= 2 && r.right + window.scrollX > 0 && r.bottom + window.scrollY > 0;
  };

  let fields;
  const hidden = new Set();
  let nextField = 0;
  function consider(el, via) {
    if (!isInput(el)) return;
    const kind = kindOf(el);
    if (!kind) return;
    const known = fields.get(el);
    if (known?.kind === kind && known.visible) return;
    const shown = visible(el);
    if (known?.kind === kind && !shown) return;
    const path = known?.path ?? String(++nextField);
    fields.set(el, { path, kind, visible: shown });
    event('credential_field', { path, kind, visible: shown, via });
    if (!shown) {
      hidden.add(el);
      if (!hiddenTimer) hiddenTimer = setTimeout(checkHidden, 1000);
    } else if (topFrame) {
      hidden.delete(el);
      clearTimeout(credentialTimer);
      credentialTimer = setTimeout(() => ask('credential'), 300);
    }
  }
  function checkHidden() {
    hiddenTimer = null;
    for (const el of hidden) {
      if (!el.isConnected || visible(el)) hidden.delete(el);
      if (el.isConnected) consider(el, 'mutation');
    }
    if (hidden.size && !hiddenTimer) hiddenTimer = setTimeout(checkHidden, 1000);
  }

  const tags = new Map(Object.entries({ form: 'forms', input: 'inputs', iframe: 'iframes',
    frame: 'iframes', script: 'scripts' }));
  let counted;
  let mutations;
  function count(node, via) {
    const key = tags.get(node.localName);
    if (!key || counted.has(node)) return;
    counted.add(node);
    mutations[key]++;
    if (key === 'inputs') consider(node, via);
  }
  const observer = new MutationObserver((records) => {
    const via = document.readyState === 'loading' ? 'parse' : 'mutation';
    for (const r of records) {
      if (r.type === 'attributes') {
        mutations.attributes++;
        consider(r.target, via);
      } else {
        mutations.added += r.addedNodes.length;
        mutations.removed += r.removedNodes.length;
        for (const node of r.addedNodes) {
          if (node.nodeType !== 1) continue;
          count(node, via);
          for (const el of node.querySelectorAll('form,input,iframe,frame,script')) count(el, via);
        }
      }
    }
    scheduleMutations();
  });
  function resetMutations() {
    mutations = { added: 0, removed: 0, attributes: 0, forms: 0, inputs: 0, iframes: 0, scripts: 0 };
  }
  function scheduleMutations() {
    mutationTimer ??= setTimeout(() => {
      mutationTimer = null;
      event('mutations', mutations);
      resetMutations();
    }, 250);
  }

  const resources = new PerformanceObserver((list) => {
    const urls = list.getEntries().filter((r) => r.initiatorType === 'fetch').map((r) => r.name);
    if (urls.length) send({ kind: 'fetches', urls });
  });
  const seen = new Set();
  let lastCounts = -Infinity;
  window.addEventListener('__antiphish_counts', (e) => {
    if (!enabled || typeof e.detail !== 'string' || e.detail.length > 4096 || performance.now() - lastCounts < 200) return;
    lastCounts = performance.now();
    let raw;
    try { raw = JSON.parse(e.detail); } catch { return; }
    if (!raw || typeof raw !== 'object') return;
    const counts = Object.create(null);
    for (const [api, n] of Object.entries(raw)) {
      if (!Number.isSafeInteger(n) || n < 1 || api.length > 64) continue;
      counts[api] = n;
      if (!seen.has(api) && seen.size < 64) {
        seen.add(api);
        event('api_first', { api });
      }
    }
    event('counts', { counts });
  }, true);

  document.addEventListener('focus', (e) => {
    if (!port && isInput(e.target)) connect();
    if (enabled && topFrame && !focused && isInput(e.target) && kindOf(e.target)) {
      focused = true;
      ask('focus');
    }
  }, true);
  document.addEventListener('submit', () => event('submit'), true);
  function domReady() {
    event('dom_ready');
    if (topFrame) loadedTimer = setTimeout(() => ask('loaded'), 18000);
  }
  function loaded() {
    event('load');
    clearTimeout(loadedTimer);
    if (topFrame) loadedTimer = setTimeout(() => ask('loaded'), 3000);
  }
  document.addEventListener('DOMContentLoaded', () => { if (enabled) domReady(); }, { once: true });
  window.addEventListener('load', () => { if (enabled) loaded(); }, { once: true });

  function configure(active) {
    window.dispatchEvent(new CustomEvent('__antiphish_active', { detail: active }));
    if (enabled === active) return;
    enabled = active;
    if (!active) {
      observer.disconnect();
      resources.disconnect();
      hidden.clear();
      clearTimeout(loadedTimer);
      clearTimeout(credentialTimer);
      clearTimeout(hiddenTimer);
      clearTimeout(mutationTimer);
      hiddenTimer = mutationTimer = null;
      return;
    }
    focused = false;
    counted = new WeakSet();
    fields = new WeakMap();
    seen.clear();
    event('doc_start', { top: topFrame });
    resetMutations();
    // The worker's permission check may finish after parsing has started.
    const walker = document.createTreeWalker(document);
    while (walker.nextNode()) {
      mutations.added++;
      count(walker.currentNode, 'parse');
    }
    scheduleMutations();
    observer.observe(document, { childList: true, subtree: true, attributes: true });
    resources.observe({ type: 'resource', buffered: true });
    if (document.readyState !== 'loading') domReady();
    if (document.readyState === 'complete') loaded();
  }
  function connect() {
    try { port = chrome.runtime.connect({ name: topFrame ? 'top' : 'frame' }); }
    catch { return; } // extension reloaded
    port.onMessage.addListener((msg) => configure(msg.enabled));
    port.onDisconnect.addListener(() => {
      port = null;
      configure(false);
      // Let an idle worker sleep. A new field, focus or settings change wakes it.
      idle.observe(document, { childList: true, subtree: true });
    });
    idle.disconnect();
  }
  const idle = new MutationObserver((records) => {
    for (const r of records) {
      for (const node of r.addedNodes) {
        if (isInput(node) || node.querySelector?.('input')) return connect();
      }
    }
  });
  chrome.runtime.onMessage.addListener((msg) => {
    if (!port && msg.kind === 'refresh') connect();
  });
  connect();
  document.addEventListener('visibilitychange', () => {
    if (!port && document.visibilityState === 'visible') connect();
  });
  window.addEventListener('pageshow', (e) => { if (e.persisted && !port) connect(); });
})();
