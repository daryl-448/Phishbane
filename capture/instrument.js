// Main-world instrumentation shared by the crawler (U4) and the extension (U6). DESIGN.md "Live capture" is the spec.
(() => {
  const W = window;
  const KEY = Symbol.for('__antiphish');
  try {
    if (W[KEY]) { W[KEY](); return; }
  } catch (e) { return; }

  // Originals, saved before page scripts run so later overwrites cannot break the transport.
  const R = Reflect, apply = R.apply, construct = R.construct, ProxyC = Proxy, WM = WeakMap;
  const wmGet = WM.prototype.get, wmSet = WM.prototype.set, wmHas = WM.prototype.has;
  const create = Object.create, keys = Object.keys, getDesc = Object.getOwnPropertyDescriptor, defProp = Object.defineProperty;
  const dispatch = EventTarget.prototype.dispatchEvent, listen = EventTarget.prototype.addEventListener;
  const CE = CustomEvent, stringify = JSON.stringify, MO = MutationObserver, observe = MO.prototype.observe;
  const gcs = W.getComputedStyle, perf = W.performance, perfNow = Performance.prototype.now, origin = perf.timeOrigin;
  const random = Math.random, setT = W.setTimeout, esc = W.CSS && W.CSS.escape;
  const checkVis = Element.prototype.checkVisibility, rect = Element.prototype.getBoundingClientRect;
  const getAttr = Element.prototype.getAttribute, qsa = Element.prototype.querySelectorAll, dqsa = Document.prototype.querySelectorAll;
  const inputValue = getDesc(HTMLInputElement.prototype, 'value').get, textareaValue = getDesc(HTMLTextAreaElement.prototype, 'value').get;
  const inputForm = getDesc(HTMLInputElement.prototype, 'form').get, formElements = getDesc(HTMLFormElement.prototype, 'elements').get;
  const formAction = getDesc(HTMLFormElement.prototype, 'action').get, formMethod = getDesc(HTMLFormElement.prototype, 'method').get;
  const docTitle = getDesc(Document.prototype, 'title').get, docBody = getDesc(Document.prototype, 'body').get;
  const innerText = getDesc(HTMLElement.prototype, 'innerText').get;
  const EVENT = '__antiphish';

  const now = () => origin + apply(perfNow, perf, []);
  const rid = () => { let s = ''; while (s.length < 12) s += apply(random, Math, []).toString(36).slice(2); return s.slice(0, 12); };
  const guard = (fn) => function () { try { return apply(fn, this, arguments); } catch (e) {} };
  const on = (target, type, fn) => apply(listen, target, [type, guard(fn), true]);

  let doc = null;

  const send = (d, type, fields) => {
    if (d !== doc || d.busy) return;
    d.busy = true;
    try {
      const e = create(null);
      e.t = now(); e.src = 'page'; e.doc = d.id; e.type = type;
      if (fields) { const ks = keys(fields); for (let i = 0; i < ks.length; i++) if (!(ks[i] in e)) e[ks[i]] = fields[ks[i]]; }
      apply(dispatch, W, [new CE(EVENT, { detail: apply(stringify, null, [e]) })]);
    } catch (err) {
    } finally { d.busy = false; }
  };

  // Counts: sent when changed, at most once per second, and before each key event.
  const flushCounts = (d) => {
    if (!d.dirty) return;
    d.dirty = false;
    d.lastCounts = now();
    const c = create(null), ks = keys(d.counts);
    for (let i = 0; i < ks.length; i++) c[ks[i]] = d.counts[ks[i]];
    send(d, 'counts', { counts: c });
  };
  const hit = (name, category) => {
    const d = doc;
    if (!d) return;
    if (d.counts[name] === undefined) { d.counts[name] = 1; send(d, 'api_first', { api: name, category }); } else d.counts[name]++;
    d.dirty = true;
    if (!d.countsTimer) {
      const wait = d.lastCounts + 1000 - now();
      d.countsTimer = apply(setT, W, [guard(() => { d.countsTimer = 0; if (d === doc) flushCounts(d); }), wait > 0 ? wait : 0]);
    }
  };

  // Wrapped APIs. A wrapper counts, emits api_first once per document, and calls the original.
  const natives = new WM();
  const wrap = (fn, name, category, tap) => {
    const tick = (self, args) => {
      try {
        hit(name, category);
        const v = tap && tap(self, args);
        if (v) hit(name + ':' + v, category);
      } catch (e) {}
    };
    const p = new ProxyC(fn, {
      apply(t, self, args) { tick(self, args); return apply(t, self, args); },
      construct(t, args, nt) { tick(undefined, args); return construct(t, args, nt); },
    });
    apply(wmSet, natives, [p, fn]);
    return p;
  };
  const toStr = Function.prototype.toString;
  const toStrP = new ProxyC(toStr, {
    apply(t, self, args) { const o = apply(wmGet, natives, [self]); return apply(t, o === undefined ? self : o, args); },
  });
  apply(wmSet, natives, [toStrP, toStr]);
  defProp(Function.prototype, 'toString', { value: toStrP });

  const LISTENER_GROUPS = Object.assign(create(null), {
    keydown: 'key', keyup: 'key', keypress: 'key',
    mousemove: 'pointer', mousedown: 'pointer', mouseup: 'pointer', pointermove: 'pointer', pointerdown: 'pointer',
    pointerup: 'pointer', touchstart: 'pointer', touchmove: 'pointer', touchend: 'pointer',
    scroll: 'scroll', wheel: 'scroll', copy: 'clipboard', cut: 'clipboard', paste: 'clipboard',
    contextmenu: 'contextmenu', beforeunload: 'beforeunload', unload: 'beforeunload',
    devicemotion: 'sensor', deviceorientation: 'sensor', deviceorientationabsolute: 'sensor',
  });
  const CLIPBOARD_COMMANDS = Object.assign(create(null), { copy: 'copy', cut: 'cut', paste: 'paste' });
  const stringArg = (self, a) => typeof a[0] === 'string' && 'string';
  const listenerGroup = (self, a) => typeof a[0] === 'string' && LISTENER_GROUPS[a[0]];
  const clipboardCommand = (self, a) => typeof a[0] === 'string' && CLIPBOARD_COMMANDS[a[0].toLowerCase()];
  const formSubmit = (self) => { submitted(self, 'call'); };

  // [api, target, property, kind, category, tap]. kind: method | getter | setter | ctor.
  const APIS = [
    ['eval', 'window', 'eval', 'method', 'code'],
    ['Function', 'window', 'Function', 'ctor', 'code'],
    ['setTimeout', 'window', 'setTimeout', 'method', 'code', stringArg],
    ['setInterval', 'window', 'setInterval', 'method', 'code', stringArg],
    ['document.write', 'Document.prototype', 'write', 'method', 'code'],
    ['document.writeln', 'Document.prototype', 'writeln', 'method', 'code'],
    ['atob', 'window', 'atob', 'method', 'code'],
    ['document.cookie.get', 'Document.prototype', 'cookie', 'getter', 'storage'],
    ['document.cookie.set', 'Document.prototype', 'cookie', 'setter', 'storage'],
    ['Storage.getItem', 'Storage.prototype', 'getItem', 'method', 'storage'],
    ['Storage.setItem', 'Storage.prototype', 'setItem', 'method', 'storage'],
    ['indexedDB.open', 'IDBFactory.prototype', 'open', 'method', 'storage'],
    ['geolocation.getCurrentPosition', 'Geolocation.prototype', 'getCurrentPosition', 'method', 'device'],
    ['geolocation.watchPosition', 'Geolocation.prototype', 'watchPosition', 'method', 'device'],
    ['getUserMedia', 'MediaDevices.prototype', 'getUserMedia', 'method', 'device'],
    ['Notification.requestPermission', 'Notification', 'requestPermission', 'method', 'device'],
    ['permissions.query', 'Permissions.prototype', 'query', 'method', 'device'],
    ['canvas.toDataURL', 'HTMLCanvasElement.prototype', 'toDataURL', 'method', 'fingerprint'],
    ['canvas.toBlob', 'HTMLCanvasElement.prototype', 'toBlob', 'method', 'fingerprint'],
    ['canvas.getImageData', 'CanvasRenderingContext2D.prototype', 'getImageData', 'method', 'fingerprint'],
    ['webgl.getParameter', 'WebGLRenderingContext.prototype', 'getParameter', 'method', 'fingerprint'],
    ['webgl2.getParameter', 'WebGL2RenderingContext.prototype', 'getParameter', 'method', 'fingerprint'],
    ['navigator.userAgent', 'Navigator.prototype', 'userAgent', 'getter', 'fingerprint'],
    ['navigator.plugins', 'Navigator.prototype', 'plugins', 'getter', 'fingerprint'],
    ['navigator.webdriver', 'Navigator.prototype', 'webdriver', 'getter', 'fingerprint'],
    ['fetch', 'window', 'fetch', 'method', 'network'],
    ['XMLHttpRequest.open', 'XMLHttpRequest.prototype', 'open', 'method', 'network'],
    ['XMLHttpRequest.send', 'XMLHttpRequest.prototype', 'send', 'method', 'network'],
    ['sendBeacon', 'Navigator.prototype', 'sendBeacon', 'method', 'network'],
    ['WebSocket', 'window', 'WebSocket', 'ctor', 'network'],
    ['serviceWorker.register', 'ServiceWorkerContainer.prototype', 'register', 'method', 'network'],
    ['form.submit', 'HTMLFormElement.prototype', 'submit', 'method', 'network', formSubmit],
    ['window.open', 'window', 'open', 'method', 'network'],
    ['clipboard.writeText', 'Clipboard.prototype', 'writeText', 'method', 'clipboard'],
    ['clipboard.readText', 'Clipboard.prototype', 'readText', 'method', 'clipboard'],
    ['execCommand', 'Document.prototype', 'execCommand', 'method', 'clipboard', clipboardCommand],
    ['history.pushState', 'History.prototype', 'pushState', 'method', 'history'],
    ['history.replaceState', 'History.prototype', 'replaceState', 'method', 'history'],
    ['Worker', 'window', 'Worker', 'ctor', 'worker'],
    ['SharedWorker', 'window', 'SharedWorker', 'ctor', 'worker'],
    ['WebAssembly.instantiate', 'WebAssembly', 'instantiate', 'method', 'worker'],
    ['WebAssembly.instantiateStreaming', 'WebAssembly', 'instantiateStreaming', 'method', 'worker'],
    ['WebAssembly.compile', 'WebAssembly', 'compile', 'method', 'worker'],
    ['addEventListener', 'EventTarget.prototype', 'addEventListener', 'method', 'listener', listenerGroup],
  ];
  const resolve = (path) => {
    let o = W;
    const parts = path.split('.');
    for (let i = parts[0] === 'window' ? 1 : 0; i < parts.length && o; i++) o = o[parts[i]];
    return o;
  };
  for (let i = 0; i < APIS.length; i++) {
    try {
      const [name, path, prop, kind, category, tap] = APIS[i];
      const target = resolve(path);
      const d = target && getDesc(target, prop);
      const slot = kind === 'getter' ? 'get' : kind === 'setter' ? 'set' : 'value';
      if (!d || typeof d[slot] !== 'function') continue;
      const original = d[slot];
      d[slot] = wrap(original, name, category, tap);
      defProp(target, prop, d);
      if (kind === 'ctor' && original.prototype) defProp(original.prototype, 'constructor', { value: d.value });
    } catch (e) {}
  }

  // Credential fields. This is the exact rule DESIGN.md defers to. Precedence: wallet_secret, password, otp, a text input
  // named as a password, card, identifier. A textarea can only be wallet_secret. Names are the name, id, placeholder,
  // aria-label, and label text, with camelCase, _, -, and . split into lowercase words.
  const FIELD_TYPES = Object.assign(create(null), { text: 1, email: 1, tel: 1, number: 1, search: 1, url: 1 });
  const ID_NAME = /user|log[\s_-]?in|e ?mail|account|phone/;
  const OTP_NAME = /one[\s_-]?time|(^|[^a-z])otp|(^|[^a-z])pin([^a-z]|$)|passcode|verification[\s_-]?code|2fa|mfa|totp/;
  const CARD_NAME = /card[\s_-]?(number|num|no)|cc[\s_-]?(number|num|no)|cvv|cvc/;
  const PASSWORD_NAME = /pass ?(?:word|wd)(?!less)|(?<![a-z])pwd(?![a-z])/;
  const KEY_NAME = /priv(?:ate)? ?keys?/;
  const PHRASE_NAME = /(?:seed|recovery|backup) ?(?:phrase|words?)|secret ?phrase|mnemonic|pass ?phrase|(?<!\d)(?:12|15|18|21|24) ?words?|(?:recovery|wallet) ?seed/;
  // The grid rule: 12, 18, or 24 text or password inputs in one group, on a page whose title or text names a phrase.
  const PAGE_PHRASE = /(?:recovery|seed|secret)[\s_-]*phrase|mnemonic/i;
  const GRID_SIZES = Object.assign(create(null), { 12: 1, 18: 1, 24: 1 });
  const isInput = (el) => el && el.nodeType === 1 && (el.localName === 'input' || el.localName === 'textarea') &&
    el.namespaceURI === 'http://www.w3.org/1999/xhtml';
  const attr = (el, name) => apply(getAttr, el, [name]);
  const namesOf = (el) => {
    let label = '';
    const labels = el.labels;
    for (let i = 0; labels && i < labels.length; i++) label += ' ' + (labels[i].textContent || '').slice(0, 200);
    return [attr(el, 'name'), attr(el, 'id'), attr(el, 'placeholder'), attr(el, 'aria-label'), label].join(' ')
      .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2').replace(/([a-z\d])([A-Z])/g, '$1 $2').replace(/[\s_.-]+/g, ' ').toLowerCase();
  };
  const secretOf = (names) => (KEY_NAME.test(names) ? 'key' : PHRASE_NAME.test(names) ? 'phrase' : null);
  // One scan or mutation batch reads each group's size and the page text at most once, so a scan stays linear.
  const batch = () => ({ forms: new WM(), loose: -1, phrase: null });
  const gridCount = (els, loose) => {
    let n = 0;
    for (let i = 0; i < els.length; i++) {
      const el = els[i], t = el.type;
      if (el.localName === 'input' && (t === 'text' || t === 'password') && !(loose && apply(inputForm, el, []))) n++;
    }
    return n;
  };
  const inGrid = (el, b) => {
    const form = apply(inputForm, el, []);
    let n;
    if (form) {
      n = apply(wmGet, b.forms, [form]);
      if (n === undefined) { n = gridCount(apply(formElements, form, []), false); apply(wmSet, b.forms, [form, n]); }
    } else {
      if (b.loose < 0) b.loose = gridCount(apply(dqsa, document, ['input']), true);
      n = b.loose;
    }
    if (!GRID_SIZES[n]) return false;
    if (b.phrase === null) {
      const body = apply(docBody, document, []);
      b.phrase = PAGE_PHRASE.test(apply(docTitle, document, []) + ' ' + (body ? apply(innerText, body, []) : ''));
    }
    return b.phrase;
  };
  const kindOf = (el, b) => {
    if (el.localName === 'textarea') return secretOf(namesOf(el)) ? 'wallet_secret' : null;
    const type = el.type;
    if (type !== 'password' && !FIELD_TYPES[type]) return null;
    const names = namesOf(el);
    if (secretOf(names) || ((type === 'text' || type === 'password') && inGrid(el, b))) return 'wallet_secret';
    if (type === 'password') return 'password';
    const tokens = (attr(el, 'autocomplete') || '').toLowerCase().split(/\s+/);
    let ac = '';
    for (let i = 0; i < tokens.length; i++) {
      const t = tokens[i];
      if (t === 'one-time-code') return 'otp';
      if (t === 'current-password' || t === 'new-password') ac = ac || 'password';
      else if (t.slice(0, 3) === 'cc-') ac = ac || 'card';
      else if (t === 'username' || t === 'email' || t.slice(0, 3) === 'tel') ac = ac || 'identifier';
    }
    if (OTP_NAME.test(names)) return 'otp';
    if (type === 'text' && (ac === 'password' || PASSWORD_NAME.test(names))) return 'password';
    if (ac === 'card' || CARD_NAME.test(names)) return 'card';
    if (ac === 'identifier' || type === 'email' || type === 'tel' || (type === 'text' && ID_NAME.test(names))) return 'identifier';
    return null;
  };
  const visible = (el) => {
    if (!el.isConnected) return false;
    if (checkVis) {
      if (!apply(checkVis, el, [{ checkOpacity: true, checkVisibilityCSS: true }])) return false;
    } else {
      const s = apply(gcs, W, [el]);
      if (s.display === 'none' || s.visibility !== 'visible' || +s.opacity === 0) return false;
    }
    const r = apply(rect, el, []);
    return r.width >= 2 && r.height >= 2 && r.right + W.scrollX > 0 && r.bottom + W.scrollY > 0;
  };
  // A CSS path from the document root that a CSS engine resolves to this element.
  const pathOf = (el) => {
    let path = '';
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
      const tag = esc ? esc(n.localName) : n.localName;
      if (!n.parentElement) { path = tag + (path ? ' > ' + path : ''); break; }
      let i = 1;
      for (let s = n.previousElementSibling; s; s = s.previousElementSibling) i++;
      path = tag + ':nth-child(' + i + ')' + (path ? ' > ' + path : '');
    }
    return path;
  };
  const viaNow = () => (document.readyState === 'loading' ? 'parse' : 'mutation');
  const fieldEvent = (d, el, kind, vis, via) => {
    flushCounts(d);
    send(d, 'credential_field', {
      path: pathOf(el), kind, visible: vis, via, input_type: el.type,
      name: attr(el, 'name'), id: attr(el, 'id'), autocomplete: attr(el, 'autocomplete'),
      ...(kind === 'wallet_secret' ? { secret: secretOf(namesOf(el)) || 'phrase' } : null),
    });
  };
  const consider = (d, el, via, b) => {
    if (apply(wmHas, d.fields, [el])) return;
    const kind = kindOf(el, b);
    if (!kind) return;
    const vis = visible(el);
    apply(wmSet, d.fields, [el, kind]);
    if (!vis) { d.hidden[d.hidden.length] = el; if (!d.hiddenTimer) pollHidden(d); }
    fieldEvent(d, el, kind, vis, via);
  };
  const checkHidden = (d) => {
    const still = [], b = batch();
    for (let i = 0; i < d.hidden.length; i++) {
      const el = d.hidden[i];
      if (!el.isConnected) continue;
      if (visible(el)) fieldEvent(d, el, kindOf(el, b) || apply(wmGet, d.fields, [el]), true, viaNow());
      else still[still.length] = el;
    }
    d.hidden = still;
  };
  const pollHidden = (d) => {
    d.hiddenTimer = apply(setT, W, [guard(() => {
      d.hiddenTimer = 0;
      if (d !== doc) return;
      checkHidden(d);
      if (d.hidden.length) pollHidden(d);
    }), 1000]);
  };
  const scan = (d, via) => {
    const all = apply(dqsa, document, ['input,textarea']), b = batch();
    for (let i = 0; i < all.length; i++) consider(d, all[i], via, b);
  };

  // DOM mutations, summed over windows of at most 250 ms.
  const ADDED = Object.assign(create(null), { form: 'forms', input: 'inputs', iframe: 'iframes', frame: 'iframes', script: 'scripts' });
  const zeroMutations = () => ({ added: 0, removed: 0, attributes: 0, forms: 0, inputs: 0, iframes: 0, scripts: 0 });
  const countAdded = (d, node, b) => {
    const m = d.mutations;
    const els = [node];
    const inner = apply(qsa, node, ['form,input,textarea,iframe,frame,script']);
    for (let i = 0; i < inner.length; i++) els[els.length] = inner[i];
    for (let i = 0; i < els.length; i++) {
      const el = els[i], field = ADDED[el.localName], input = isInput(el);
      if ((!field && !input) || apply(wmHas, d.counted, [el])) continue;
      apply(wmSet, d.counted, [el, 1]);
      if (field) m[field]++;
      if (input) consider(d, el, viaNow(), b);
    }
  };
  const onMutations = (d) => guard((records) => {
    if (d !== doc) return;
    const m = d.mutations, b = batch();
    for (let i = 0; i < records.length; i++) {
      const r = records[i];
      if (r.type === 'attributes') {
        m.attributes++;
        if (isInput(r.target)) consider(d, r.target, viaNow(), b);
        continue;
      }
      m.added += r.addedNodes.length;
      m.removed += r.removedNodes.length;
      for (let j = 0; j < r.addedNodes.length; j++) if (r.addedNodes[j].nodeType === 1) countAdded(d, r.addedNodes[j], b);
    }
    if (d.hidden.length) checkHidden(d);
    if (!d.mutationsTimer) {
      d.mutationsTimer = apply(setT, W, [guard(() => {
        d.mutationsTimer = 0;
        const sum = d.mutations;
        d.mutations = zeroMutations();
        send(d, 'mutations', sum);
      }), 250]);
    }
  });

  const submitted = (form, via) => {
    const d = doc;
    if (!d) return;
    flushCounts(d);
    send(d, 'submit', { action: apply(formAction, form, []), method: apply(formMethod, form, []), via });
  };

  const start = () => {
    if (doc && doc.document === document) return;
    const d = {
      document, id: rid(), busy: false, counts: create(null), dirty: false, lastCounts: 0, countsTimer: 0,
      fields: new WM(), counted: new WM(), hidden: [], hiddenTimer: 0, mutations: zeroMutations(), mutationsTimer: 0,
    };
    doc = d;
    const mine = (fn) => (e) => { if (d === doc) fn(e); };
    send(d, 'doc_start', { url: location.href, top: W === W.top, referrer: document.referrer });
    apply(observe, new MO(onMutations(d)), [document, { childList: true, subtree: true, attributes: true }]);
    on(document, 'DOMContentLoaded', mine(() => { send(d, 'dom_ready'); scan(d, 'parse'); }));
    on(W, 'load', mine(() => send(d, 'load')));
    on(W, 'pagehide', mine(() => { flushCounts(d); send(d, 'pagehide'); }));
    on(document, 'focus', mine((e) => {
      const el = e.target;
      if (!isInput(el)) return;
      const kind = kindOf(el, batch());
      flushCounts(d);
      send(d, 'focus', { path: pathOf(el), credential: !!kind, kind });
    }));
    on(document, 'input', mine((e) => {
      const el = e.target;
      const kind = isInput(el) && kindOf(el, batch());
      if (!kind) return;
      flushCounts(d);
      const value = apply(el.localName === 'textarea' ? textareaValue : inputValue, el, []);
      send(d, 'input', { path: pathOf(el), kind, length: (value || '').length });
    }));
    on(document, 'submit', mine((e) => submitted(e.target, 'event')));
    scan(d, 'parse');
  };

  try {
    defProp(W, KEY, { value: guard(start) });
    start();
  } catch (e) {}
})();
