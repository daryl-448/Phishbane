// Main-world instrumentation shared by the crawler (U4) and the extension (U6). DESIGN.md "Live capture" is the spec.
(() => {
  const W = window;
  const KEY = Symbol.for('__antiphish');
  try {
    if (W[KEY]) { W[KEY](); return; }
  } catch (e) { return; }

  // Originals, saved before page scripts run so later overwrites cannot break the transport.
  const R = Reflect, apply = R.apply, construct = R.construct, ProxyC = Proxy, WM = WeakMap;
  const wmGet = WM.prototype.get, wmSet = WM.prototype.set, wmHas = WM.prototype.has, wmDelete = WM.prototype.delete;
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
  // A password word that no identifier word follows in the same name, so `loginPassword` names a password and
  // `password-reset-email` an email.
  const PASSWORD_NAME = new RegExp('(?:pass ?(?:word|wd)(?!less)|(?<![a-z])pwd(?![a-z]))(?![^|]*(?:' + ID_NAME.source + '))');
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
    return [attr(el, 'name'), attr(el, 'id'), attr(el, 'placeholder'), attr(el, 'aria-label'), label].join(' | ')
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
  // A field is reported once. The scan at the end of parsing reports a field again when the whole document makes it a
  // wallet_secret, as a grid that the parser had only partly built, or phrase words further down, do.
  const consider = (d, el, via, b, again) => {
    const had = apply(wmGet, d.fields, [el]);
    if (had && (!again || had === 'wallet_secret')) return;
    const kind = kindOf(el, b);
    if (!kind || (had && kind !== 'wallet_secret')) return;
    const vis = visible(el);
    apply(wmSet, d.fields, [el, kind]);
    if (!vis && !had) { d.hidden[d.hidden.length] = el; if (!d.hiddenTimer) pollHidden(d); }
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
  const scan = (d, via, again) => {
    const all = apply(dqsa, document, ['input,textarea']), b = batch();
    for (let i = 0; i < all.length; i++) consider(d, all[i], via, b, again);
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

  // Wallet hook. Page code gets a proxy of each provider where it obtains one, and each recorded call on a proxy emits
  // one wallet_request before it reaches the real provider (DESIGN.md "Live monitoring").
  const rGet = R.get, rSet = R.set, rHas = R.has, rOwnKeys = R.ownKeys, rGetDesc = R.getOwnPropertyDescriptor;
  const rDefine = R.defineProperty, rDelete = R.deleteProperty, rGetProto = R.getPrototypeOf, rSetProto = R.setPrototypeOf;
  const rPreventExt = R.preventExtensions, rIsExt = R.isExtensible;
  const freeze = Object.freeze, isArray = Array.isArray, parse = JSON.parse, Big = BigInt, pThen = Promise.prototype.then;
  const eventType = getDesc(Event.prototype, 'type').get;
  const table = (o) => Object.assign(create(null), o);
  const obj = (x) => x !== null && typeof x === 'object' && !isArray(x);
  const noop = () => {};

  const probe = (surface) => {
    const d = doc;
    if (!d || d.probes[surface]) return;
    d.probes[surface] = 1;
    flushCounts(d);
    send(d, 'wallet_probe', { surface });
  };

  // EVM decoding. Connected accounts become "self" in every field, so no event holds the user's address.
  const accounts = create(null), chains = new WM();
  const TWO128 = 2n ** 128n, INTEGER = /^(?:0x[0-9a-f]+|\d+)$/i, CALLDATA = /^0x[0-9a-f]{8}/i, WORD = /^[0-9a-f]{64}$/i;
  const big = (v) => {
    if (typeof v === 'string' ? !INTEGER.test(v) : typeof v !== 'number' && typeof v !== 'bigint') return null;
    try { return Big(v); } catch (e) { return null; }
  };
  const hexChain = (v) => { const n = big(v); return n === null ? null : '0x' + n.toString(16); };
  const huge = (v) => { const n = big(v); return n === null ? null : n >= TWO128; };
  const selfOr = (address) => { const a = address.toLowerCase(); return accounts[a] ? 'self' : a; };
  const addAccounts = (v) => { if (isArray(v)) for (let i = 0; i < v.length; i++) if (typeof v[i] === 'string') accounts[v[i].toLowerCase()] = 1; };
  // selector -> [argument that is the spender, argument that is the amount, the amount is an approve-all flag]
  const APPROVALS = table({
    '0x095ea7b3': [0, 1], // approve(spender, amount)
    '0x39509351': [0, 1], // increaseAllowance(spender, amount)
    '0xa22cb465': [0, 1, true], // setApprovalForAll(operator, approved)
    '0x87517c45': [1, 2], // Permit2 approve(token, spender, amount, expiration)
  });
  const anyHuge = (list) => {
    const xs = isArray(list) ? list : [list];
    let r = null;
    for (let i = 0; i < xs.length; i++) {
      const u = obj(xs[i]) ? huge(xs[i].amount) : null;
      if (u) return true;
      if (u === false) r = false;
    }
    return r;
  };
  // Typed-data primary type -> whether its message grants an unlimited amount.
  const PERMITS = table({
    Permit: (m) => (typeof m.allowed === 'boolean' ? m.allowed : huge(m.value)),
    PermitSingle: (m) => anyHuge(m.details),
    PermitBatch: (m) => anyHuge(m.details),
    PermitTransferFrom: (m) => anyHuge(m.permitted),
    PermitBatchTransferFrom: (m) => anyHuge(m.permitted),
    PermitWitnessTransferFrom: (m) => anyHuge(m.permitted),
    PermitBatchWitnessTransferFrom: (m) => anyHuge(m.permitted),
  });
  const TX_METHODS = table({ eth_sendTransaction: 1, eth_signTransaction: 1 });
  const TYPED_METHODS = table({ eth_signTypedData: 1, eth_signTypedData_v1: 1, eth_signTypedData_v3: 1, eth_signTypedData_v4: 1 });
  const LEARN_METHODS = table({
    eth_accounts: 1, eth_requestAccounts: 1, eth_coinbase: 1, wallet_getPermissions: 1, wallet_requestPermissions: 1,
    eth_chainId: 1, wallet_switchEthereumChain: 1,
  });
  const EVM_CALLS = table({ request: 1, enable: 1, send: 1, sendAsync: 1 });
  const SOLANA_CALLS = table({
    connect: 1, disconnect: 1, signTransaction: 1, signAllTransactions: 1, signAndSendTransaction: 1, signMessage: 1, request: 1,
  });

  const walletRequest = (surface, method) => ({
    surface, method: typeof method === 'string' ? method : null, chain: null, selector: null, to: null, spender: null,
    primary_type: null, domain_name: null, unlimited: null, n_calls: null,
  });
  const decodeTx = (f, tx) => {
    if (!obj(tx)) return;
    if (typeof tx.to === 'string') f.to = selfOr(tx.to);
    const data = typeof tx.data === 'string' ? tx.data : typeof tx.input === 'string' ? tx.input : '';
    if (!CALLDATA.test(data)) return;
    f.selector = data.slice(0, 10).toLowerCase();
    const a = APPROVALS[f.selector];
    if (!a) return;
    const word = (i) => { const w = data.slice(10 + 64 * i, 74 + 64 * i); return WORD.test(w) ? w : null; };
    const spender = word(a[0]), amount = word(a[1]);
    if (spender) f.spender = selfOr('0x' + spender.slice(24));
    if (amount) f.unlimited = a[2] ? Big('0x' + amount) !== 0n : Big('0x' + amount) >= TWO128;
  };
  const typedData = (params) => {
    const ps = isArray(params) ? params : [params];
    for (let i = 0; i < ps.length && i < 2; i++) {
      let p = ps[i];
      if (typeof p === 'string') { try { p = parse(p); } catch (e) { continue; } }
      if (obj(p) && (obj(p.domain) || obj(p.message) || typeof p.primaryType === 'string')) return p;
    }
    return null;
  };
  const decodeTyped = (f, td) => {
    if (!td) return;
    if (typeof td.primaryType === 'string') f.primary_type = td.primaryType;
    const domain = td.domain, m = td.message;
    if (obj(domain)) {
      if (typeof domain.name === 'string') f.domain_name = domain.name;
      f.chain = hexChain(domain.chainId);
    }
    if (obj(m)) {
      if (typeof m.spender === 'string') f.spender = selfOr(m.spender);
      const unlimited = f.primary_type && PERMITS[f.primary_type];
      if (unlimited) f.unlimited = unlimited(m);
    }
  };
  const decodeEvm = (f, params) => {
    const m = f.method, p0 = isArray(params) ? params[0] : params;
    if (TYPED_METHODS[m]) decodeTyped(f, typedData(params));
    else if (TX_METHODS[m]) decodeTx(f, p0);
    else if (m === 'wallet_sendCalls' && obj(p0) && isArray(p0.calls)) {
      const calls = p0.calls;
      f.n_calls = calls.length;
      decodeTx(f, calls[0]);
      for (let i = 1; i < calls.length && f.unlimited !== true; i++) {
        const g = walletRequest();
        decodeTx(g, calls[i]);
        if (g.unlimited === true) f.unlimited = true;
      }
    }
    if (!f.chain && obj(p0)) f.chain = hexChain(p0.chainId);
  };
  const emit = (f) => {
    const d = doc;
    if (!d) return;
    flushCounts(d);
    send(d, 'wallet_request', f);
  };
  // Learns the accounts or the chain from the answer to request f. A JSON-RPC response carries the answer as `result`.
  const remember = (real, f, v) => {
    if (obj(v) && ('result' in v || 'error' in v)) { if (v.error) return; v = v.result; }
    const m = f.method;
    if (m === 'eth_chainId') { const c = hexChain(v); if (c) apply(wmSet, chains, [real, c]); }
    else if (m === 'wallet_switchEthereumChain') { if (f.chain) apply(wmSet, chains, [real, f.chain]); }
    else if (m === 'eth_coinbase') addAccounts([v]);
    else if (isArray(v) && (m === 'wallet_getPermissions' || m === 'wallet_requestPermissions')) {
      for (let i = 0; i < v.length; i++) {
        const cs = obj(v[i]) && isArray(v[i].caveats) ? v[i].caveats : [];
        for (let j = 0; j < cs.length; j++) if (obj(cs[j]) && cs[j].type === 'restrictReturnedAccounts') addAccounts(cs[j].value);
      }
    } else addAccounts(v);
  };
  const learn = (real, f, v) => {
    try { apply(pThen, v, [guard((x) => remember(real, f, x)), noop]); return; } catch (e) {}
    remember(real, f, v);
  };
  // The [method, params] of each EVM call. A legacy JSON-RPC batch makes one call per payload.
  const evmCalls = (key, args) => {
    const a = args[0];
    if (key === 'enable') return [['eth_requestAccounts']];
    if (key === 'send' && typeof a === 'string') return [[a, args[1]]];
    const payloads = isArray(a) ? a : [a], out = [];
    for (let i = 0; i < payloads.length; i++) out[i] = obj(payloads[i]) ? [payloads[i].method, payloads[i].params] : [];
    return out;
  };
  // The response to payload i of a batch: the one with the payload's id, because a batch may answer in any order.
  const responseTo = (payloads, responses, i) => {
    const id = obj(payloads[i]) ? payloads[i].id : undefined;
    if (id === undefined || id === null) return responses[i];
    for (let j = 0; j < responses.length; j++) if (obj(responses[j]) && responses[j].id === id) return responses[j];
    return undefined;
  };
  // Object.prototype's own functions, such as toString. Calling one on a Wallet Standard feature is no wallet call.
  const objectFns = new WM(), OP = Object.prototype, opKeys = rOwnKeys(OP);
  for (let i = 0; i < opKeys.length; i++) {
    const d = getDesc(OP, opKeys[i]);
    if (d && typeof d.value === 'function') apply(wmSet, objectFns, [d.value, 1]);
  }
  // Emits the wallet_request of each call of fn, and returns the request whose answer teaches the accounts or the chain.
  const record = (h, key, args, fn) => {
    if (h.role === 'feature') {
      if (apply(wmHas, objectFns, [fn])) return null;
      const f = walletRequest(h.surface, h.feature), input = args[0];
      if (obj(input) && typeof input.chain === 'string') f.chain = input.chain;
      emit(f);
      return null;
    }
    if (h.role === 'solana') {
      if (SOLANA_CALLS[key]) emit(walletRequest(h.surface, key === 'request' ? obj(args[0]) && args[0].method : key));
      return null;
    }
    if (h.role !== 'evm' || !EVM_CALLS[key]) return null;
    try { addAccounts([rGet(h.real, 'selectedAddress', h.real)]); } catch (e) {} // a wallet connected before the page asked
    const calls = evmCalls(key, args), fs = [];
    for (let i = 0; i < calls.length; i++) {
      const f = walletRequest(h.surface, calls[i][0]);
      try { decodeEvm(f, calls[i][1]); } catch (e) {}
      if (!f.chain) f.chain = apply(wmGet, chains, [h.real]) || null;
      emit(f);
      fs[i] = f;
    }
    const a = args[0], cb = args[1];
    if (key !== 'request' && typeof a !== 'string' && typeof cb === 'function') {
      args[1] = function (err, res) {
        try {
          const batch = isArray(a);
          for (let i = 0; !err && (!batch || isArray(res)) && i < fs.length; i++) {
            if (LEARN_METHODS[fs[i].method]) remember(h.real, fs[i], batch ? responseTo(a, res, i) : res);
          }
        } catch (e) {}
        return apply(cb, this, arguments);
      };
      return null;
    }
    return fs.length === 1 && LEARN_METHODS[fs[0].method] ? fs[0] : null;
  };

  // A wallet announces accounts and chain changes to listeners before it answers the request that caused them. The hook
  // listens on the real provider before the page can listen through a proxy, so a page listener's request sees them.
  // A page's removeAllListeners also removes the hook's listeners, so the hook listens again after it. The connect event
  // carries the chain.
  const watched = new WM();
  const watch = (real, again) => {
    if (!again && apply(wmHas, watched, [real])) return;
    apply(wmSet, watched, [real, 1]);
    try {
      const subscribe = rGet(real, 'on', real);
      if (typeof subscribe !== 'function') return;
      const setChain = (c) => { const id = hexChain(c); if (id) apply(wmSet, chains, [real, id]); };
      apply(subscribe, real, ['accountsChanged', guard(addAccounts)]);
      apply(subscribe, real, ['chainChanged', guard(setChain)]);
      apply(subscribe, real, ['connect', guard((info) => { if (obj(info)) setChain(info.chainId); })]);
    } catch (e) {}
  };

  // Proxies. A provider may be frozen, so each proxy has a fresh shadow target and reads the real object with the real
  // object as receiver, which class getters and private fields need. One proxy per real object and role and surface.
  const proxies = new WM(), reals = new WM();
  // Functions the page sets on a proxy are page code. The proxy hands them back unwrapped, so a page wrapper around a
  // provider method records the call once, through the original method it wraps.
  const pageFns = new WM();
  // Request objects whose hooked call is running. A page facade that passes the same object on to another hooked method
  // makes one call, so only the outer method records it. A listener that the call runs makes its own request object.
  const inFlight = new WM();
  const pageSets = (v) => { if (typeof v === 'function') apply(wmSet, pageFns, [v, 1]); };
  const childRole = (role, key) => {
    if (role === 'phantom') return key === 'solana' ? 'solana' : null;
    if (role === 'wallet') return key === 'features' ? 'features' : null;
    if (role === 'features') return typeof key === 'string' && key !== 'standard:events' ? 'feature' : null;
    return null;
  };
  // Roles: evm (EIP-1193), solana (legacy), phantom (window.phantom), wallet (Wallet Standard), features, feature.
  const hookOf = (value, role, surface, feature) => {
    if (value === null || typeof value !== 'object') return value;
    const known = apply(wmGet, reals, [value]);
    const real = known === undefined ? value : known;
    let mine = apply(wmGet, proxies, [real]);
    if (!mine) { mine = create(null); apply(wmSet, proxies, [real, mine]); }
    const id = role + ' ' + surface + ' ' + (feature || '');
    if (mine[id]) return mine[id];
    const h = { real, role, surface, feature }, methods = create(null);
    const method = (key, fn) => {
      const cached = methods[key];
      if (cached && cached[0] === fn) return cached[1];
      const w = new ProxyC(fn, {
        apply(t, self, args) {
          const a0 = args[0], outer = obj(a0) && !apply(wmHas, inFlight, [a0]);
          let learnAs = null, r;
          if (outer || !obj(a0)) try { learnAs = record(h, key, args, t); } catch (e) {}
          if (outer) apply(wmSet, inFlight, [a0, 1]);
          try { r = apply(t, real, args); } finally { if (outer) apply(wmDelete, inFlight, [a0]); }
          if (learnAs) learn(real, learnAs, r);
          if (role === 'evm' && key === 'removeAllListeners') watch(real, true);
          return r === real ? p : r;
        },
      });
      apply(wmSet, natives, [w, fn]);
      methods[key] = [fn, w];
      return w;
    };
    const read = (key) => {
      const v = rGet(real, key, real);
      if (v === real) return p;
      if (typeof v === 'function') return key === 'constructor' || apply(wmHas, pageFns, [v]) ? v : method(key, v);
      if (role === 'evm' && key === 'selectedAddress') addAccounts([v]);
      const child = childRole(role, key);
      return child ? hookOf(v, child, surface, role === 'features' ? key : undefined) : v;
    };
    // The proxy invariants require the shadow target to hold each property that is non-configurable, and every
    // property once the object is not extensible, so those are copied to it. A read of a property that is neither
    // configurable nor writable must then return the copied value, and a value the page defines is copied as it is.
    const pin = (t, key, asIs) => {
      const desc = rGetDesc(real, key);
      if (desc && 'value' in desc && !asIs) desc.value = read(key);
      return !desc || rDefine(t, key, desc);
    };
    const fixed = (pinned) => pinned && 'value' in pinned && !pinned.configurable && !pinned.writable;
    const p = new ProxyC({}, {
      get: (t, key) => { const pinned = rGetDesc(t, key); return fixed(pinned) ? pinned.value : read(key); },
      set: (t, key, v) => { pageSets(v); return rSet(real, key, v, real); },
      has: (t, key) => rHas(real, key),
      deleteProperty: (t, key) => rDelete(real, key) && rDelete(t, key),
      defineProperty: (t, key, desc) => {
        pageSets(desc.value);
        if (!rDefine(real, key, desc)) return false;
        const now = rGetDesc(real, key);
        return (now && !now.configurable) || rGetDesc(t, key) ? pin(t, key, 'value' in desc) : true;
      },
      ownKeys: () => rOwnKeys(real),
      getOwnPropertyDescriptor: (t, key) => {
        const pinned = rGetDesc(t, key);
        if (fixed(pinned)) return pinned;
        const desc = rGetDesc(real, key);
        if (desc) { desc.configurable = pinned ? pinned.configurable : true; if ('value' in desc) desc.value = read(key); }
        return desc;
      },
      getPrototypeOf: () => rGetProto(real),
      setPrototypeOf: (t, proto) => rSetProto(real, proto),
      preventExtensions: (t) => {
        if (!rPreventExt(real)) return false;
        const ks = rOwnKeys(real);
        for (let i = 0; i < ks.length; i++) pin(t, ks[i]);
        rSetProto(t, rGetProto(real));
        return rPreventExt(t);
      },
    });
    mine[id] = p;
    apply(wmSet, reals, [p, real]);
    if (!rIsExt(real)) rPreventExt(p); // a frozen provider looks frozen through its proxy
    if (role === 'evm') watch(real);
    return p;
  };

  // window.ethereum, window.solana, window.phantom: an accessor whose getter probes and returns the proxy. The stub, a
  // wallet, or the page may define the global before or after this runs.
  const hookGlobal = (prop, role, surface) => {
    const d = getDesc(W, prop);
    if (d && !d.configurable) return;
    let value = d && d.value;
    const get = function () {
      probe(surface);
      return hookOf(d && d.get ? apply(d.get, W, []) : value, role, surface);
    };
    const set = d && d.get && !d.set ? undefined : function (v) {
      const real = apply(wmGet, reals, [v]);
      if (real !== undefined) v = real;
      if (d && d.set) apply(d.set, W, [v]); else value = v;
    };
    if (d && d.get) apply(wmSet, natives, [get, d.get]);
    if (d && d.set) apply(wmSet, natives, [set, d.set]);
    defProp(W, prop, { configurable: true, enumerable: d ? d.enumerable : true, get, set });
  };

  // EIP-6963 and Wallet Standard. A page listener gets an event whose detail hands out proxies, and a page's app-ready
  // dispatch is replaced by one whose api registers proxies, which also reaches wallets that listened before this ran.
  const HOOKED_EVENTS = table({ 'eip6963:announceProvider': 1, 'wallet-standard:register-wallet': 1 });
  const listeners = new WM();
  const onWindow = (self) => self === W || self === undefined || self === null;
  const wrapApi = (api) => {
    if (!obj(api)) return api;
    const register = function () {
      const wallets = [];
      for (let i = 0; i < arguments.length; i++) wallets[i] = hookOf(arguments[i], 'wallet', 'wallet_standard');
      return apply(api.register, api, wallets);
    };
    return freeze({ register });
  };
  // The page's listener gets the real event with another detail. Its methods run on the real event, so currentTarget,
  // composedPath, and stopImmediatePropagation behave as they would without the hook.
  const withDetail = (e, detail) => {
    const bound = create(null);
    return new ProxyC(e, {
      get(t, key) {
        if (key === 'detail') return detail;
        const v = rGet(t, key, t);
        if (typeof v !== 'function' || key === 'constructor') return v;
        if (!bound[key]) {
          bound[key] = function () { return apply(v, t, arguments); };
          apply(wmSet, natives, [bound[key], v]);
        }
        return bound[key];
      },
    });
  };
  const hookedEvent = (e) => {
    const type = apply(eventType, e, []);
    if (type === 'eip6963:announceProvider') {
      probe('eip6963');
      const detail = e.detail;
      if (obj(detail)) return withDetail(e, freeze({ info: detail.info, provider: hookOf(detail.provider, 'evm', 'eip6963') }));
    } else if (type === 'wallet-standard:register-wallet') {
      probe('wallet_standard');
      const callback = e.detail;
      if (typeof callback === 'function') {
        const detail = function (api) { return apply(callback, this, [wrapApi(api)]); };
        apply(wmSet, natives, [detail, callback]);
        return withDetail(e, detail);
      }
    }
    return e;
  };
  const listenerFor = (listener) => {
    let w = apply(wmGet, listeners, [listener]);
    if (w) return w;
    w = function (e) {
      let hooked = e;
      try { hooked = hookedEvent(e); } catch (err) {}
      return typeof listener === 'function' ? apply(listener, this, [hooked]) : apply(listener.handleEvent, listener, [hooked]);
    };
    apply(wmSet, listeners, [listener, w]);
    return w;
  };
  // Rewrites a method's arguments before the method runs, outside the counted APIS.
  const rewriteArgs = (proto, prop, rewrite) => {
    const d = getDesc(proto, prop), inner = d.value, native = apply(wmGet, natives, [inner]);
    const p = new ProxyC(inner, { apply(t, self, args) { try { rewrite(self, args); } catch (e) {} return apply(t, self, args); } });
    apply(wmSet, natives, [p, native === undefined ? inner : native]);
    d.value = p;
    defProp(proto, prop, d);
  };
  const hookedListener = (self, a) => onWindow(self) && typeof a[0] === 'string' && HOOKED_EVENTS[a[0]] &&
    a[1] !== null && (typeof a[1] === 'function' || typeof a[1] === 'object');
  try {
    hookGlobal('ethereum', 'evm', 'ethereum');
    hookGlobal('solana', 'solana', 'solana');
    hookGlobal('phantom', 'phantom', 'solana');
    const ET = EventTarget.prototype;
    rewriteArgs(ET, 'addEventListener', (self, a) => { if (hookedListener(self, a)) a[1] = listenerFor(a[1]); });
    rewriteArgs(ET, 'removeEventListener', (self, a) => {
      const w = hookedListener(self, a) && apply(wmGet, listeners, [a[1]]);
      if (w) a[1] = w;
    });
    rewriteArgs(ET, 'dispatchEvent', (self, a) => {
      if (!onWindow(self)) return;
      const e = a[0], type = apply(eventType, e, []);
      if (type === 'eip6963:requestProvider') probe('eip6963');
      else if (type === 'wallet-standard:app-ready') { probe('wallet_standard'); a[0] = new CE(type, { detail: wrapApi(e.detail) }); }
    });
  } catch (e) {}

  const start = () => {
    if (doc && doc.document === document) return;
    const d = {
      document, id: rid(), busy: false, counts: create(null), dirty: false, lastCounts: 0, countsTimer: 0,
      fields: new WM(), counted: new WM(), hidden: [], hiddenTimer: 0, mutations: zeroMutations(), mutationsTimer: 0,
      probes: create(null),
    };
    doc = d;
    const mine = (fn) => (e) => { if (d === doc) fn(e); };
    send(d, 'doc_start', { url: location.href, top: W === W.top, referrer: document.referrer });
    apply(observe, new MO(onMutations(d)), [document, { childList: true, subtree: true, attributes: true }]);
    on(document, 'DOMContentLoaded', mine(() => { send(d, 'dom_ready'); scan(d, 'parse', true); }));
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
