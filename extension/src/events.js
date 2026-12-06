// U5's event features (antiphish/timeline.py FEATURES) over a prefix of a capture-shaped record. The crawler's
// records and the extension's live state share the shape: `task.url`, `events` in arrival order (page events from
// instrument.js, crawler `nav` events), and `requests` ({t, url, method, type}).
//
// Each value is rounded to float32, as the timeline parquet stores it and the Python models read it.

import { regDomain, urlHost } from './domains.js';

export const API_CATEGORIES = {
  code: ['eval', 'Function', 'setTimeout', 'setInterval', 'document.write', 'document.writeln', 'atob'],
  storage: ['document.cookie.get', 'document.cookie.set', 'Storage.getItem', 'Storage.setItem', 'indexedDB.open'],
  device: ['geolocation.getCurrentPosition', 'geolocation.watchPosition', 'getUserMedia',
    'Notification.requestPermission', 'permissions.query'],
  fingerprint: ['canvas.toDataURL', 'canvas.toBlob', 'canvas.getImageData', 'webgl.getParameter',
    'webgl2.getParameter', 'navigator.userAgent', 'navigator.plugins', 'navigator.webdriver'],
  network: ['fetch', 'XMLHttpRequest.open', 'XMLHttpRequest.send', 'sendBeacon', 'WebSocket',
    'serviceWorker.register', 'form.submit', 'window.open'],
  clipboard: ['clipboard.writeText', 'clipboard.readText', 'execCommand'],
  history: ['history.pushState', 'history.replaceState'],
  worker: ['Worker', 'SharedWorker', 'WebAssembly.instantiate', 'WebAssembly.instantiateStreaming',
    'WebAssembly.compile'],
  listener: ['addEventListener'],
};
const CATEGORY = new Map(Object.entries(API_CATEGORIES).flatMap(([c, apis]) => apis.map((a) => [a, c])));
export const REQUEST_TYPES = ['document', 'script', 'stylesheet', 'image', 'font', 'media', 'xhr', 'fetch', 'ping',
  'websocket', 'other'];
const MUTATION_FIELDS = ['added', 'removed', 'attributes', 'forms', 'inputs', 'iframes', 'scripts'];
const FIELD_KINDS = ['password', 'identifier', 'otp', 'card'];
const CRAWLER_CAUSED = new Set(['focus', 'input']);

// Python's isinstance(x, int | float): a JSON boolean is an int there.
const isNumberish = (x) => typeof x === 'number' || typeof x === 'boolean';
const number = (x) => (typeof x === 'number' ? x : 0);
const isPage = (e) => e && e.src === 'page' && isNumberish(e.t) && typeof e.type === 'string' && typeof e.doc === 'string';
const web = (url) => url.startsWith('http://') || url.startsWith('https://');
const domain = (url) => { const h = urlHost(url); return h ? regDomain(h) : ''; };
const isObject = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);

/** str(x) for the values a page event can carry, enough to key paths and API names as Python does. */
function pyStr(x) {
  if (x === null || x === undefined) return 'None';
  if (x === true) return 'True';
  if (x === false) return 'False';
  if (typeof x === 'string') return x;
  if (typeof x === 'number') return Number.isInteger(x) ? `${x}` : String(x);
  return JSON.stringify(x);
}

function bisectRight(a, x) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (x < a[mid]) hi = mid; else lo = mid + 1; }
  return lo;
}

/** timeline.Seen: what has been seen of a record by events[:stop]. */
export class Seen {
  constructor(record, stop) {
    const events = record.events.slice(0, stop);
    const horizon = stop < record.events.length ? record.events[stop].t : Infinity;
    this.taskUrl = record.task.url;
    this.page = new Map();
    for (const e of events) {
      if (isPage(e) && !CRAWLER_CAUSED.has(e.type)) {
        if (!this.page.has(e.type)) this.page.set(e.type, []);
        this.page.get(e.type).push(e);
      }
    }
    this.navigations = events.filter((e) => e && e.src === 'crawler' && e.type === 'nav');
    this.navTimes = this.navigations.map((n) => n.t);
    this.requests = record.requests.filter((q) => q.t < horizon);
  }

  of(type) { return this.page.get(type) || []; }

  urlAt(t = Infinity) {
    const navs = this.navigations.slice(0, bisectRight(this.navTimes, t));
    for (let i = navs.length - 1; i >= 0; i--) if (web(navs[i].url)) return navs[i].url;
    return this.taskUrl;
  }

  requestTypes() {
    const out = Object.fromEntries(REQUEST_TYPES.map((k) => [k, 0]));
    for (const q of this.requests) out[REQUEST_TYPES.includes(q.type) ? q.type : 'other']++;
    return out;
  }

  parties() {
    const out = { first: 0, third: 0 };
    for (const q of this.requests) {
      const d = domain(q.url);
      if (d) out[d === domain(this.urlAt(q.t)) ? 'first' : 'third']++;
    }
    return out;
  }

  calls() {
    const latest = new Map();
    for (const e of this.of('counts')) if (isObject(e.counts)) latest.set(e.doc, e.counts);
    const out = Object.fromEntries(Object.keys(API_CATEGORIES).map((c) => [c, 0]));
    for (const counts of latest.values()) {
      for (const [api, n] of Object.entries(counts)) if (CATEGORY.has(api)) out[CATEGORY.get(api)] += number(n);
    }
    return out;
  }

  firstCategories() {
    return new Set(this.of('api_first').map((e) => CATEGORY.get(pyStr(e.api).split(':')[0])));
  }

  sinceFirstDoc(type) {
    const starts = this.of('doc_start');
    let top = null;
    for (let i = starts.length - 1; i >= 0; i--) if (starts[i].top === true) { top = starts[i]; break; }
    const hit = top && this.of(type).find((e) => e.doc === top.doc);
    return hit ? hit.t - starts[0].t : NaN;
  }
}

const count = (type, keep = () => true) => (s) => s.of(type).filter(keep).length;

export const FEATURES = {
  docs: count('doc_start'),
  docs_top: count('doc_start', (e) => e.top === true),
  nav_domains: (s) => new Set(s.navigations.filter((n) => web(n.url)).map((n) => domain(n.url))).size,
  offsite: (s) => domain(s.urlAt()) !== domain(s.taskUrl),
  requests: (s) => s.requests.length,
  ...Object.fromEntries(REQUEST_TYPES.map((k) => [`req_${k}`, (s) => s.requestTypes()[k]])),
  req_post: (s) => s.requests.filter((q) => q.method === 'POST').length,
  req_first_party: (s) => s.parties().first,
  req_third_party: (s) => s.parties().third,
  ...Object.fromEntries(Object.keys(API_CATEGORIES).map((c) => [`api_${c}`, (s) => s.firstCategories().has(c)])),
  ...Object.fromEntries(Object.keys(API_CATEGORIES).map((c) => [`calls_${c}`, (s) => Math.log1p(s.calls()[c])])),
  ...Object.fromEntries(MUTATION_FIELDS.map((f) => [`mut_${f}`,
    (s) => s.of('mutations').reduce((a, e) => a + number(e[f]), 0)])),
  ...Object.fromEntries(FIELD_KINDS.map((k) => [`cred_${k}`, count('credential_field', (e) => e.kind === k)])),
  ...Object.fromEntries(['parse', 'mutation'].map((v) => [`cred_${v}`, count('credential_field', (e) => e.via === v)])),
  cred_visible: (s) => new Set(s.of('credential_field').filter((e) => e.visible === true)
    .map((e) => `${e.doc}\x00${pyStr(e.path)}`)).size,
  submit: count('submit'),
  ms_dom_ready: (s) => s.sinceFirstDoc('dom_ready'),
  ms_load: (s) => s.sinceFirstDoc('load'),
};

/** FEATURES over events[:stop], keyed `ev_<name>`, each rounded to float32. */
export function eventFeatures(record, stop) {
  const s = new Seen(record, stop);
  const out = {};
  for (const [name, f] of Object.entries(FEATURES)) out[`ev_${name}`] = Math.fround(Number(f(s)));
  return out;
}
