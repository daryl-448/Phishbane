// Host and registered-domain parsing that matches antiphish/views.py and tldextract 5.4 (include_psl_private_domains
// set per call). The suffix list is tldextract's bundled snapshot, exported by scripts/export_extension.py.
//
// Python reads a URL's host with urllib.parse.urlsplit, not the WHATWG URL parser, so `new URL` is not used: it
// punycodes, percent-decodes, and rejects hosts that Python keeps (a space, `%41`). This file copies urlsplit.

const C0_OR_SPACE = /^[\x00-\x20]+/;
const SCHEME_CHARS = /^[A-Za-z0-9+\-.]+$/;
const DOTS = /[.\u3002\uff0e\uff61]/;

// Python's str.strip(): the characters str.isspace() accepts.
const PY_SPACE = '\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008' +
  '\u2009\u200a\u2028\u2029\u202f\u205f\u3000';
export function pyStrip(s, chars = PY_SPACE) {
  let a = 0, b = s.length;
  while (a < b && chars.includes(s[a])) a++;
  while (b > a && chars.includes(s[b - 1])) b--;
  return s.slice(a, b);
}

function validIpv6(s) {
  // ipaddress.IPv6Address, enough for urlsplit's bracket check: hex groups, one ::, an optional IPv4 tail, a zone.
  const addr = s.split('%')[0];
  if (s.includes('%') && !s.split('%')[1]) return false;
  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/;
  let parts = addr.split(':');
  let groups = 8;
  const tail = parts[parts.length - 1];
  if (tail.includes('.')) {
    const m = ipv4.exec(tail);
    if (!m || m.slice(1).some((x) => Number(x) > 255 || (x.length > 1 && x[0] === '0'))) return false;
    parts = parts.slice(0, -1).concat(['0', '0']);
  }
  if (parts.length < 3) return false;
  const empty = parts.reduce((n, p, i) => n + (p === '' && i > 0 && i < parts.length - 1 ? 1 : 0), 0);
  if (empty > 1) return false;
  if (parts[0] === '' && parts[1] !== '') return false;
  if (parts[parts.length - 1] === '' && parts[parts.length - 2] !== '') return false;
  const filled = parts.filter((p) => p !== '');
  if (!filled.every((p) => /^[0-9A-Fa-f]{1,4}$/.test(p))) return false;
  return empty === 1 || parts.includes('') ? filled.length < groups : filled.length === groups;
}

/** urlsplit(url.strip()).hostname or '', and '' where urlsplit raises. */
export function urlHost(url) {
  let u = pyStrip(url).replace(C0_OR_SPACE, '').replace(/[\t\r\n]/g, '');
  const i = u.indexOf(':');
  if (i > 0 && /^[A-Za-z]/.test(u) && SCHEME_CHARS.test(u.slice(0, i))) u = u.slice(i + 1);
  if (u.slice(0, 2) !== '//') return '';
  let end = u.length;
  for (const c of '/?#') { const j = u.indexOf(c, 2); if (j >= 0 && j < end) end = j; }
  const netloc = u.slice(2, end);
  const open = netloc.includes('['), close = netloc.includes(']');
  if (open !== close) return '';
  if (open) {
    const after = netloc.slice(netloc.indexOf('[') + 1);
    const inside = after.slice(0, after.indexOf(']'));
    const rest = after.slice(after.indexOf(']') + 1);
    // _check_bracketed_netloc: the part after ']' may only be a port, and the inside must be an IPv6 or IPvFuture.
    if (rest && !rest.startsWith(':')) return '';
    if (!(inside.startsWith('v') ? /^v[0-9A-Fa-f]+\./.test(inside) : validIpv6(inside))) return '';
  }
  if (!/^[\x00-\x7f]*$/.test(netloc)) {
    const n = netloc.replace(/[@:#?]/g, '').normalize('NFKC');
    const plain = netloc.replace(/[@:#?]/g, '');
    for (const c of '/?#@:') if (n.includes(c) && !plain.includes(c)) return '';
  }
  const hostinfo = netloc.slice(netloc.lastIndexOf('@') + 1);
  let hostname;
  const br = hostinfo.indexOf('[');
  if (br >= 0) {
    const bracketed = hostinfo.slice(br + 1);
    const j = bracketed.indexOf(']');
    hostname = j >= 0 ? bracketed.slice(0, j) : bracketed;
  } else {
    const j = hostinfo.indexOf(':');
    hostname = j >= 0 ? hostinfo.slice(0, j) : hostinfo;
  }
  if (!hostname) return '';
  const pct = hostname.indexOf('%');
  return pct >= 0 ? hostname.slice(0, pct).toLowerCase() + hostname.slice(pct) : hostname.toLowerCase();
}

// RFC 3492 Punycode.
const BASE = 36, TMIN = 1, TMAX = 26, SKEW = 38, DAMP = 700, INITIAL_BIAS = 72, INITIAL_N = 128;
function adapt(delta, numPoints, first) {
  delta = first ? Math.floor(delta / DAMP) : delta >> 1;
  delta += Math.floor(delta / numPoints);
  let k = 0;
  while (delta > ((BASE - TMIN) * TMAX) >> 1) { delta = Math.floor(delta / (BASE - TMIN)); k += BASE; }
  return k + Math.floor(((BASE - TMIN + 1) * delta) / (delta + SKEW));
}
const digit = (d) => String.fromCharCode(d + 22 + 75 * (d < 26));

export function punycodeEncode(input) {
  const cps = Array.from(input, (c) => c.codePointAt(0));
  let out = cps.filter((c) => c < 0x80).map((c) => String.fromCharCode(c)).join('');
  const b = out.length;
  let h = b;
  if (b) out += '-';
  let n = INITIAL_N, delta = 0, bias = INITIAL_BIAS;
  while (h < cps.length) {
    const m = Math.min(...cps.filter((c) => c >= n));
    delta += (m - n) * (h + 1);
    n = m;
    for (const c of cps) {
      if (c < n) delta++;
      if (c === n) {
        let q = delta;
        for (let k = BASE; ; k += BASE) {
          const t = k <= bias ? TMIN : k >= bias + TMAX ? TMAX : k - bias;
          if (q < t) break;
          out += digit(t + ((q - t) % (BASE - t)));
          q = Math.floor((q - t) / (BASE - t));
        }
        out += digit(q);
        bias = adapt(delta, h + 1, h === b);
        delta = 0;
        h++;
      }
    }
    delta++; n++;
  }
  return out;
}

export function punycodeDecode(input) {
  const out = [];
  const last = input.lastIndexOf('-');
  const basic = last < 0 ? 0 : last;
  for (let j = 0; j < basic; j++) {
    if (input.charCodeAt(j) >= 0x80) throw new Error('not basic');
    out.push(input.charCodeAt(j));
  }
  let n = INITIAL_N, bias = INITIAL_BIAS, i = 0;
  for (let idx = basic > 0 ? basic + 1 : 0; idx < input.length;) {
    const oldi = i;
    for (let w = 1, k = BASE; ; k += BASE) {
      if (idx >= input.length) throw new Error('bad input');
      const c = input.charCodeAt(idx++);
      const d = c - 48 < 10 ? c - 22 : c - 65 < 26 ? c - 65 : c - 97 < 26 ? c - 97 : BASE;
      if (d >= BASE) throw new Error('bad digit');
      i += d * w;
      const t = k <= bias ? TMIN : k >= bias + TMAX ? TMAX : k - bias;
      if (d < t) break;
      w *= BASE - t;
    }
    bias = adapt(i - oldi, out.length + 1, oldi === 0);
    n += Math.floor(i / (out.length + 1));
    i %= out.length + 1;
    if (n > 0x10ffff) throw new Error('overflow');
    out.splice(i++, 0, n);
  }
  return String.fromCodePoint(...out);
}

// Python's "idna" codec (IDNA 2003). nameprep is approximated by its mapping table B.1 and B.2 plus NFKC, which
// covers the hosts seen in captures; a host Python fails to encode stays as it is.
const B1 = /[\u00ad\u034f\u1806\u180b-\u180d\u200b-\u200d\u2060\ufe00-\ufe0f\ufeff]/g;
function nameprep(label) {
  return label.replace(B1, '').normalize('NFKC').toLowerCase().replace(/\u00df/g, 'ss').replace(/\u03c2/g, '\u03c3').normalize('NFKC');
}
function toAscii(label) {
  if (/^[\x00-\x7f]*$/.test(label)) {
    if (label.length > 0 && label.length < 64) return label;
    throw new Error('label empty or too long');
  }
  label = nameprep(label);
  if (/^[\x00-\x7f]*$/.test(label)) {
    if (label.length > 0 && label.length < 64) return label;
    throw new Error('label empty or too long');
  }
  if (label.toLowerCase().startsWith('xn--')) throw new Error('ACE prefix');
  const out = 'xn--' + punycodeEncode(label);
  if (out.length > 63) throw new Error('label too long');
  return out;
}
export function idnaEncode(host) {
  if (/^[\x00-\x7f]*$/.test(host)) {
    const labels = host.split('.');
    for (const l of labels.slice(0, -1)) if (!(l.length > 0 && l.length < 64)) throw new Error('label empty or too long');
    if (labels[labels.length - 1].length >= 64) throw new Error('label too long');
    return host;
  }
  const labels = host.split(DOTS);
  let trailing = false;
  if (labels.length && labels[labels.length - 1] === '') { trailing = true; labels.pop(); }
  return labels.map(toAscii).join('.') + (trailing ? '.' : '');
}

// tldextract's trie, keyed by lowercased labels with punycode labels decoded, as _decode_punycode does.
let tries = null;
export function loadSuffixes({ public: pub, private: priv }) {
  const node = () => ({ m: new Map(), end: false, priv: false });
  const add = (root, suffix, isPrivate) => {
    let n = root;
    for (const label of suffix.split('.').reverse()) {
      if (!n.m.has(label)) n.m.set(label, node());
      n = n.m.get(label);
    }
    n.end = true; n.priv = isPrivate;
  };
  const withPriv = node(), withoutPriv = node();
  for (const s of pub) { add(withPriv, s, false); add(withoutPriv, s, false); }
  for (const s of priv) add(withPriv, s, true);
  tries = { true: withPriv, false: withoutPriv };
}

function decodeLabel(label) {
  const lowered = label.toLowerCase();
  if (lowered.startsWith('xn--')) {
    try { return punycodeDecode(lowered.slice(4)); } catch (e) { /* tldextract keeps the lowered label */ }
  }
  return lowered;
}

function lenientNetloc(url) {
  let s = url;
  const ds = s.indexOf('//');
  if (ds === 0) s = s.slice(2);
  else if (ds >= 2 && s[ds - 1] === ':' && SCHEME_CHARS.test(s.slice(0, ds - 1))) s = s.slice(ds + 2);
  let authority = s.split('/')[0].split('?')[0].split('#')[0];
  const after = authority.slice(authority.lastIndexOf('@') + 1);
  if (after && after[0] === '[') {
    const j = after.indexOf(']');
    if (j >= 0) return after.slice(0, j + 1);
  }
  return pyStrip(after.split(':')[0]).replace(/[.\u3002\uff0e\uff61]+$/, '');
}

const IPV4 = /^(?:(?:[0-9]|[1-9][0-9]|1[0-9]{2}|2[0-4][0-9]|25[0-5])\.){3}(?:[0-9]|[1-9][0-9]|1[0-9]{2}|2[0-4][0-9]|25[0-5])$/;

/** tldextract's ExtractResult fields subdomain, domain, suffix for a URL-like string. */
export function extract(url, includePrivate) {
  if (!tries) throw new Error('loadSuffixes first');
  const netloc = lenientNetloc(url).replace(/[\u3002\uff0e\uff61]/g, '.');
  if (netloc.length >= 4 && netloc[0] === '[' && netloc[netloc.length - 1] === ']' && validIpv6(netloc.slice(1, -1))) {
    return { subdomain: '', domain: netloc, suffix: '' };
  }
  const labels = netloc.split('.');
  let node = tries[includePrivate];
  let suffixIdx = labels.length, labelIdx = labels.length;
  let found = null;
  for (let k = labels.length - 1; k >= 0; k--) {
    const decoded = decodeLabel(labels[k]);
    if (node.m.has(decoded)) {
      labelIdx--;
      node = node.m.get(decoded);
      if (node.end) suffixIdx = labelIdx;
      continue;
    }
    if (node.m.has('*')) found = node.m.has('!' + decoded) ? labelIdx : labelIdx - 1;
    break;
  }
  if (found === null) found = suffixIdx === labels.length ? null : suffixIdx;
  if (found === null) {
    if (labels.length === 4 && /^[0-9]/.test(netloc) && IPV4.test(netloc)) return { subdomain: '', domain: netloc, suffix: '' };
    return { subdomain: labels.slice(0, -1).join('.'), domain: labels[labels.length - 1], suffix: '' };
  }
  return {
    subdomain: found >= 2 ? labels.slice(0, found - 1).join('.') : '',
    domain: found > 0 ? labels[found - 1] : '',
    suffix: labels.slice(found).join('.'),
  };
}

const regCache = new Map();
/** views.reg_domain: the registered domain of a host in punycode, private suffixes counted; else the host. */
export function regDomain(host) {
  let r = regCache.get(host);
  if (r !== undefined) return r;
  let h = host;
  try { h = idnaEncode(host); } catch (e) { /* views.reg_domain keeps the host */ }
  const e = extract(h, true);
  r = (e.domain && e.suffix ? `${e.domain}.${e.suffix}` : '').toLowerCase() || h;
  if (regCache.size > 65536) regCache.clear();
  regCache.set(host, r);
  return r;
}

const SCHEME = /^[a-zA-Z][a-zA-Z0-9+.\-]*:/;
/** views.link_domain: the registered domain an href points to, baseDomain for a relative one, null for other schemes. */
export function linkDomain(href, baseDomain) {
  href = pyStrip(href).replace(/\\/g, '/');
  if (href.startsWith('//')) href = 'http:' + href;
  else if (!SCHEME.test(href)) return baseDomain;
  if (!/^https?:\/\//i.test(href.slice(0, 8))) return null;
  const host = urlHost(href);
  return host ? regDomain(host) : null;
}

const URL_SCHEME = /^[a-zA-Z][a-zA-Z0-9+.\-]*:\/\//;
/** views.page_url */
export function pageUrl(url) {
  url = pyStrip(url);
  if (url.startsWith('//')) return 'https:' + url;
  return URL_SCHEME.test(url) ? url : 'https://' + url;
}
