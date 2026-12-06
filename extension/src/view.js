// A page's StaticView fields, as antiphish/views.py static_view computes them, from a parsed Document.
//
// views.py parses HTML with Lexbor, which follows the HTML standard's parser with scripting off. DOMParser parses
// with scripting off too, so a snapshot's HTML gives the same tree in both. The extension serializes the live page as
// Playwright's page.content() does and parses that string, so live pages and saved snapshots take the same path.

import { linkDomain, pageUrl, pyStrip, regDomain, urlHost } from './domains.js';

export const TEXT_CHARS = 2000;
export const TITLE_CHARS = 500;
export const MAX_DOMAINS = 100;
export const NUMERIC = ['n_forms', 'n_password_inputs', 'n_inputs', 'n_external_form_actions', 'n_links',
  'external_link_fraction', 'n_scripts', 'n_iframes', 'html_length', 'n_meta_refresh'];

const PY_SPACE_RUN = /[\t\n\v\f\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/;

/** Python's " ".join(s.split())[:limit], where limit counts code points. */
export function squash(s, limit) {
  const joined = s.split(PY_SPACE_RUN).filter(Boolean).join(' ');
  return codePointSlice(joined, limit);
}

function codePointSlice(s, limit) {
  if (s.length <= limit) return s;
  let n = 0, i = 0;
  while (i < s.length && n < limit) { i += s.codePointAt(i) > 0xffff ? 2 : 1; n++; }
  return s.slice(0, i);
}

/** len() of a Python str: code points, not UTF-16 units. */
export function pyLen(s) {
  let n = s.length;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
      const d = s.charCodeAt(i + 1);
      if (d >= 0xdc00 && d <= 0xdfff) { n--; i++; }
    }
  }
  return n;
}

const attr = (el, name) => el.getAttribute(name);
const href = (el) => attr(el, 'href') || attr(el, 'xlink:href') || '';

function joinDomains(domains) {
  const seen = new Set();
  for (const d of domains) {
    if (d && !seen.has(d)) { seen.add(d); if (seen.size === MAX_DOMAINS) break; }
  }
  return [...seen].join(' ');
}

/** Each text node's data under root, in document order, skipping template contents, as Lexbor's walk does. */
function textNodes(root, skip) {
  const out = [];
  const walk = (node) => {
    for (let c = node.firstChild; c; c = c.nextSibling) {
      if (c.nodeType === 3) out.push(c.data);
      else if (c.nodeType === 1 && !skip.has(c.localName)) walk(c);
    }
  };
  walk(root);
  return out;
}

const STRIPPED = new Set(['script', 'style', 'noscript', 'template']);

/**
 * The StaticView fields of a page: url, host, reg_domain, title, text, the three domain lists, and NUMERIC.
 * `html` is the string the document was parsed from; its length is html_length.
 */
export function staticView(url, html, doc) {
  url = pageUrl(url);
  const host = urlHost(url);
  const domain = host ? regDomain(host) : '';
  const all = (sel) => Array.from(doc.querySelectorAll(sel));

  const base = doc.querySelector('base[href]');
  let baseDomain = base ? linkDomain(href(base), domain) : domain;
  baseDomain = baseDomain || domain;

  const forms = all('form');
  const formDomains = forms.map((f) => {
    const action = pyStrip(attr(f, 'action') || '');
    return action ? linkDomain(action, baseDomain) : domain;
  });
  const inputs = all('input');
  const linkDomains = all('a[href]').map((a) => linkDomain(href(a), baseDomain));
  const webLinks = linkDomains.filter((d) => d !== null);
  const scripts = all('script');
  const scriptDomains = scripts.filter((s) => attr(s, 'src')).map((s) => linkDomain(attr(s, 'src'), baseDomain));
  const title = doc.querySelector('title');
  const metas = all('meta[http-equiv]');
  // Lexbor's node.text() joins the text nodes of the subtree with nothing between them.
  const titleText = title ? textNodes(title, new Set(['template'])).join('') : '';
  // Lexbor's tree.body is a <body> element only; the browser's document.body can be a <frameset>. Without a <body>,
  // views.py reads the root.
  const body = doc.body && doc.body.localName === 'body' ? doc.body : doc.documentElement;
  // body.text(separator=" ", strip=True) strips each text node and joins them with spaces; _squash then collapses
  // whitespace, so joining the raw nodes with spaces and squashing gives the same string.
  const text = body ? squash(textNodes(body, STRIPPED).join(' '), TEXT_CHARS) : '';

  const nExternal = formDomains.filter((d) => d !== null && d !== domain).length;
  return {
    url,
    host,
    reg_domain: domain,
    title: squash(titleText, TITLE_CHARS),
    text,
    form_actions: joinDomains(formDomains),
    link_domains: joinDomains(linkDomains),
    script_domains: joinDomains(scriptDomains),
    n_forms: forms.length,
    n_password_inputs: inputs.filter((i) => pyStrip(attr(i, 'type') || '').toLowerCase() === 'password').length,
    n_inputs: inputs.length,
    n_external_form_actions: nExternal,
    n_links: linkDomains.length,
    // float32 in the StaticView parquet, which the Python scores read
    external_link_fraction: Math.fround(linkDomains.length
      ? webLinks.filter((d) => d !== domain).length / linkDomains.length : 0),
    n_scripts: scripts.length,
    n_iframes: all('iframe').length,
    html_length: pyLen(html),
    n_meta_refresh: metas.filter((m) => pyStrip(attr(m, 'http-equiv') || '').toLowerCase() === 'refresh').length,
  };
}

/** Parse a snapshot's HTML with scripting off and take its StaticView. */
export function viewOfHtml(url, html) {
  return staticView(url, html, new DOMParser().parseFromString(html, 'text/html'));
}

/** The live page as Playwright's page.content() serializes it: the doctype, then the root element's outerHTML. */
export function serialize(doc) {
  let out = '';
  if (doc.doctype) out = new XMLSerializer().serializeToString(doc.doctype);
  if (doc.documentElement) out += doc.documentElement.outerHTML;
  return out;
}
