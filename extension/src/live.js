// A tab's timeline in the shape of a U5 capture record, built from what the extension sees live, so that
// events.js reads it as it reads the crawler's records:
// - `task.url`: the URL the visit started at, before server redirects; a client redirect keeps the visit going.
// - `events`: content script events, and a crawler-style `nav` event for each main-frame commit and
//   same-document navigation, in arrival order.
// - `requests`: {t, url, method, type} per webRequest, at most MAX_REQUESTS, with Chrome's resource types mapped to
//   Playwright's, which the crawler recorded.
//
// What differs from the crawler, and why it is small: the crawler opened each URL in a fresh context, so the extension
// starts a visit at each main-frame navigation the user starts. A request the old page sends after that point counts
// toward the new visit. webRequest calls fetch() and XHR both `xmlhttprequest`; a request is `fetch` when its frame's
// resource timing names fetch as the initiator before the request is scored, else `xhr`.

export const MAX_REQUESTS = 1000;  // as the crawler
export const MAX_EVENTS = 20000;

const TYPES = {
  main_frame: 'document', sub_frame: 'document', stylesheet: 'stylesheet', script: 'script', image: 'image',
  font: 'font', media: 'media', xmlhttprequest: 'xhr', ping: 'ping', websocket: 'websocket',
};
export const requestType = (chromeType) => TYPES[chromeType] || 'other';

export class Visit {
  constructor(url, t) {
    this.record = { task: { url }, events: [], requests: [] };
    this.started = t;
    this.fetches = new Map();  // url -> fetch() responses seen, not yet matched to a request
    this.risk = { loaded: null, credential: null, focus: null };
  }

  nav(url, t) { this.push({ t, src: 'crawler', type: 'nav', url }); }

  push(event) { if (this.record.events.length < MAX_EVENTS) this.record.events.push(event); }

  request(details) {
    if (this.record.requests.length >= MAX_REQUESTS) return;
    // Chrome's own favicon fetch, which Playwright never reported to the crawler.
    if (details.type === 'image' && /^https?:\/\/[^/]+\/favicon\.ico$/.test(details.url)) return;
    this.record.requests.push({ t: details.timeStamp, url: details.url, method: details.method,
      type: requestType(details.type) });
  }

  sawFetches(urls) {
    for (const u of urls) {
      if (this.fetches.size >= MAX_REQUESTS) break;
      this.fetches.set(u, (this.fetches.get(u) || 0) + 1);
    }
    // Relabel the earliest xhr requests to each URL, one per fetch response.
    for (const q of this.record.requests) {
      const n = q.type === 'xhr' && this.fetches.get(q.url);
      if (n) { q.type = 'fetch'; this.fetches.set(q.url, n - 1); }
    }
  }

  /** The largest risk over the points scored so far, as U5 takes a capture's risk. */
  maxRisk() {
    const rs = Object.values(this.risk).filter((r) => r !== null);
    return rs.length ? Math.max(...rs) : null;
  }
}
