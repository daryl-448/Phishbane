// U5's replay of a saved capture record (antiphish/timeline.py points and _view), so the extension's code can score
// the records U5 scored and scripts/u6_parity.py can compare the two. The live extension does not use this file.

import { Seen, eventFeatures } from './events.js';
import { viewOfHtml } from './view.js';

function crawlerIndex(record, type, trigger) {
  return record.events.findIndex((e) => e && e.src === 'crawler' && e.type === type
    && (trigger === undefined || e.trigger === trigger));
}

function cutoffIndex(record) {
  for (const type of ['type', 'end']) {
    const i = crawlerIndex(record, type);
    if (i >= 0) return i;
  }
  return record.events.length;
}

const hasHtml = (record, snap) => Object.hasOwn(record.html, snap.html_sha256);
const web = (url) => url.startsWith('http://') || url.startsWith('https://');

/** timeline.points: [{name, stop, snapshot}] for `loaded` and `last`, or [] without a `loaded` snapshot with HTML. */
export function points(record) {
  const loaded = record.snapshots.find((s) => s.trigger === 'loaded');
  const loadedStop = crawlerIndex(record, 'snapshot', 'loaded');
  const cut = cutoffIndex(record);
  if (!loaded || !hasHtml(record, loaded) || loadedStop < 0 || loadedStop > cut) return [];
  let latest = loaded, latestStop = loadedStop;
  for (const snap of record.snapshots) {
    const stop = crawlerIndex(record, 'snapshot', snap.trigger);
    if (stop >= 0 && latestStop < stop && stop < cut && hasHtml(record, snap)) { latest = snap; latestStop = stop; }
  }
  return [{ name: 'loaded', stop: loadedStop, snapshot: loaded }, { name: 'last', stop: cut, snapshot: latest }];
}

/** The StaticView of a point's snapshot: its URL if a web page, else the main frame's last web URL before it. */
export function pointView(record, point) {
  const snap = point.snapshot;
  const url = web(snap.url || '') ? snap.url : new Seen(record, point.stop).urlAt();
  return viewOfHtml(url, record.html[snap.html_sha256]);
}

/** Each point's view and event features. The `last` view is the `loaded` one when they share a snapshot. */
export function replay(record) {
  const pts = points(record);
  const views = new Map();
  return pts.map((p) => {
    if (!views.has(p.snapshot)) views.set(p.snapshot, pointView(record, p));
    return { name: p.name, stop: p.stop, view: views.get(p.snapshot), events: eventFeatures(record, p.stop) };
  });
}
