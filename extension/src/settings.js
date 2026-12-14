export const warningPage = chrome.runtime.getURL('warning.html');
export const warningKey = (tabId) => 'warning:' + tabId;
export const allowKey = (origin) => 'allow:' + origin;

export function webOrigin(url) {
  try {
    const parsed = new URL(url);
    if (['http:', 'https:'].includes(parsed.protocol)) return parsed.origin;
  } catch { /* Chrome may omit a restricted tab's URL. */ }
  return null;
}

export async function settings() {
  const values = await chrome.storage.local.get();
  const allowed = new Set();
  for (const key of Object.keys(values)) {
    if (key.startsWith('allow:') && values[key] === true) allowed.add(key.slice(6));
  }
  return { paused: values.paused === true, allowed };
}
