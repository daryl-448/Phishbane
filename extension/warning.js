import { allowKey, warningKey, webOrigin } from './src/settings.js';

const proceed = document.querySelector('#continue');
const status = document.querySelector('#status');
const expired = 'This warning has expired. The original address is no longer available.';

document.querySelector('#leave').onclick = async () => {
  try {
    const tab = await chrome.tabs.getCurrent();
    await chrome.storage.session.remove(warningKey(tab.id));
  } finally {
    location.replace('about:blank');
  }
};

async function warning() {
  const tab = await chrome.tabs.getCurrent();
  const key = warningKey(tab.id);
  const record = (await chrome.storage.session.get(key))[key];
  if (!record || '#' + record.token !== location.hash || !webOrigin(record.url)) return null;
  return { key, url: record.url, origin: webOrigin(record.url) };
}

async function init() {
  const target = await warning();
  if (!target) {
    status.textContent = expired;
    return;
  }
  document.querySelector('#origin').textContent = target.origin;
  document.querySelector('#details').hidden = false;
  proceed.hidden = false;
  proceed.onclick = async () => {
    proceed.disabled = true;
    try {
      if ((await warning())?.url !== target.url) {
        status.textContent = expired;
        return;
      }
      await chrome.storage.local.set({ [allowKey(target.origin)]: true });
      await chrome.storage.session.remove(target.key);
      location.replace(target.url);
    } catch {
      status.textContent = 'Could not continue. Please try again.';
      proceed.disabled = false;
    }
  };
}
init().catch(() => { status.textContent = expired; });
