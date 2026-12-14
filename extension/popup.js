import { allowKey, settings, webOrigin } from './src/settings.js';

const toggle = document.querySelector('#enabled');
const allow = document.querySelector('#allow');
const error = document.querySelector('#error');

async function update(write) {
  try {
    error.textContent = '';
    await write?.();
    await render();
  } catch {
    error.textContent = 'Could not update settings. Reopen Phishbane to try again.';
  }
}

async function render() {
  const { paused, allowed } = await settings();
  toggle.checked = !paused;
  toggle.disabled = false;
  document.querySelector('#status').textContent = paused ? 'Protection paused' : 'Protection on';
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const origin = webOrigin(tab?.url);
  document.querySelector('#site').hidden = !origin || allowed.has(origin);
  document.querySelector('#origin').textContent = origin;
  allow.onclick = () => update(() => chrome.storage.local.set({ [allowKey(origin)]: true }));

  document.querySelector('#empty').hidden = allowed.size > 0;
  const list = document.querySelector('ul');
  list.replaceChildren();
  for (const site of [...allowed].sort()) {
    const item = document.createElement('li');
    const name = document.createElement('bdi');
    name.dir = 'ltr';
    name.textContent = site;
    const remove = document.createElement('button');
    remove.textContent = 'Remove';
    remove.setAttribute('aria-label', 'Remove ' + site);
    remove.onclick = () => update(() => chrome.storage.local.remove(allowKey(site)));
    item.append(name, remove);
    list.append(item);
  }
}

toggle.onchange = () => update(() => chrome.storage.local.set({ paused: !toggle.checked }));
update();
