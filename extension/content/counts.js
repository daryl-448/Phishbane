// Only the page world sees calls made by page scripts. Count API names, never arguments,
// return values, cookies or keystrokes. Leave direct eval alone: wrapping changes lexical scope.
(() => {
  let counts = Object.create(null);
  let active = true;
  const dispatch = window.dispatchEvent.bind(window);
  const stringify = JSON.stringify;
  const Event = CustomEvent;
  const later = window.setTimeout.bind(window);
  let timer;
  window.addEventListener('__antiphish_active', (e) => {
    active = e.detail === true;
    if (!active) counts = Object.create(null);
  });
  function flush() {
    timer = null;
    if (active) dispatch(new Event('__antiphish_counts', { detail: stringify(counts) }));
  }
  function hit(name) {
    if (!active) return;
    counts[name] = (counts[name] || 0) + 1;
    if (!timer) timer = later(flush, 250);
  }

  const APIS = [
    ['setTimeout', 'window', 'setTimeout', 'method'],
    ['setInterval', 'window', 'setInterval', 'method'],
    ['document.write', 'Document.prototype', 'write', 'method'],
    ['document.writeln', 'Document.prototype', 'writeln', 'method'],
    ['atob', 'window', 'atob', 'method'],
    ['document.cookie.get', 'Document.prototype', 'cookie', 'getter'],
    ['document.cookie.set', 'Document.prototype', 'cookie', 'setter'],
    ['Storage.getItem', 'Storage.prototype', 'getItem', 'method'],
    ['Storage.setItem', 'Storage.prototype', 'setItem', 'method'],
    ['indexedDB.open', 'IDBFactory.prototype', 'open', 'method'],
    ['geolocation.getCurrentPosition', 'Geolocation.prototype', 'getCurrentPosition', 'method'],
    ['geolocation.watchPosition', 'Geolocation.prototype', 'watchPosition', 'method'],
    ['getUserMedia', 'MediaDevices.prototype', 'getUserMedia', 'method'],
    ['Notification.requestPermission', 'Notification', 'requestPermission', 'method'],
    ['permissions.query', 'Permissions.prototype', 'query', 'method'],
    ['canvas.toDataURL', 'HTMLCanvasElement.prototype', 'toDataURL', 'method'],
    ['canvas.toBlob', 'HTMLCanvasElement.prototype', 'toBlob', 'method'],
    ['canvas.getImageData', 'CanvasRenderingContext2D.prototype', 'getImageData', 'method'],
    ['webgl.getParameter', 'WebGLRenderingContext.prototype', 'getParameter', 'method'],
    ['webgl2.getParameter', 'WebGL2RenderingContext.prototype', 'getParameter', 'method'],
    ['navigator.userAgent', 'Navigator.prototype', 'userAgent', 'getter'],
    ['navigator.plugins', 'Navigator.prototype', 'plugins', 'getter'],
    ['navigator.webdriver', 'Navigator.prototype', 'webdriver', 'getter'],
    ['fetch', 'window', 'fetch', 'method'],
    ['XMLHttpRequest.open', 'XMLHttpRequest.prototype', 'open', 'method'],
    ['XMLHttpRequest.send', 'XMLHttpRequest.prototype', 'send', 'method'],
    ['sendBeacon', 'Navigator.prototype', 'sendBeacon', 'method'],
    ['WebSocket', 'window', 'WebSocket', 'ctor'],
    ['serviceWorker.register', 'ServiceWorkerContainer.prototype', 'register', 'method'],
    ['form.submit', 'HTMLFormElement.prototype', 'submit', 'method'],
    ['window.open', 'window', 'open', 'method'],
    ['clipboard.writeText', 'Clipboard.prototype', 'writeText', 'method'],
    ['clipboard.readText', 'Clipboard.prototype', 'readText', 'method'],
    ['history.pushState', 'History.prototype', 'pushState', 'method'],
    ['history.replaceState', 'History.prototype', 'replaceState', 'method'],
    ['Worker', 'window', 'Worker', 'ctor'],
    ['SharedWorker', 'window', 'SharedWorker', 'ctor'],
    ['WebAssembly.instantiate', 'WebAssembly', 'instantiate', 'method'],
    ['WebAssembly.instantiateStreaming', 'WebAssembly', 'instantiateStreaming', 'method'],
    ['WebAssembly.compile', 'WebAssembly', 'compile', 'method'],
    ['addEventListener', 'EventTarget.prototype', 'addEventListener', 'method'],
  ];

  for (const [name, path, key, kind] of APIS) {
    try {
      const target = path.split('.').reduce((obj, part) => obj?.[part], window);
      if (!target) continue;
      const desc = Object.getOwnPropertyDescriptor(target, key);
      const slot = kind === 'getter' ? 'get' : kind === 'setter' ? 'set' : 'value';
      if (typeof desc?.[slot] !== 'function') continue;
      const { apply, construct } = Reflect;
      desc[slot] = new Proxy(desc[slot], {
        apply(fn, receiver, args) { hit(name); return apply(fn, receiver, args); },
        construct(fn, args, ctor) { hit(name); return construct(fn, args, ctor); },
      });
      Object.defineProperty(target, key, desc);
    } catch { /* API unavailable in this frame */ }
  }
})();
