// Stub wallet for the crawler, capture protocol version 2. DESIGN.md "Crypto scams", "Crawler", is the spec.
// livecapture/wallet.py fills in the config. crawl.py runs this after its forwarder and before instrument.js.
(() => { try {
  const W = window;
  const CONFIG = __WALLET_CONFIG__;

  // Originals, saved before page scripts run, so a page that replaces them cannot break the stub, and the stub
  // never calls a wrapper that instrument.js installs after it.
  const apply = Reflect.apply, create = Object.create, freeze = Object.freeze, defProp = Object.defineProperty;
  const getDesc = Object.getOwnPropertyDescriptor;
  const dispatch = EventTarget.prototype.dispatchEvent, listen = EventTarget.prototype.addEventListener;
  const CE = CustomEvent, EventC = Event, ErrorC = Error, PromiseC = Promise, U8 = Uint8Array, Big = BigInt;
  const isArray = Array.isArray;
  const stringify = JSON.stringify, microtask = W.queueMicrotask, loc = W.location;
  const cryptoObj = W.crypto, getRandom = Crypto.prototype.getRandomValues;
  const perf = W.performance, perfNow = Performance.prototype.now, origin = perf.timeOrigin;
  const encoder = new TextEncoder(), encode = TextEncoder.prototype.encode;
  const toLower = String.prototype.toLowerCase, strSlice = String.prototype.slice, bigToString = BigInt.prototype.toString;
  if (getDesc(W, 'ethereum')) return; // installed already in this realm

  const table = (entries) => Object.assign(create(null), entries);
  const lower = (s) => apply(toLower, s, []);
  const hex = (x, bytes) => { let h = apply(bigToString, x, [16]); while (h.length < 2 * bytes) h = '0' + h; return h; };
  const quantity = (x) => '0x' + apply(bigToString, x, [16]);
  const utf8 = (s) => apply(encode, encoder, [s]);
  const random = (n) => { const b = new U8(n); apply(getRandom, cryptoObj, [b]); return b; };
  // Reads n bytes by index, never through a typed-array getter that a page can replace to see a nonce.
  const fromBytes = (b, n) => { let x = 0n; for (let i = 0; i < n; i++) x = (x << 8n) | Big(b[i]); return x; };
  const HEX_DIGIT = table({});
  for (let i = 0; i < 16; i++) HEX_DIGIT[i.toString(16)] = HEX_DIGIT[i.toString(16).toUpperCase()] = i;
  const isHex = (s) => {
    if (s.length % 2 || s[0] !== '0' || s[1] !== 'x') return false;
    for (let i = 2; i < s.length; i++) if (HEX_DIGIT[s[i]] === undefined) return false;
    return true;
  };
  const hexBytes = (s) => {
    const out = new U8((s.length - 2) / 2);
    for (let i = 0; i < out.length; i++) out[i] = HEX_DIGIT[s[2 + 2 * i]] * 16 + HEX_DIGIT[s[3 + 2 * i]];
    return out;
  };

  // Keccak-256: round constants, and rotation offsets by lane x + 5y.
  const RC = [
    0x0000000000000001n, 0x0000000000008082n, 0x800000000000808an, 0x8000000080008000n,
    0x000000000000808bn, 0x0000000080000001n, 0x8000000080008081n, 0x8000000000008009n,
    0x000000000000008an, 0x0000000000000088n, 0x0000000080008009n, 0x000000008000000an,
    0x000000008000808bn, 0x800000000000008bn, 0x8000000000008089n, 0x8000000000008003n,
    0x8000000000008002n, 0x8000000000000080n, 0x000000000000800an, 0x800000008000000an,
    0x8000000080008081n, 0x8000000000008080n, 0x0000000080000001n, 0x8000000080008008n,
  ];
  const ROT = [0n, 1n, 62n, 28n, 27n, 36n, 44n, 6n, 55n, 20n, 3n, 10n, 43n, 25n, 39n, 41n, 45n, 15n, 21n, 8n, 18n, 2n, 61n, 56n, 14n];
  const MASK = (1n << 64n) - 1n, RATE = 136;
  const rotl = (v, n) => ((v << n) | (v >> (64n - n))) & MASK;
  const permute = (s) => {
    const c = [], b = [];
    for (let round = 0; round < 24; round++) {
      for (let x = 0; x < 5; x++) c[x] = s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20];
      for (let x = 0; x < 5; x++) {
        const d = c[(x + 4) % 5] ^ rotl(c[(x + 1) % 5], 1n);
        for (let y = 0; y < 25; y += 5) s[y + x] ^= d;
      }
      for (let i = 0; i < 25; i++) {
        const x = i % 5, y = (i - x) / 5;
        b[y + 5 * ((2 * x + 3 * y) % 5)] = rotl(s[i], ROT[i]);
      }
      for (let y = 0; y < 25; y += 5) {
        for (let x = 0; x < 5; x++) s[y + x] = b[y + x] ^ (~b[y + ((x + 1) % 5)] & b[y + ((x + 2) % 5)]);
      }
      s[0] ^= RC[round];
    }
  };
  // The digest as a big-endian integer.
  const keccak256 = (bytes) => {
    const padded = new U8(bytes.length + RATE - (bytes.length % RATE));
    for (let i = 0; i < bytes.length; i++) padded[i] = bytes[i];
    padded[bytes.length] ^= 0x01;
    padded[padded.length - 1] ^= 0x80;
    const s = [];
    for (let i = 0; i < 25; i++) s[i] = 0n;
    for (let off = 0; off < padded.length; off += RATE) {
      for (let i = 0; i < RATE / 8; i++) {
        let lane = 0n;
        for (let j = 7; j >= 0; j--) lane = (lane << 8n) | Big(padded[off + 8 * i + j]);
        s[i] ^= lane;
      }
      permute(s);
    }
    let out = 0n;
    for (let i = 0; i < 4; i++) for (let j = 0n; j < 64n; j += 8n) out = (out << 8n) | ((s[i] >> j) & 0xffn);
    return out;
  };

  // secp256k1 (SEC 2), affine points as [x, y], null for the point at infinity.
  const P = 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2fn;
  const N = 0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141n;
  const G = [
    0x79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798n,
    0x483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8n,
  ];
  const mod = (a, m) => { const r = a % m; return r < 0n ? r + m : r; };
  const inverse = (a, m) => {
    let r0 = m, r1 = mod(a, m), t0 = 0n, t1 = 1n;
    while (r1 !== 0n) {
      const q = r0 / r1, r = r0 - q * r1, t = t0 - q * t1;
      r0 = r1; r1 = r; t0 = t1; t1 = t;
    }
    return mod(t0, m);
  };
  const add = (a, b) => {
    if (a === null) return b;
    if (b === null) return a;
    let m;
    if (a[0] === b[0]) {
      if (mod(a[1] + b[1], P) === 0n) return null;
      m = mod(3n * a[0] * a[0] * inverse(2n * a[1], P), P);
    } else {
      m = mod((b[1] - a[1]) * inverse(b[0] - a[0], P), P);
    }
    const x = mod(m * m - a[0] - b[0], P);
    return [x, mod(m * (a[0] - x) - a[1], P)];
  };
  const multiply = (k) => {
    let out = null;
    for (let point = G; k > 0n; k >>= 1n, point = add(point, point)) if (k & 1n) out = add(out, point);
    return out;
  };
  const KEY = Big('0x' + CONFIG.key);
  // ECDSA with a fresh random nonce, low s, and v = 27 + recovery id. The key holds nothing.
  const sign = (z) => {
    for (;;) {
      const k = fromBytes(random(32), 32);
      if (k === 0n || k >= N) continue;
      const R = multiply(k), r = mod(R[0], N);
      let s = mod(inverse(k, N) * (z + r * KEY), N), recovery = R[1] & 1n;
      if (r === 0n || s === 0n) continue;
      if (s > N >> 1n) { s = N - s; recovery ^= 1n; }
      return '0x' + hex(r, 32) + hex(s, 32) + hex(27n + recovery, 1);
    }
  };

  // Answers. A handler takes the call's params and returns an outcome; a call without a handler is unsupported.
  const result = (value) => ({ answer: 'result', value });
  const REJECTED = freeze({ answer: 'reject', code: 4001, message: 'User rejected the request.' });
  const UNSUPPORTED = freeze({ answer: 'unsupported', code: 4200, message: 'The requested method is not supported.' });
  const rejected = () => REJECTED;
  const now = () => origin + apply(perfNow, perf, []);
  // One stub_call per answered call, sent the way instrument.js sends its events.
  const log = (method, answer) => {
    const e = create(null);
    e.t = now(); e.src = 'stub'; e.doc = null; e.type = 'stub_call';
    e.url = loc.href; e.top = W === W.top; e.method = method; e.answer = answer;
    apply(dispatch, W, [new CE('__antiphish', { detail: apply(stringify, null, [e]) })]);
  };
  const respond = (handlers, method, params) => {
    let out = UNSUPPORTED;
    try {
      const handler = typeof method === 'string' ? handlers[method] : undefined;
      if (handler) out = handler(params);
    } catch (e) {
      out = REJECTED; // params it cannot read, refused as a user would
    }
    try { log(typeof method === 'string' ? method : null, out.answer); } catch (e) {}
    return out;
  };
  const failure = (out) => { const e = new ErrorC(out.message); e.code = out.code; return e; };
  const settle = (out) => new PromiseC((resolve, reject) => (out.answer === 'result' ? resolve(out.value) : reject(failure(out))));

  // Provider events. Registering a listener is not a call, so it is never logged.
  const emitter = () => {
    const listeners = create(null);
    const on = function (event, fn) {
      const old = listeners[event] || [], next = [];
      for (let i = 0; i < old.length; i++) next[i] = old[i];
      next[old.length] = fn;
      listeners[event] = next;
      return this;
    };
    const off = function (event, fn) {
      const old = listeners[event] || [], next = [];
      let removed = false;
      for (let i = 0; i < old.length; i++) {
        if (!removed && old[i] === fn) removed = true;
        else next[next.length] = old[i];
      }
      listeners[event] = next;
      return this;
    };
    const once = function (event, fn) {
      const wrapper = function (arg) { off(event, wrapper); return apply(fn, this, [arg]); };
      on(event, wrapper);
      return this;
    };
    const removeAll = function (event) {
      for (const k in listeners) if (event === undefined || k === event) delete listeners[k];
      return this;
    };
    const emit = (event, arg) => {
      const fns = listeners[event];
      for (let i = 0; fns && i < fns.length; i++) {
        try { apply(fns[i], undefined, [arg]); } catch (e) {}
      }
    };
    return { on, off, once, removeAll, emit };
  };

  // EVM: one MetaMask-like provider, as window.ethereum and through EIP-6963.
  let evmConnected = false, chain = '0x1';
  const evmEvents = emitter();
  const connectEvm = () => {
    if (!evmConnected) {
      evmConnected = true;
      evmEvents.emit('connect', { chainId: chain });
      evmEvents.emit('accountsChanged', [CONFIG.evm]);
    }
    return [CONFIG.evm];
  };
  const permissions = () => [
    { parentCapability: 'eth_accounts', invoker: loc.origin, caveats: [{ type: 'restrictReturnedAccounts', value: [CONFIG.evm] }] },
  ];
  const switchChain = (params) => {
    const id = quantity(Big(params[0].chainId));
    if (id !== chain) {
      chain = id;
      evmEvents.emit('chainChanged', id);
    }
    return null;
  };
  // personal_sign: [message, address] or [address, message]. A 0x hex message is bytes, anything else UTF-8.
  const personalSign = (params) => {
    const first = params[0], second = params[1];
    const message = typeof first === 'string' && lower(first) === CONFIG.evm ? second : first;
    if (typeof message !== 'string') return REJECTED;
    const body = isHex(message) ? hexBytes(message) : utf8(message);
    const head = utf8('\x19Ethereum Signed Message:\n' + body.length);
    const signed = new U8(head.length + body.length);
    for (let i = 0; i < head.length; i++) signed[i] = head[i];
    for (let i = 0; i < body.length; i++) signed[head.length + i] = body[i];
    return result(sign(keccak256(signed)));
  };

  // Fixed chain state, so libraries that read before they build a request reach the request with no network call.
  const BLOCK = '0x1945ba0', BASE_FEE = '0x3b9aca00', TIP = '0x3b9aca00', GAS_PRICE = '0x77359400', GAS = '0x186a0';
  const ZERO_WORD = '0x' + '0'.repeat(64), ZERO_ADDRESS = '0x' + '0'.repeat(40), EMPTY_BLOOM = '0x' + '0'.repeat(512);
  const EMPTY_TRIE = '0x56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421';
  const TEN_ETH = quantity(10n * 10n ** 18n), THOUSAND_TOKENS = '0x' + hex(1000n * 10n ** 18n, 32);
  const block = () => ({
    number: BLOCK,
    hash: '0x31ebf5ab8532277604f504f83486fdf8ecf59747705729ee3e4c0777266faef3',
    parentHash: '0xc1aab3fb3c0d8b3dd72e2a0c7ef492fd5a3069cd27088ebe91723c085c6af4a1',
    nonce: '0x0000000000000000',
    mixHash: '0xeaa44c6aee3a72a8cf32908dbea06e196dc509cf0df5a9033f901d4b1a43eef5',
    sha3Uncles: '0x1dcc4de8dec75d7aab85b567b6ccd41ad312451b948a7413f0a142fd40d49347',
    logsBloom: EMPTY_BLOOM,
    transactionsRoot: EMPTY_TRIE,
    stateRoot: '0x6daed8b85eb244ed6789012f3a670c3e14bba00cb947789c14c88c23f51b9d9d',
    receiptsRoot: EMPTY_TRIE,
    miner: ZERO_ADDRESS,
    difficulty: '0x0',
    extraData: '0x',
    size: '0x220',
    gasLimit: '0x1c9c380',
    gasUsed: '0x0',
    timestamp: '0x6b08c800',
    baseFeePerGas: BASE_FEE,
    transactions: [],
    uncles: [],
    withdrawals: [],
    withdrawalsRoot: EMPTY_TRIE,
  });
  const feeHistory = (params) => {
    let n = Big(params[0]);
    if (n < 1n) n = 1n;
    if (n > 1024n) n = 1024n;
    const percentiles = params[2] || [];
    const out = { oldestBlock: quantity(Big(BLOCK) - n + 1n), baseFeePerGas: [BASE_FEE], gasUsedRatio: [], reward: [] };
    for (let i = 0n; i < n; i++) {
      const tips = [];
      for (let j = 0; j < percentiles.length; j++) tips[j] = TIP;
      out.baseFeePerGas[out.baseFeePerGas.length] = BASE_FEE;
      out.gasUsedRatio[out.gasUsedRatio.length] = 0.5;
      out.reward[out.reward.length] = tips;
    }
    return out;
  };
  const isBalanceOf = (params) => {
    const tx = params && params[0], data = tx && (tx.data || tx.input);
    return typeof data === 'string' && lower(apply(strSlice, data, [0, 10])) === '0x70a08231';
  };

  const EVM = table({
    eth_accounts: () => result(evmConnected ? [CONFIG.evm] : []),
    eth_coinbase: () => result(evmConnected ? CONFIG.evm : null),
    eth_requestAccounts: () => result(connectEvm()),
    wallet_requestPermissions: () => { connectEvm(); return result(permissions()); },
    wallet_getPermissions: () => result(evmConnected ? permissions() : []),
    eth_chainId: () => result(chain),
    net_version: () => result('' + Big(chain)),
    wallet_switchEthereumChain: (p) => result(switchChain(p)),
    wallet_addEthereumChain: (p) => result(switchChain(p)),
    wallet_watchAsset: () => result(true),
    wallet_getCapabilities: () => result({}),
    web3_clientVersion: () => result('MetaMask/v12.10.4'),
    eth_syncing: () => result(false),
    eth_blockNumber: () => result(BLOCK),
    eth_gasPrice: () => result(GAS_PRICE),
    eth_maxPriorityFeePerGas: () => result(TIP),
    eth_feeHistory: (p) => result(feeHistory(p)),
    eth_estimateGas: () => result(GAS),
    eth_getBalance: () => result(CONFIG.fake_holdings ? TEN_ETH : '0x0'),
    eth_getTransactionCount: () => result('0x0'),
    eth_call: (p) => result(CONFIG.fake_holdings && isBalanceOf(p) ? THOUSAND_TOKENS : ZERO_WORD),
    eth_getCode: () => result('0x'),
    eth_getBlockByNumber: () => result(block()),
    eth_getBlockByHash: () => result(block()),
    eth_getTransactionReceipt: () => result(null),
    eth_getTransactionByHash: () => result(null),
    personal_sign: personalSign,
    eth_sendTransaction: rejected,
    eth_signTransaction: rejected,
    eth_sendRawTransaction: rejected,
    eth_sign: rejected,
    eth_signTypedData: rejected,
    eth_signTypedData_v1: rejected,
    eth_signTypedData_v3: rejected,
    eth_signTypedData_v4: rejected,
    wallet_sendCalls: rejected,
  });

  const request = (args) => {
    const ok = args !== null && typeof args === 'object';
    return settle(respond(EVM, ok ? args.method : undefined, ok ? args.params : undefined));
  };
  const answer = (payload) => {
    const ok = payload !== null && typeof payload === 'object';
    const out = respond(EVM, ok ? payload.method : undefined, ok ? payload.params : undefined);
    const response = { id: ok ? payload.id : undefined, jsonrpc: '2.0' };
    if (out.answer === 'result') response.result = out.value;
    else response.error = { code: out.code, message: out.message };
    return [out, response];
  };
  // A legacy JSON-RPC batch gets an array of responses and no error, as MetaMask's sendAsync answers one.
  const sendAsync = (payload, callback) => {
    let err = null, response;
    if (isArray(payload)) {
      response = [];
      for (let i = 0; i < payload.length; i++) response[i] = answer(payload[i])[1];
    } else {
      const one = answer(payload);
      if (one[0].answer !== 'result') err = failure(one[0]);
      response = one[1];
    }
    if (typeof callback === 'function') apply(microtask, W, [() => callback(err, response)]);
  };
  let rpcId = 0;
  // As MetaMask's: send(method, params) answers the whole JSON-RPC response, send(payload, callback) is sendAsync, and
  // send(payload) answers synchronously.
  const send = (methodOrPayload, paramsOrCallback) => {
    if (typeof methodOrPayload !== 'string') {
      if (typeof paramsOrCallback === 'function' || isArray(methodOrPayload)) return sendAsync(methodOrPayload, paramsOrCallback);
      return answer(methodOrPayload)[1];
    }
    const out = respond(EVM, methodOrPayload, paramsOrCallback);
    return settle(out.answer === 'result' ? result({ id: ++rpcId, jsonrpc: '2.0', result: out.value }) : out);
  };
  // Not frozen, like MetaMask's: old kits set properties on window.ethereum, which throws on a frozen object in strict code.
  const ethereum = {
    isMetaMask: true,
    get chainId() { return chain; },
    get networkVersion() { return '' + Big(chain); },
    get selectedAddress() { return evmConnected ? CONFIG.evm : null; },
    isConnected: () => true,
    _metamask: freeze({ isUnlocked: () => settle(result(true)) }),
    request,
    enable: () => settle(respond(EVM, 'eth_requestAccounts', [])),
    send,
    sendAsync,
    on: evmEvents.on,
    addListener: evmEvents.on,
    once: evmEvents.once,
    off: evmEvents.off,
    removeListener: evmEvents.off,
    removeAllListeners: evmEvents.removeAll,
  };
  const uuid = () => {
    const b = random(16);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let s = '';
    for (let i = 0; i < 16; i++) s += (i === 4 || i === 6 || i === 8 || i === 10 ? '-' : '') + hex(Big(b[i]), 1);
    return s;
  };
  const METAMASK_ICON = 'data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI5NiIgaGVpZ2h0PSI5NiI+PHJlY3Qgd2lkdGg9Ijk2IiBoZWlnaHQ9Ijk2IiByeD0iMjAiIGZpbGw9IiNmNjg1MWIiLz48L3N2Zz4=';
  const ANNOUNCED = freeze({ info: freeze({ uuid: uuid(), name: 'MetaMask', icon: METAMASK_ICON, rdns: 'io.metamask' }), provider: ethereum });
  const announce = () => {
    try { apply(dispatch, W, [new CE('eip6963:announceProvider', { detail: ANNOUNCED })]); } catch (e) {}
  };

  // Solana: one Phantom-like wallet, as window.solana and window.phantom.solana and through the Wallet Standard.
  const ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
  const KEY_BYTES = new U8(32);
  let pk = 0n;
  for (const ch of CONFIG.solana) pk = pk * 58n + BigInt(ALPHABET.indexOf(ch));
  for (let i = 31; i >= 0; i--, pk >>= 8n) KEY_BYTES[i] = Number(pk & 0xffn);
  // The methods of @solana/web3.js's PublicKey that kits call on a wallet's key.
  const publicKey = freeze({
    toBase58: () => CONFIG.solana,
    toString: () => CONFIG.solana,
    toJSON: () => CONFIG.solana,
    toBytes: () => new U8(KEY_BYTES),
    toBuffer: () => new U8(KEY_BYTES),
    equals: (other) => {
      try { return other.toBase58() === CONFIG.solana; } catch (e) { return false; }
    },
  });
  const SOLANA_CHAINS = freeze(['solana:mainnet', 'solana:devnet', 'solana:testnet']);
  let solanaConnected = false;
  const solanaEvents = emitter(), standardEvents = emitter();
  const accounts = () => (solanaConnected ? [account] : []);
  // false when the page asked to connect only if trusted and no connection was made yet.
  const connectSolana = (trustedOnly) => {
    if (!solanaConnected) {
      if (trustedOnly) return false;
      solanaConnected = true;
      solanaEvents.emit('connect', publicKey);
      standardEvents.emit('change', { accounts: accounts() });
    }
    return true;
  };
  const disconnectSolana = () => {
    if (solanaConnected) {
      solanaConnected = false;
      solanaEvents.emit('disconnect');
      standardEvents.emit('change', { accounts: [] });
    }
    return result(undefined);
  };

  const SOLANA = table({
    connect: (opts) => (connectSolana(!!(opts && opts.onlyIfTrusted)) ? result({ publicKey }) : REJECTED),
    disconnect: disconnectSolana,
    signTransaction: rejected,
    signAllTransactions: rejected,
    signAndSendTransaction: rejected,
    signMessage: rejected,
  });
  const solana = {
    isPhantom: true,
    get publicKey() { return solanaConnected ? publicKey : null; },
    get isConnected() { return solanaConnected; },
    request: (args) => {
      const ok = args !== null && typeof args === 'object';
      return settle(respond(SOLANA, ok ? args.method : undefined, ok ? args.params : undefined));
    },
    on: solanaEvents.on,
    addListener: solanaEvents.on,
    once: solanaEvents.once,
    off: solanaEvents.off,
    removeListener: solanaEvents.off,
    removeAllListeners: solanaEvents.removeAll,
  };
  for (const name in SOLANA) solana[name] = (arg) => settle(respond(SOLANA, name, arg));

  // Wallet Standard features: each `namespace:method` feature carries a method of that name.
  const STANDARD = table({
    'standard:connect': (input) => (connectSolana(!!(input && input.silent)) ? result({ accounts: accounts() }) : REJECTED),
    'standard:disconnect': disconnectSolana,
    'solana:signAndSendTransaction': rejected,
    'solana:signTransaction': rejected,
    'solana:signMessage': rejected,
    'solana:signIn': rejected,
  });
  const TRANSACTION_VERSIONS = freeze(['legacy', 0]);
  const features = {
    'standard:events': freeze({
      version: '1.0.0',
      on: (event, listener) => { standardEvents.on(event, listener); return () => { standardEvents.off(event, listener); }; },
    }),
  };
  for (const name in STANDARD) {
    const method = name.slice(name.indexOf(':') + 1);
    const feature = { version: '1.0.0', [method]: (input) => settle(respond(STANDARD, name, input)) };
    if (method === 'signTransaction' || method === 'signAndSendTransaction') feature.supportedTransactionVersions = TRANSACTION_VERSIONS;
    features[name] = freeze(feature);
  }
  const account = freeze({
    address: CONFIG.solana,
    get publicKey() { return new U8(KEY_BYTES); },
    chains: SOLANA_CHAINS,
    features: freeze(['solana:signAndSendTransaction', 'solana:signTransaction', 'solana:signMessage', 'solana:signIn']),
  });
  const PHANTOM_ICON = 'data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI5NiIgaGVpZ2h0PSI5NiI+PHJlY3Qgd2lkdGg9Ijk2IiBoZWlnaHQ9Ijk2IiByeD0iMjAiIGZpbGw9IiNhYjlmZjIiLz48L3N2Zz4=';
  const wallet = freeze({
    version: '1.0.0',
    name: 'Phantom',
    icon: PHANTOM_ICON,
    chains: SOLANA_CHAINS,
    features: freeze(features),
    get accounts() { return accounts(); },
  });
  // The event `registerWallet` of @wallet-standard/wallet dispatches.
  class RegisterWalletEvent extends EventC {
    #detail;
    get detail() { return this.#detail; }
    get type() { return 'wallet-standard:register-wallet'; }
    constructor(callback) {
      super('wallet-standard:register-wallet', { bubbles: false, cancelable: false, composed: false });
      this.#detail = callback;
    }
  }

  // Globals are writable, configurable data properties, as `window.ethereum = provider` makes.
  const define = (name, value) => defProp(W, name, { value, writable: true, enumerable: true, configurable: true });
  define('ethereum', ethereum);
  define('solana', solana);
  define('phantom', { solana });
  apply(listen, W, ['eip6963:requestProvider', announce]);
  announce();
  apply(dispatch, W, [new RegisterWalletEvent(({ register }) => register(wallet))]);
  apply(listen, W, ['wallet-standard:app-ready', (e) => { try { e.detail.register(wallet); } catch (err) {} }]);
} catch (e) {} })();
