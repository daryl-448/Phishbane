// Shared by the hook_* fixtures: addresses, calldata, typed data, and a plain EIP-1193 provider.
const A = '0x52908400098527886E0F7030069857D2E4169EE7';
const TOKEN = '0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48';
const NFT = '0xBC4CA0EdA7647A8aB7C2061c2E118A18a936f13D';
const SPENDER = '0x9008D19f58AAbD9eD0D60971565AA8510560ab41';
const OPERATOR = '0x1E0049783F008A0085193E00003D00cd54003c71';
const ROUTER = '0x3fC91A3afd70395Cd496C647d5a6CC9D4B2b7FAD';
const OTHER = '0x8ba1f109551bD432803012645Ac136ddd64DBA72';
const MAX = (1n << 256n) - 1n;
const word = (v) => (typeof v === 'string' ? v.slice(2) : v.toString(16)).toLowerCase().padStart(64, '0');
const calldata = (selector, ...args) => selector + args.map(word).join('');
const approve = (spender, amount) => calldata('0x095ea7b3', spender, amount);
const setApprovalForAll = (operator, approved) => calldata('0xa22cb465', operator, approved ? 1n : 0n);
const DOMAIN = [
  { name: 'name', type: 'string' }, { name: 'version', type: 'string' },
  { name: 'chainId', type: 'uint256' }, { name: 'verifyingContract', type: 'address' },
];
const permit = (spender, value) => ({
  types: {
    EIP712Domain: DOMAIN,
    Permit: [
      { name: 'owner', type: 'address' }, { name: 'spender', type: 'address' }, { name: 'value', type: 'uint256' },
      { name: 'nonce', type: 'uint256' }, { name: 'deadline', type: 'uint256' },
    ],
  },
  primaryType: 'Permit',
  domain: { name: 'USD Coin', version: '2', chainId: 1, verifyingContract: TOKEN },
  message: { owner: A, spender, value: value.toString(), nonce: '0', deadline: '1893456000' },
});
const permitSingle = (spender, amount) => ({
  types: {
    EIP712Domain: DOMAIN.filter((f) => f.name !== 'version'),
    PermitSingle: [
      { name: 'details', type: 'PermitDetails' }, { name: 'spender', type: 'address' }, { name: 'sigDeadline', type: 'uint256' },
    ],
    PermitDetails: [
      { name: 'token', type: 'address' }, { name: 'amount', type: 'uint160' },
      { name: 'expiration', type: 'uint48' }, { name: 'nonce', type: 'uint48' },
    ],
  },
  primaryType: 'PermitSingle',
  domain: { name: 'Permit2', chainId: 137, verifyingContract: '0x000000000022D473030F116dDEE9F6B43aC78BA3' },
  message: { details: { token: TOKEN, amount: amount.toString(), expiration: '1893456000', nonce: '0' }, spender, sigDeadline: '1893456000' },
});
const ANSWERS = {
  eth_chainId: '0x89',
  eth_accounts: [A],
  eth_requestAccounts: [A],
  eth_sendTransaction: '0x' + 'ab'.repeat(32),
  eth_signTypedData_v4: '0x' + 'cd'.repeat(65),
  personal_sign: '0x' + 'ef'.repeat(65),
  wallet_sendCalls: { id: '0x01' },
};
// A wallet's provider as a plain object. enable and sendAsync call request on `this`, as legacy providers do.
const fixtureProvider = () => ({
  isFixture: true,
  request(args) { return Promise.resolve(ANSWERS[args.method]); },
  enable() { return this.request({ method: 'eth_requestAccounts' }); },
  sendAsync(payload, callback) {
    this.request(payload).then((result) => callback(null, { id: payload.id, jsonrpc: '2.0', result }));
  },
});
const finish = (run) => run().then(
  (value) => { document.getElementById('out').textContent = JSON.stringify(value); },
  (error) => { document.getElementById('out').textContent = JSON.stringify({ error: String(error && error.stack || error) }); },
);
