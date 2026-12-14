"""Unit and JS-vs-Python parity tests for Unit 9 (brand-free two-tier text/host + EmbeddingGemma cascade)."""

from __future__ import annotations

import base64
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

import export_extension
from antiphish import u5, u9

ALPHABET = "abcXYZ019 _-./:@%\t\n\u00a0\u3000éßİΣ中文\U0001f600\u200b\ufeff\u0301"


def rand_strings(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 28))) for _ in range(n)]


def eval_js(page, module: str, body: str, arg=None):
    return page.evaluate(f"async (arg) => {{ const m = await import('/src/{module}.js'); {body} }}", arg)


def test_page_context_and_cascade_point_risk():
    long_text = "a" * 999 + "\U0001f600" + "zzz"
    ctx = u9.page_context("Sign in", long_text)
    assert ctx == "Title: Sign in\nText: " + "a" * 999 + "\U0001f600"
    assert u9.host_context(None) == "Website: "
    assert u9.host_context("login.example.com") == "Website: login.example.com"

    t1 = np.array([-2.0, 0.5, 1.2])
    t2 = np.array([9.0, 3.0, -0.5])
    cas = u9.cascade_point_risk(t1, t2, gate=0.0)
    assert np.allclose(cas, [-102.0, 3.0, -0.5])


def test_eg_mlp_matches_pytorch_and_runs_end_to_end():
    rng = np.random.default_rng(7)
    n_uniq, dim = 40, 16
    vecs = u9.normalize_rows(rng.normal(size=(n_uniq, dim)).astype(np.float32))
    n = 120
    p_idx = rng.integers(0, n_uniq, size=n)
    h_idx = rng.integers(0, n_uniq, size=n)
    y = (vecs[p_idx, 0] + vecs[h_idx, 1] > 0).astype(int)

    weights = u9.fit_eg_mlp(vecs, p_idx, h_idx, y, hidden=12, epochs=4, batch=32, seed=0, device="cpu")
    preds = weights.predict_indexed(vecs, p_idx, h_idx, batch=25)
    assert preds.shape == (n,) and np.isfinite(preds).all()

    # Exact parity against a PyTorch forward pass with the same weights
    net = torch.nn.Sequential(
        torch.nn.Linear(dim * 3, 12),
        torch.nn.LayerNorm(12, eps=weights.eps),
        torch.nn.SiLU(),
        torch.nn.Linear(12, 1),
    )
    with torch.no_grad():
        net[0].weight.copy_(torch.from_numpy(weights.w1))
        net[0].bias.copy_(torch.from_numpy(weights.b1))
        net[1].weight.copy_(torch.from_numpy(weights.ln_w))
        net[1].bias.copy_(torch.from_numpy(weights.ln_b))
        net[3].weight.copy_(torch.from_numpy(weights.w2.reshape(1, -1)))
        net[3].bias.copy_(torch.tensor([weights.b2], dtype=torch.float32))
        x = torch.from_numpy(u9.eg_features(vecs[p_idx], vecs[h_idx]))
        want = net(x).squeeze(-1).numpy()
    assert np.allclose(preds, want, atol=1e-5)


def test_word_and_char_wb_ngrams_match_sklearn(ext_page):
    docs = rand_strings(250, 11) + [
        "", "a", "ab", "Sign in to your ACCOUNT", "login-secure.example.co.uk", "  foo   bar\tbaz  ",
        "xn--bcher-kva.de", "\U0001f600test", "a b c d",
    ]
    wv = TfidfVectorizer(ngram_range=(1, 2), lowercase=True).build_analyzer()
    hv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True).build_analyzer()

    got_w = eval_js(ext_page, "hashing", "return arg.map((d) => m.wordNgrams(d, 1, 2));", docs)
    got_h = eval_js(ext_page, "hashing", "return arg.map((d) => m.charWbNgrams(d, 2, 5));", docs)
    for d, gw, gh in zip(docs, got_w, got_h):
        assert gw == wv(d), f"wordNgrams mismatch on {d!r}"
        assert gh == hv(d), f"charWbNgrams mismatch on {d!r}"


def test_tier1_js_matches_python_extractor(ext_page):
    rng = np.random.default_rng(3)
    titles = [
        "Sign in to Bank", "Verify your wallet now", "Welcome to News Daily", "Docs — Reference",
        "Account suspended action required", "Recipe blog", "Free crypto airdrop claim", "Weather report",
    ] * 10
    texts = [
        "Enter your password and email to login to bank account",
        "Connect wallet seed phrase recovery verify urgently",
        "Breaking news politics economy sports today headline",
        "API documentation function reference example code tutorial",
        "Your account is locked click verify credentials immediately",
        "Flour sugar butter bake oven minutes delicious cake",
        "Claim ETH token staking launchpad reward bonus connect",
        "Sunny skies rain tomorrow forecast temperature wind",
    ] * 10
    hosts = [
        "login-bank-verify.tk", "wallet-claim-eth.xyz", "newsdaily.com", "docs.python.org",
        "secure-account-check.top", "recipes.example.net", "sites.google.com", "weather.gov",
    ] * 10
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0] * 10)
    ctxs = [u9.page_context(t, x) for t, x in zip(titles, texts)]

    wv = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=200, lowercase=True).fit(ctxs)
    hv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=200, lowercase=True).fit(hosts)
    W, H = wv.transform(ctxs), hv.transform(hosts)
    from scipy.sparse import hstack
    X = hstack([W, H]).tocsr()
    mw = LogisticRegression(C=10.0, max_iter=1000).fit(W, y)
    mh = LogisticRegression(C=10.0, max_iter=1000).fit(H, y)
    mss = u9.fit_soft_logistic(X, np.clip(y * 0.8 + 0.1, 0.01, 0.99), C=5.0)
    Z_target = rng.normal(size=(len(y), u9.N_SURR)).astype(np.float32)
    surr = Ridge(alpha=5.0, solver="lsqr").fit(X, Z_target)
    extractor = u9.Tier1Extractor(wv, hv, mw, mh, mss, surr)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        spec = export_extension.export_tier1(extractor, out)
        b64 = base64.b64encode((out / "tier1.bin").read_bytes()).decode("ascii")

    # Test on diverse unseen inputs including Unicode, emoji, long text > 1000 code points, and empty host
    test_views = [
        {"title": "Sign in", "text": "Enter password to verify bank account", "host": "login-bank.tk"},
        {"title": "Docs", "text": "a" * 999 + "\U0001f600" + " password verify wallet", "host": "docs.python.org"},
        {"title": "", "text": "", "host": ""},
        {"title": "Claim ETH", "text": "Connect wallet reward", "host": "sites.google.com"},
    ]
    py_out = extractor.transform_texts(
        [u9.page_context(v["title"], v["text"]) for v in test_views],
        [v["host"] for v in test_views],
    )
    js_out = eval_js(
        ext_page,
        "tier1",
        """
        const raw = Uint8Array.from(atob(arg.b64), (c) => c.charCodeAt(0));
        const t1 = new m.Tier1(arg.spec, raw.buffer);
        return arg.views.map((v) => t1.features(v));
        """,
        {"spec": spec, "b64": b64, "views": test_views},
    )
    for i, js_row in enumerate(js_out):
        for col in u9.TIER1_FEATURE_COLS:
            assert js_row[col] == pytest.approx(py_out[col][i], abs=1e-5), (i, col, js_row[col], py_out[col][i])


def test_eg_mlp_js_matches_python(ext_page):
    rng = np.random.default_rng(42)
    dim, hidden = 32, 16
    w = u9.EgMlpWeights(
        w1=rng.normal(scale=0.1, size=(hidden, dim * 3)).astype(np.float32),
        b1=rng.normal(scale=0.1, size=(hidden,)).astype(np.float32),
        ln_w=rng.uniform(0.5, 1.5, size=(hidden,)).astype(np.float32),
        ln_b=rng.normal(scale=0.1, size=(hidden,)).astype(np.float32),
        w2=rng.normal(scale=0.2, size=(hidden,)).astype(np.float32),
        b2=float(rng.normal()),
    )
    xp = rng.normal(size=(8, dim)).astype(np.float32) * 50.0  # unnormalized on purpose
    xh = rng.normal(size=(8, dim)).astype(np.float32) * 10.0
    py_scores = w.predict_features(u9.eg_features(xp, xh))

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        spec = export_extension.export_eg_mlp(w, out)
        b64 = base64.b64encode((out / "eg_mlp.bin").read_bytes()).decode("ascii")

    js_scores = eval_js(
        ext_page,
        "embedder",
        """
        const raw = Uint8Array.from(atob(arg.b64), (c) => c.charCodeAt(0));
        const mlp = new m.EgMlp(arg.spec, raw.buffer);
        return arg.pairs.map(([p, h]) => mlp.score(p, h));
        """,
        {"spec": spec, "b64": b64, "pairs": [[p.tolist(), h.tolist()] for p, h in zip(xp, xh)]},
    )
    assert np.allclose(js_scores, py_scores, atol=1e-5)


def test_scorer_cascade_gating_and_fallback(ext_page):
    """Verify Scorer skips Tier 2 below gateThreshold, invokes lazily above gateThreshold, and falls back without embedder."""
    res = ext_page.evaluate("""async () => {
      const { Scorer, CASCADE_OFFSET } = await import('/src/scorer.js');
      const { loadSuffixes } = await import('/src/domains.js');
      loadSuffixes({ public: ['com'], private: [] });
      const stage1 = { score: () => 0.25 };
      const tier1 = { features: () => ({ pruned_w: 0.1 }) };
      const makeTrees = (val, gate, thresh) => ({
        spec: { gate_threshold: gate },
        columns: ['url_html', 'pruned_w'],
        thresholds: { '0.001': { threshold: thresh } },
        scoreNamed: () => val,
      });
      let factoryCalls = 0;
      let embedCalls = 0;
      const factory = async () => {
        factoryCalls++;
        return {
          embedPage: async () => { embedCalls++; return new Float32Array([1, 0]); },
          embedHost: async () => { embedCalls++; return new Float32Array([0, 1]); },
        };
      };
      const egMlp = { score: () => 2.5 };
      const rec = { task: { url: 'https://example.com/' }, events: [], requests: [] };

      // Case 1: below gate (tier1 = -1.0 <= gate 0.0) -> factory NOT called, cascade risk = -1 - 0 - 100 = -101
      const sBelow = new Scorer(stage1, tier1, makeTrees(-1.0, 0.0, 1.5), makeTrees(5.0, 0.0, 2.0), egMlp, factory);
      const rBelow = await sBelow.score('https://example.com/', '<html><body>hi</body></html>', rec);

      // Case 2: above gate (tier1 = 0.8 > gate 0.0) -> factory called once, tier2 returned
      const sAbove = new Scorer(stage1, tier1, makeTrees(0.8, 0.0, 1.5), makeTrees(3.2, 0.0, 2.0), egMlp, factory);
      const rAbove = await sAbove.score('https://example.com/', '<html><body>hi</body></html>', rec);

      // Case 3: no embedder (null) -> Tier 1 fallback uses tier1's own threshold (1.5)
      const sNoGpu = new Scorer(stage1, tier1, makeTrees(1.8, 0.0, 1.5), makeTrees(3.2, 0.0, 2.0), egMlp, null);
      const rNoGpu = await sNoGpu.score('https://example.com/', '<html><body>hi</body></html>', rec);

      return { factoryCalls, embedCalls, rBelow, rAbove, rNoGpu, CASCADE_OFFSET };
    }""")
    assert res["factoryCalls"] == 1
    assert res["embedCalls"] == 2
    assert res["rBelow"]["invoked"] is False
    assert res["rBelow"]["tier"] == 1
    assert res["rBelow"]["risk"] == pytest.approx(-1.0 - 0.0 - res["CASCADE_OFFSET"])
    assert res["rAbove"]["invoked"] is True
    assert res["rAbove"]["tier"] == 2
    assert res["rAbove"]["risk"] == pytest.approx(3.2)
    assert res["rAbove"]["threshold"] == pytest.approx(2.0)
    assert res["rNoGpu"]["embedder"] is False
    assert res["rNoGpu"]["risk"] == pytest.approx(1.8)
    assert res["rNoGpu"]["threshold"] == pytest.approx(1.5)


def test_fit_tier1_oof_and_cascade_model_smoke():
    """Smoke test full fit_tier1_oof_and_full -> oof_tree_scores -> CascadeModel.capture_risks."""
    rng = np.random.default_rng(0)
    n_caps = 40
    rows = []
    for i in range(n_caps):
        y = i % 2
        tid = f"t{i:03d}"
        for pt in ("loaded", "last"):
            row = {
                "task_id": tid,
                "point": pt,
                "y": y,
                "title": f"Verify wallet login {i}" if y else f"Regular docs site {i}",
                "text": f"Enter password seed phrase urgently page {i}" if y else f"Documentation tutorial reference guide {i}",
                "host": f"phish-{i}.tk" if y else f"site-{i}.com",
                "url_html": float(1.5 if y else -1.5) + float(rng.normal(scale=0.3)),
                **{c: 0.0 for c in u5.EVENTS},
            }
            rows.append(row)
    df = pl.DataFrame(rows)
    keys, vecs = [], []
    key_to_idx = {}
    for t, x, h in df.select("title", "text", "host").iter_rows():
        for s in (u9.page_context(t, x), u9.host_context(h)):
            k = u9.string_digest(s)
            if k not in key_to_idx:
                key_to_idx[k] = len(keys)
                keys.append(k)
                base = 1.0 if ("Verify" in s or ".tk" in s) else -1.0
                v = np.full(16, base, dtype=np.float32) + rng.normal(scale=0.5, size=16).astype(np.float32)
                vecs.append(v)
    vecs = u9.normalize_rows(np.stack(vecs))
    p_idx = np.array([key_to_idx[u9.string_digest(u9.page_context(t, x))] for t, x in df.select("title", "text").iter_rows()])
    h_idx = np.array([key_to_idx[u9.string_digest(u9.host_context(h))] for h in df["host"].to_list()])
    groups = np.array([int(tid[1:]) for tid in df["task_id"].to_list()])
    folds = u9.make_group_folds(groups, n_splits=5, seed=0)

    ext, oof_cols, mlp_oof = u9.fit_tier1_oof_and_full(df, vecs, p_idx, h_idx, folds)
    assert set(oof_cols) == set(u9.TIER1_FEATURE_COLS)
    assert mlp_oof.shape == (df.height,)

    mlp = u9.fit_eg_mlp(vecs, p_idx, h_idx, df["y"].to_numpy(), hidden=8, epochs=2, batch=16, seed=0, device="cpu")
    df_oof = df.with_columns(eg_mlp=pl.Series(mlp_oof), **{k: pl.Series(v) for k, v in oof_cols.items()})
    _, t1_trees = u9.oof_tree_scores(df_oof, u9.TIER1_TREE_COLS, folds)
    _, t2_trees = u9.oof_tree_scores(df_oof, u9.TIER2_TREE_COLS, folds)

    model = u9.CascadeModel(
        stage1_run=u9.STAGE1_RUN,
        tier1_extractor=ext,
        eg_mlp=mlp,
        tier1_trees=t1_trees,
        tier2_trees=t2_trees,
        tier1_columns=list(u9.TIER1_TREE_COLS),
        tier2_columns=list(u9.TIER2_TREE_COLS),
        gate_threshold=0.0,
        tier1_thresholds={"0.001": {"threshold": 1.0, "fpr": 0.0, "benign_above": 0}},
        cascade_thresholds={"0.001": {"threshold": 1.0, "fpr": 0.0, "benign_above": 0}},
    )
    risks = model.capture_risks(df, vecs=vecs, key_to_idx=key_to_idx)
    assert risks.height == n_caps
    assert {"task_id", "tier1", "tier2", "cascade", "invoked"} <= set(risks.columns)


def test_trees_infinity_threshold_in_js(ext_page):
    """Verify JS Trees handles sklearn's +inf split threshold (finite vs missing) encoded as 'Infinity'."""
    spec = {
        "columns": ["a"],
        "baseline": 0.0,
        "thresholds": {},
        "trees": [{
            "feature": [0, 0, 0],
            "threshold": ["Infinity", 0.0, 0.0],
            "missing_left": [0, 0, 0],
            "left": [1, 0, 0],
            "right": [2, 0, 0],
            "leaf": [0, 1, 1],
            "value": [0.0, -1.5, 2.5],
        }],
    }
    got = eval_js(
        ext_page,
        "trees",
        "const t = new m.Trees(arg.spec); return [t.score([0]), t.score([1e9]), t.score([NaN])];",
        {"spec": spec},
    )
    assert got == [-1.5, -1.5, 2.5]
