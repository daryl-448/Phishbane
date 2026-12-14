"""Unit 9: brand-free two-tier text/host + EmbeddingGemma selective cascade (docs/PLAN.md, U9).

Architecture:
- Drops the brand block (6 BRAND columns, brands matcher, and DecisionMaker verifier).
- Tier 1 (CPU, 100% of decision points, <2 ms, also the fallback when WebGPU is unavailable):
    Compact pruned-vocab TF-IDF (25k word (1,2)-grams of page context + 15k host char_wb (2,5)-grams, sublinear TF,
    L2-normalized per block) producing:
      * `pruned_w`: word-only LogisticRegression head
      * `pruned_h`: host-only LogisticRegression head
      * `pruned_ss`: joint [W, H] soft-label LogisticRegression distilled offline from the EmbeddingGemma teacher
      * `pruned_s0..pruned_s15`: 16 unsupervised EmbeddingGemma PCA surrogate axes (8 page + 8 host) via Ridge
    fed with `url_html` (stage 1) and the 46 `u5.EVENTS` columns into Tier 1 HistGradientBoostingClassifier.
- Tier 2 (WebGPU via @litert-lm/core EmbeddingEngine, invoked only when Tier 1 score > gate_threshold, ~5% of benign):
    2-pass EmbeddingGemma vectors `xp` (page context) and `xh` (host context), unit-L2-normalized, combined as
    `[xp, xh, xp * xh * 28.0] * 10.0` (2,304 dims) -> compact 2-layer MLP (`Linear(2304, 128) -> LayerNorm -> SiLU ->
    Linear(128, 1)`) -> scalar `eg_mlp`, fed beside all Tier 1 features into Tier 2 HistGradientBoostingClassifier.
- Point-level cascade risk:
    `cascade(t1, t2, gate) = t2 if t1 > gate else (t1 - gate - 100.0)`
    A capture's risk is the max over its decision points (`loaded`, `last`), matching the extension's live maxRisk().
"""

from __future__ import annotations

import gc
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

from antiphish import u5

STAGE1_RUN = "url_html"
TEXT_CHARS = 1000
EMBED_PREFIX = "task: classification | query: "

WORD_MAX_FEATURES = 25_000
WORD_MIN_DF = 3
WORD_NGRAM_RANGE = (1, 2)

HOST_MAX_FEATURES = 15_000
HOST_MIN_DF = 2
HOST_NGRAM_RANGE = (2, 5)

N_SURR_PAGE = 8
N_SURR_HOST = 8
N_SURR = N_SURR_PAGE + N_SURR_HOST

TIER1_FEATURE_COLS = ["pruned_w", "pruned_h", "pruned_ss", *(f"pruned_s{i}" for i in range(N_SURR))]
TIER1_TREE_COLS = [STAGE1_RUN, *TIER1_FEATURE_COLS, *u5.EVENTS]
TIER2_TREE_COLS = [STAGE1_RUN, *TIER1_FEATURE_COLS, "eg_mlp", *u5.EVENTS]

CW = 100.0
CH = 10.0
CX = 10.0
CEG = 0.1
SURR_ALPHA = 5.0
SOFT_ALPHA = 0.5  # blend weight on OOF EmbeddingGemma teacher for labeled rows

MLP_HIDDEN = 128
MLP_DROPOUT = 0.4
MLP_WD = 1e-2
MLP_EPOCHS = 14
MLP_BATCH = 512
MLP_LR = 2e-3
MLP_EPS = 1e-5
MLP_SCALE = 10.0
MLP_PROD_SCALE = 28.0

GATE_FPR = 0.05
CASCADE_OFFSET = 100.0

TREE_PARAMS = dict(
    max_iter=400,
    learning_rate=0.05,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=0,
)


def page_context(title: str | None, text: str | None) -> str:
    return f"Title: {title or ''}\nText: {(text or '')[:TEXT_CHARS]}"


def host_context(host: str | None) -> str:
    return f"Website: {host or ''}"


def string_digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, np.float32(1e-12))


def eg_features(xp: np.ndarray, xh: np.ndarray, *, scale: float = MLP_SCALE, prod_scale: float = MLP_PROD_SCALE) -> np.ndarray:
    """2,304-dim interaction vector [xp, xh, xp * xh * prod_scale] * scale for unit-normalized 768-d vectors."""
    xp32 = normalize_rows(xp)
    xh32 = normalize_rows(xh)
    return np.concatenate([xp32, xh32, xp32 * xh32 * np.float32(prod_scale)], axis=-1) * np.float32(scale)


def cascade_point_risk(tier1: np.ndarray, tier2: np.ndarray, gate: float) -> np.ndarray:
    """Point-level selective cascade: invoke tier2 only where tier1 > gate."""
    t1 = np.asarray(tier1, dtype=np.float64)
    t2 = np.asarray(tier2, dtype=np.float64)
    return np.where(t1 > gate, t2, t1 - gate - CASCADE_OFFSET)


def make_group_folds(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Deterministic group folds over group labels."""
    order = np.random.default_rng(seed).permutation(len(groups))
    folds = np.empty(len(groups), dtype=np.int32)
    for f, (_, te) in enumerate(GroupKFold(n_splits).split(order, groups=groups[order])):
        folds[order[te]] = f
    return folds


def fit_soft_logistic(
    X: csr_matrix,
    y_soft: np.ndarray,
    C: float = CX,
    sample_weight: np.ndarray | None = None,
) -> LogisticRegression:
    """L2-regularized binary cross-entropy to continuous soft targets y_soft in (0, 1)."""
    w = np.ones(len(y_soft), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    ys = np.clip(np.asarray(y_soft, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    X2 = vstack([X, X]).tocsr()
    y2 = np.concatenate([np.ones(len(ys), dtype=np.int8), np.zeros(len(ys), dtype=np.int8)])
    w2 = np.concatenate([w * ys, w * (1.0 - ys)])
    return LogisticRegression(C=C, max_iter=3000).fit(X2, y2, sample_weight=w2)


def load_embeddings(emb_dir: Path) -> tuple[dict[str, int], np.ndarray]:
    """Load unit-L2-normalized float32 embeddings table and digest->row index map."""
    keys = (emb_dir / "keys.txt").read_text().split()
    vecs = np.load(emb_dir / "vecs.npy").astype(np.float32, copy=False)
    # Check if already unit-normalized (avoid copying 600 MB if already unit norm)
    sample_norms = np.linalg.norm(vecs[: min(256, len(vecs))], axis=1)
    if len(sample_norms) and not np.allclose(sample_norms, 1.0, atol=1e-3):
        vecs = normalize_rows(vecs)
    return {k: i for i, k in enumerate(keys)}, vecs


@dataclass
class EgMlpWeights:
    """Plain-NumPy weights for the compact 2-layer EmbeddingGemma MLP (no PyTorch needed at inference/export)."""

    w1: np.ndarray  # (hidden, 2304) float32
    b1: np.ndarray  # (hidden,) float32
    ln_w: np.ndarray  # (hidden,) float32
    ln_b: np.ndarray  # (hidden,) float32
    w2: np.ndarray  # (hidden,) float32
    b2: float
    eps: float = MLP_EPS
    scale: float = MLP_SCALE
    prod_scale: float = MLP_PROD_SCALE

    def predict_features(self, x: np.ndarray, batch: int = 4096) -> np.ndarray:
        """Decision logits for pre-built (N, 2304) float32 features."""
        n = len(x)
        out = np.empty(n, dtype=np.float64)
        for s in range(0, n, batch):
            xb = np.asarray(x[s : s + batch], dtype=np.float32)
            h = xb @ self.w1.T + self.b1
            mean = h.mean(axis=1, keepdims=True)
            var = ((h - mean) ** 2).mean(axis=1, keepdims=True)
            h = (h - mean) / np.sqrt(var + np.float32(self.eps))
            h = h * self.ln_w + self.ln_b
            # SiLU: h * sigmoid(h)
            h = h / (np.float32(1.0) + np.exp(-np.clip(h, -40.0, 40.0)))
            out[s : s + batch] = (h @ self.w2 + np.float32(self.b2)).astype(np.float64)
        return out

    def predict_indexed(self, vecs: np.ndarray, page_idx: np.ndarray, host_idx: np.ndarray, batch: int = 4096) -> np.ndarray:
        """Decision logits from indexed rows into a unit-norm embedding matrix without materializing (N, 2304)."""
        n = len(page_idx)
        out = np.empty(n, dtype=np.float64)
        for s in range(0, n, batch):
            e = min(s + batch, n)
            xb = eg_features(vecs[page_idx[s:e]], vecs[host_idx[s:e]], scale=self.scale, prod_scale=self.prod_scale)
            out[s:e] = self.predict_features(xb, batch=batch)
        return out


def fit_eg_mlp(
    vecs: np.ndarray,
    page_idx: np.ndarray,
    host_idx: np.ndarray,
    y: np.ndarray,
    *,
    hidden: int = MLP_HIDDEN,
    dropout: float = MLP_DROPOUT,
    wd: float = MLP_WD,
    epochs: int = MLP_EPOCHS,
    batch: int = MLP_BATCH,
    lr: float = MLP_LR,
    seed: int = 0,
    device: str | None = None,
) -> EgMlpWeights:
    """Train the 2-layer MLP on indexed EmbeddingGemma pairs without materializing the full (N, 2304) array."""
    import torch
    import torch.nn as nn

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    dim = vecs.shape[1] * 3
    net = nn.Sequential(
        nn.Linear(dim, hidden),
        nn.LayerNorm(hidden, eps=MLP_EPS),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    y32 = np.asarray(y, dtype=np.float32)
    p_idx = np.asarray(page_idx, dtype=np.int64)
    h_idx = np.asarray(host_idx, dtype=np.int64)
    n = len(y32)

    net.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            b = perm[s : s + batch]
            xb = eg_features(vecs[p_idx[b]], vecs[h_idx[b]])
            xt = torch.from_numpy(xb).to(device, non_blocking=True)
            yt = torch.from_numpy(y32[b]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = net(xt).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, yt)
            loss.backward()
            opt.step()
        sched.step()

    net.eval()
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    weights = EgMlpWeights(
        w1=sd["0.weight"],
        b1=sd["0.bias"],
        ln_w=sd["1.weight"],
        ln_b=sd["1.bias"],
        w2=sd["4.weight"].ravel(),
        b2=float(sd["4.bias"].ravel()[0]),
    )
    del net, opt, sched
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return weights


def fit_eg_linear_teacher(
    vecs: np.ndarray,
    page_idx: np.ndarray,
    host_idx: np.ndarray,
    y: np.ndarray,
    *,
    C: float = CEG,
    max_rows: int = 120_000,
    seed: int = 0,
) -> LogisticRegression:
    """Fit a linear EmbeddingGemma teacher on [xp, xh, xp*xh*28]*10 (subsampling negatives if needed for RAM)."""
    n = len(y)
    if n > max_rows:
        rng = np.random.default_rng(seed)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        keep_neg = rng.choice(neg, size=min(len(neg), max(max_rows - len(pos), 1)), replace=False)
        sel = np.sort(np.concatenate([pos, keep_neg]))
        sw = np.ones(len(sel), dtype=np.float64)
        # Re-weight subsampled negatives to preserve exact class prior
        sw[y[sel] == 0] = len(neg) / len(keep_neg)
        X = eg_features(vecs[page_idx[sel]], vecs[host_idx[sel]])
        model = LogisticRegression(C=C, max_iter=3000).fit(X, y[sel], sample_weight=sw)
        del X
        gc.collect()
        return model
    X = eg_features(vecs[page_idx], vecs[host_idx])
    model = LogisticRegression(C=C, max_iter=3000).fit(X, y)
    del X
    gc.collect()
    return model


def predict_eg_linear(model: LogisticRegression, vecs: np.ndarray, page_idx: np.ndarray, host_idx: np.ndarray, batch: int = 8192) -> np.ndarray:
    n = len(page_idx)
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        xb = eg_features(vecs[page_idx[s:e]], vecs[host_idx[s:e]])
        out[s:e] = model.decision_function(xb)
    return out


@dataclass
class Tier1Extractor:
    """Compact JS-exportable Tier 1 lexical + offline-distilled EmbeddingGemma feature extractor."""

    word_vec: TfidfVectorizer
    host_vec: TfidfVectorizer
    w_head: LogisticRegression
    h_head: LogisticRegression
    ss_head: LogisticRegression
    surr: Ridge

    def transform_texts(self, ctxs: list[str], hosts: list[str]) -> dict[str, np.ndarray]:
        W = self.word_vec.transform(ctxs)
        H = self.host_vec.transform(hosts)
        X = hstack([W, H]).tocsr()
        out = {
            "pruned_w": self.w_head.decision_function(W).astype(np.float64),
            "pruned_h": self.h_head.decision_function(H).astype(np.float64),
            "pruned_ss": self.ss_head.decision_function(X).astype(np.float64),
        }
        Z = self.surr.predict(X)
        for j in range(N_SURR):
            out[f"pruned_s{j}"] = Z[:, j].astype(np.float64)
        return out

    def transform_df(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        ctxs = [page_context(t, x) for t, x in df.select("title", "text").iter_rows()]
        hosts = [h or "" for h in df["host"].to_list()]
        return self.transform_texts(ctxs, hosts)


def fit_tier1_oof_and_full(
    df: pl.DataFrame,
    vecs: np.ndarray,
    page_idx: np.ndarray,
    host_idx: np.ndarray,
    folds: np.ndarray,
    *,
    aux_df: pl.DataFrame | None = None,
    aux_page_idx: np.ndarray | None = None,
    aux_host_idx: np.ndarray | None = None,
    soft_alpha: float = SOFT_ALPHA,
) -> tuple[Tier1Extractor, dict[str, np.ndarray], np.ndarray]:
    """Fit Tier1Extractor (word/host TF-IDF + w_head, h_head, ss_head, surr_eg_16).

    Returns (full_extractor, oof_tier1_cols, oof_eg_mlp_logits).
    Strictly group-OOF for w_head, h_head, ss_head, and eg_mlp on df; unsupervised PCA+Ridge surrogate fits on
    unique embeddings + sparse matrices of df (+ aux_df if supplied).
    """
    from scipy.special import expit

    ctxs = [page_context(t, x) for t, x in df.select("title", "text").iter_rows()]
    hosts = [h or "" for h in df["host"].to_list()]
    y = df["y"].to_numpy()
    n = len(y)

    wv = TfidfVectorizer(
        sublinear_tf=True, min_df=WORD_MIN_DF, ngram_range=WORD_NGRAM_RANGE, max_features=WORD_MAX_FEATURES, lowercase=True
    ).fit(ctxs)
    hv = TfidfVectorizer(
        analyzer="char_wb", ngram_range=HOST_NGRAM_RANGE, sublinear_tf=True, min_df=HOST_MIN_DF, max_features=HOST_MAX_FEATURES, lowercase=True
    ).fit(hosts)

    W = wv.transform(ctxs)
    H = hv.transform(hosts)
    X = hstack([W, H]).tocsr()

    X_aux = None
    if aux_df is not None and aux_df.height > 0:
        aux_ctxs = [page_context(t, x) for t, x in aux_df.select("title", "text").iter_rows()]
        aux_hosts = [h or "" for h in aux_df["host"].to_list()]
        X_aux = hstack([wv.transform(aux_ctxs), hv.transform(aux_hosts)]).tocsr()

    n_folds = int(folds.max()) + 1
    w_oof = np.zeros(n, dtype=np.float64)
    h_oof = np.zeros(n, dtype=np.float64)
    ss_oof = np.zeros(n, dtype=np.float64)
    mlp_oof = np.zeros(n, dtype=np.float64)
    teacher_oof = np.zeros(n, dtype=np.float64)

    for f in range(n_folds):
        fm, qm = folds != f, folds == f
        w_oof[qm] = LogisticRegression(C=CW, max_iter=3000).fit(W[fm], y[fm]).decision_function(W[qm])
        h_oof[qm] = LogisticRegression(C=CH, max_iter=3000).fit(H[fm], y[fm]).decision_function(H[qm])

        # Fold EG MLP (used both as Tier 2 OOF feature and as smooth teacher for soft distillation)
        mlp_f = fit_eg_mlp(vecs, page_idx[fm], host_idx[fm], y[fm], seed=f)
        mlp_oof[qm] = mlp_f.predict_indexed(vecs, page_idx[qm], host_idx[qm])

        # Soft-label teacher: blend true label with fold-OOF EG MLP? Wait: for fm rows, we need teacher probs on fm
        # without overfitting fm, so we also fit a linear EG teacher on fm for aux + holdout, and record mlp_oof for
        # second-pass soft target or use linear EG teacher on aux.
        if X_aux is not None:
            p_aux = expit(mlp_f.predict_indexed(vecs, aux_page_idx, aux_host_idx))
            ss_oof[qm] = fit_soft_logistic(
                vstack([X[fm], X_aux]).tocsr(), np.concatenate([y[fm].astype(np.float64), p_aux]), C=CX
            ).decision_function(X[qm])
        else:
            # Keep teacher logits strictly OOF on train via nested fold-out linear EG teacher?
            # Even cleaner: we already have mlp_oof across all folds once this loop finishes!
            # We compute ss_oof in a clean pass right after the loop using out-of-fold teacher_oof!
            teacher_oof[qm] = mlp_oof[qm]
        gc.collect()

    if X_aux is None:
        # Strictly out-of-fold soft target: each row's soft target uses its own OOF EG MLP prediction (never trained on its group!)
        p_eg_oof = expit(teacher_oof)
        y_soft_all = (1.0 - soft_alpha) * y.astype(np.float64) + soft_alpha * p_eg_oof
        for f in range(n_folds):
            fm, qm = folds != f, folds == f
            ss_oof[qm] = fit_soft_logistic(X[fm], y_soft_all[fm], C=CX).decision_function(X[qm])
        mss = fit_soft_logistic(X, y_soft_all, C=CX)
    else:
        mlp_full_for_aux = fit_eg_mlp(vecs, page_idx, host_idx, y, seed=0)
        p_aux_full = expit(mlp_full_for_aux.predict_indexed(vecs, aux_page_idx, aux_host_idx))
        mss = fit_soft_logistic(vstack([X, X_aux]).tocsr(), np.concatenate([y.astype(np.float64), p_aux_full]), C=CX)
        del mlp_full_for_aux

    mw = LogisticRegression(C=CW, max_iter=3000).fit(W, y)
    mh = LogisticRegression(C=CH, max_iter=3000).fit(H, y)

    # Unsupervised 16-axis EmbeddingGemma PCA surrogate (8 page + 8 host), fitted on unique embeddings for lean RAM
    uniq_p = np.unique(np.concatenate([page_idx, aux_page_idx]) if aux_page_idx is not None else page_idx)
    uniq_h = np.unique(np.concatenate([host_idx, aux_host_idx]) if aux_host_idx is not None else host_idx)
    pca_p = PCA(n_components=N_SURR_PAGE, random_state=0).fit(vecs[uniq_p])
    pca_h = PCA(n_components=N_SURR_HOST, random_state=0).fit(vecs[uniq_h])

    # Project rows in chunks to keep peak RAM tiny
    def project_pca(p_i: np.ndarray, h_i: np.ndarray, chunk: int = 32_768) -> np.ndarray:
        z = np.empty((len(p_i), N_SURR), dtype=np.float32)
        for s in range(0, len(p_i), chunk):
            e = min(s + chunk, len(p_i))
            z[s:e, :N_SURR_PAGE] = pca_p.transform(vecs[p_i[s:e]])
            z[s:e, N_SURR_PAGE:] = pca_h.transform(vecs[h_i[s:e]])
        return z

    if X_aux is not None:
        X_surr = vstack([X, X_aux]).tocsr()
        Z_surr = project_pca(np.concatenate([page_idx, aux_page_idx]), np.concatenate([host_idx, aux_host_idx]))
    else:
        X_surr = X
        Z_surr = project_pca(page_idx, host_idx)

    surr = Ridge(alpha=SURR_ALPHA, solver="lsqr", max_iter=300).fit(X_surr, Z_surr)
    Z_tr = surr.predict(X)
    del X_surr, Z_surr
    gc.collect()

    oof_cols = {"pruned_w": w_oof, "pruned_h": h_oof, "pruned_ss": ss_oof}
    for j in range(N_SURR):
        oof_cols[f"pruned_s{j}"] = Z_tr[:, j].astype(np.float64)

    extractor = Tier1Extractor(word_vec=wv, host_vec=hv, w_head=mw, h_head=mh, ss_head=mss, surr=surr)
    return extractor, oof_cols, mlp_oof


def fit_trees(df: pl.DataFrame, cols: list[str]) -> HistGradientBoostingClassifier:
    X = u5._matrix(df, cols)
    y = df["y"].to_numpy()
    return HistGradientBoostingClassifier(**TREE_PARAMS).fit(X, y)


def oof_tree_scores(df: pl.DataFrame, cols: list[str], folds: np.ndarray) -> tuple[np.ndarray, HistGradientBoostingClassifier]:
    X = u5._matrix(df, cols)
    y = df["y"].to_numpy()
    n_folds = int(folds.max()) + 1
    oof = np.zeros(len(y), dtype=np.float64)
    for f in range(n_folds):
        fm, qm = folds != f, folds == f
        m = HistGradientBoostingClassifier(**TREE_PARAMS).fit(X[fm], y[fm])
        oof[qm] = m.decision_function(X[qm])
    full = HistGradientBoostingClassifier(**TREE_PARAMS).fit(X, y)
    return oof, full


@dataclass
class CascadeModel:
    """Complete Unit 9 two-tier model: Tier 1 (CPU lexical + distilled EG) + 5%-gated Tier 2 (EG MLP)."""

    stage1_run: str
    tier1_extractor: Tier1Extractor
    eg_mlp: EgMlpWeights
    tier1_trees: HistGradientBoostingClassifier
    tier2_trees: HistGradientBoostingClassifier
    tier1_columns: list[str]
    tier2_columns: list[str]
    gate_threshold: float
    tier1_thresholds: dict[str, dict]
    cascade_thresholds: dict[str, dict]

    def score_points(
        self,
        points: pl.DataFrame,
        vecs: np.ndarray | None = None,
        key_to_idx: dict[str, int] | None = None,
    ) -> pl.DataFrame:
        """Score a point table (`loaded` and `last`). Returns task_id, point, tier1, tier2, cascade, invoked."""
        at = points.filter(pl.col("point").is_in(["loaded", "last"]))
        t1_cols = self.tier1_extractor.transform_df(at)
        at_t1 = at.with_columns(**{k: pl.Series(v) for k, v in t1_cols.items()})
        s_t1 = self.tier1_trees.decision_function(u5._matrix(at_t1, self.tier1_columns))
        invoked = s_t1 > self.gate_threshold

        if vecs is not None and key_to_idx is not None:
            p_idx = np.array([key_to_idx[string_digest(page_context(t, x))] for t, x in at.select("title", "text").iter_rows()], dtype=np.int64)
            h_idx = np.array([key_to_idx[string_digest(host_context(h))] for h in at["host"].to_list()], dtype=np.int64)
            eg_logits = self.eg_mlp.predict_indexed(vecs, p_idx, h_idx)
            at_t2 = at_t1.with_columns(eg_mlp=pl.Series(eg_logits))
            s_t2 = self.tier2_trees.decision_function(u5._matrix(at_t2, self.tier2_columns))
            s_cas = cascade_point_risk(s_t1, s_t2, self.gate_threshold)
        else:
            s_t2 = np.full(len(s_t1), np.nan, dtype=np.float64)
            s_cas = s_t1.copy()

        return pl.DataFrame({
            "task_id": at["task_id"],
            "point": at["point"],
            "tier1": s_t1,
            "tier2": s_t2,
            "cascade": s_cas,
            "invoked": invoked,
        })

    def capture_risks(
        self,
        points: pl.DataFrame,
        vecs: np.ndarray | None = None,
        key_to_idx: dict[str, int] | None = None,
    ) -> pl.DataFrame:
        """Per-capture max risks: task_id, tier1, tier2, cascade, invoked."""
        pt = self.score_points(points, vecs=vecs, key_to_idx=key_to_idx)
        return pt.group_by("task_id", maintain_order=True).agg(
            pl.col("tier1").max(),
            pl.col("tier2").max(),
            pl.col("cascade").max(),
            pl.col("invoked").any(),
        )
