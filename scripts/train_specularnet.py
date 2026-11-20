"""Score val and test with SpecularNet and write runs/<run>/scores-{val,test}.parquet and train.json.

--released scores with the released with-domain checkpoint and upstream's tau, zero-shot (runs/specularnet_zs).
Otherwise the model is retrained from scratch on the loaded train rows minus val with upstream's recipe
(train_with_domain.py): batch 8, Adam at lr 1e-3, CosineAnnealingWarmRestarts stepped once per epoch, at most 20
epochs, early stopping on val loss with patience 3, and the best epoch kept. tau is the val error quantile at the val
benign fraction, as upstream picks it, and beta is 1 (runs/specularnet).

A page whose domain has no character with a Word2Vec vector cannot run and scores -0.5, a P(benign) of 0.5. A batch that runs out of GPU
memory is retried one graph at a time, and a graph that still does not fit runs on the CPU. A training batch that
runs out of GPU memory is skipped and counted.
"""

import argparse
import json
import math
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch_geometric.data import Batch

from antiphish.domgraph import SCHEMA
from antiphish.specularnet import BETA, TAU_RELEASED, SpecularNet, Vocab, load_released, phish_score, to_data
from antiphish.splits import split_val

ROOT = Path(__file__).resolve().parent.parent
GRAPHS = ROOT / "data" / "graphs"
FEATURES = ROOT / "data" / "features"
SPECULARNET = ROOT / "data" / "specularnet"
RUNS = ROOT / "runs"
BENCHMARK = ROOT / "data" / "raw" / "benchmark"
SEED = 2025
BATCH = 8
LR = 1e-3
MAX_EPOCHS = 20
PATIENCE = 3
SCORE_GRAPHS, SCORE_NODES = 64, 250_000  # inference batch limits; the batch can change only which tied nodes TopK keeps


class GraphRows:
    """Random access to the DomGraph rows of a table, without copying its list columns out of Arrow."""

    def __init__(self, table: pa.Table):
        self.sha256 = table["sha256"].to_pylist()
        self.y = table["y"].to_numpy()
        self.domain = table["domain"].to_pylist()
        self.chunks = [
            (tokens.offsets.to_numpy(), tokens.values.to_numpy(), parents.values.to_numpy())
            for tokens, parents in zip(table["tokens"].chunks, table["parents"].chunks)
        ]
        self.starts = np.cumsum([0] + [len(c) for c in table["tokens"].chunks])

    def __len__(self) -> int:
        return len(self.sha256)

    def __getitem__(self, i: int) -> dict:
        c = int(np.searchsorted(self.starts, i, side="right")) - 1
        offsets, tokens, parents = self.chunks[c]
        lo, hi = offsets[i - self.starts[c]], offsets[i - self.starts[c] + 1]
        return {"y": self.y[i], "domain": self.domain[i], "tokens": tokens[lo:hi], "parents": parents[lo:hi]}


def read_graphs(paths: list[Path], keep=None) -> pa.Table:
    tables = []
    for path in paths:
        t = pq.read_table(path)
        tables.append(t if keep is None else t.filter(pc.is_in(t["sha256"], keep)))
    return pa.concat_tables(tables)


def batches(rows: GraphRows, order, vocab: Vocab, max_graphs: int, max_nodes: int):
    """(indices, Batch) over the rows that can run, packed up to max_graphs graphs and max_nodes nodes."""
    idx, datas, nodes = [], [], 0
    for i in order:
        data = to_data(rows[i], vocab)
        if data is None:
            continue
        if datas and (len(datas) == max_graphs or nodes + data.num_nodes > max_nodes):
            yield idx, Batch.from_data_list(datas)
            idx, datas, nodes = [], [], 0
        idx.append(i)
        datas.append(data)
        nodes += data.num_nodes
    if datas:
        yield idx, Batch.from_data_list(datas)


class Predictor:
    """Model outputs per graph, on the GPU when it fits and on the CPU otherwise."""

    def __init__(self, model: SpecularNet, device: str):
        self.model, self.device = model.to(device).eval(), device
        self.cpu_model = SpecularNet().eval()
        self.cpu_model.load_state_dict(model.state_dict())
        self.cpu_graphs = 0

    def __call__(self, batch: Batch) -> tuple[np.ndarray, np.ndarray]:
        try:
            with torch.inference_mode():
                errors, logits = self.model(batch.to(self.device))
            return errors.cpu().numpy(), logits.cpu().numpy()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
        if batch.num_graphs > 1:
            outs = [self(Batch.from_data_list([g])) for g in batch.to("cpu").to_data_list()]
            return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])
        self.cpu_graphs += 1
        with torch.inference_mode():
            errors, logits = self.cpu_model(batch.to("cpu"))
        return errors.numpy(), logits.numpy()


def predict(predictor: Predictor, rows: GraphRows, vocab: Vocab) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruction error and logit per row, NaN where the row cannot run."""
    errors, logits = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    order = np.argsort([len(rows[i]["tokens"]) for i in range(len(rows))])  # similar sizes pack together
    for idx, batch in batches(rows, order, vocab, SCORE_GRAPHS, SCORE_NODES):
        errors[idx], logits[idx] = predictor(batch)
    return errors, logits


def scores(rows: GraphRows, errors: np.ndarray, logits: np.ndarray, tau: float) -> pl.DataFrame:
    s = phish_score(torch.from_numpy(errors), torch.from_numpy(logits), tau, BETA).numpy()
    s = np.where(np.isnan(errors), -0.5, s)
    assert not np.isnan(s).any()
    return pl.DataFrame({"sha256": rows.sha256, "score": s})


def val_loss(model: SpecularNet, rows: GraphRows, vocab: Vocab, device: str) -> float:
    """Mean loss over val batches of 8 in row order, as Lightning's val_epoch_loss."""
    model.eval()
    losses = []
    with torch.inference_mode():
        for _, batch in batches(rows, range(len(rows)), vocab, BATCH, math.inf):
            batch = batch.to(device)
            losses.append(model.loss(*model(batch), batch.y).item())
    return float(np.mean(losses))


def fit(train: GraphRows, val: GraphRows, vocab: Vocab, device: str, run: Path) -> tuple[SpecularNet, dict]:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = SpecularNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # train_with_domain.py sets T_0 to the batches per epoch, and Lightning steps it once per epoch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=len(train) // BATCH + 1)
    best, wait, history, oom_batches = math.inf, 0, [], 0
    for epoch in range(MAX_EPOCHS):
        t0 = time.perf_counter()
        model.train()
        losses, lr = [], optimizer.param_groups[0]["lr"]
        for _, batch in batches(train, rng.permutation(len(train)), vocab, BATCH, math.inf):
            batch = batch.to(device)
            optimizer.zero_grad()
            try:
                loss = model.loss(*model(batch), batch.y)
                loss.backward()
            except torch.OutOfMemoryError:
                oom_batches += 1
                continue
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        v = val_loss(model, val, vocab, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": v, "lr": lr,
                        "oom_batches_skipped": oom_batches, "secs": round(time.perf_counter() - t0)})
        print(json.dumps(history[-1]), flush=True)
        if v < best:
            best, wait = v, 0
            torch.save(model.state_dict(), run / "best.pt")
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True))
    best_epoch = min(history, key=lambda h: h["val_loss"])["epoch"]
    return model, {"history": history, "best_epoch": best_epoch, "best_val_loss": best}


def by_label(rows: GraphRows, mask: np.ndarray) -> dict[str, int]:
    return {"benign": int((mask & (rows.y == 0)).sum()), "phish": int((mask & (rows.y == 1)).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--released", action="store_true", help="score the released checkpoint zero-shot")
    args = ap.parse_args()
    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = RUNS / ("specularnet_zs" if args.released else "specularnet")
    run.mkdir(parents=True, exist_ok=True)
    vocab = Vocab(SPECULARNET / "vocab.npz")

    train_ids, val_ids = split_val(pl.read_parquet(FEATURES / "train-*.parquet", columns=["sha256", "date"]))
    train_shards = sorted(GRAPHS.glob("train-*.parquet"))
    val = GraphRows(read_graphs(train_shards, pa.array(val_ids["sha256"].to_list())))
    assert set(val.sha256) == set(val_ids["sha256"]), "data/graphs must cover every val row"
    info = {"device": device, "val_rows": len(val)}

    if args.released:
        model = load_released(SPECULARNET / "SpecularNet_with_domain.ckpt")
    else:
        with tempfile.TemporaryDirectory(dir=GRAPHS) as tmp:
            # Train rows stay on disk in an uncompressed Arrow file that is memory-mapped, not held in RAM.
            path = Path(tmp) / "train.arrow"
            keep = pa.array(train_ids["sha256"].to_list())
            with pa.ipc.new_file(path, SCHEMA) as writer:
                for shard in train_shards:
                    writer.write_table(read_graphs([shard], keep))
            train = GraphRows(pa.ipc.open_file(pa.memory_map(str(path))).read_all())
            assert set(train.sha256) == set(train_ids["sha256"]), "data/graphs must cover every train row"
            info["train_rows"] = len(train)
            t0 = time.perf_counter()
            model, fit_info = fit(train, val, vocab, device, run)
            info |= fit_info | {"fit_secs": round(time.perf_counter() - t0)}
            del train

    predictor = Predictor(model, device)
    errors, logits = predict(predictor, val, vocab)
    cannot_run = np.isnan(errors)
    if args.released:
        tau = TAU_RELEASED
    else:
        info["val_benign_fraction"] = float((val.y[~cannot_run] == 0).mean())
        tau = float(np.quantile(errors[~cannot_run], info["val_benign_fraction"]))
    info |= {"tau": tau, "beta": BETA, "val_cannot_run": by_label(val, cannot_run)}
    scores(val, errors, logits, tau).write_parquet(run / "scores-val.parquet")

    benchmark = set((BENCHMARK / "benign.txt").read_text().split()) | set((BENCHMARK / "phish.txt").read_text().split())
    test_scores, cannot = [], Counter()
    for shard in sorted(GRAPHS.glob("test-*.parquet")):
        rows = GraphRows(pq.read_table(shard))
        errors, logits = predict(predictor, rows, vocab)
        test_scores.append(scores(rows, errors, logits, tau))
        cannot_run = np.isnan(errors)
        in_benchmark = np.array([s in benchmark for s in rows.sha256])
        cannot.update({f"test_{k}": v for k, v in by_label(rows, cannot_run).items()})
        cannot.update({f"benchmark_{k}": v for k, v in by_label(rows, cannot_run & in_benchmark).items()})
        print(f"{shard.name}: {len(rows)} rows, {predictor.cpu_graphs} graphs on CPU so far", flush=True)
    tmp = run / "scores-test.parquet.tmp"
    pl.concat(test_scores).write_parquet(tmp)
    os.replace(tmp, run / "scores-test.parquet")
    info |= {
        "test_cannot_run": {k: cannot[f"test_{k}"] for k in ("benign", "phish")},
        "benchmark_cannot_run": {k: cannot[f"benchmark_{k}"] for k in ("benign", "phish")},
        "cpu_fallback_graphs": predictor.cpu_graphs,
        "total_secs": round(time.perf_counter() - t_start),
    }
    (run / "train.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
