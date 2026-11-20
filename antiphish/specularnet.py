"""SpecularNet with the domain branch, ported from stlssg/SpecularNet at 31ae3ba (model.py, test_overall.py).

Copyright (c) 2025 Tailai Song. Released under the MIT License:

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of
    the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
    THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
    TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Plain torch and torch_geometric, without Lightning or torch_scatter. Module names match upstream's, so the released
Lightning state_dict loads unchanged. Rewrites that keep upstream's arithmetic: the tree encoder and decoder select
edges with torch.isin instead of an edges-by-level broadcast, the decoder walks the tree level by level on tensors
instead of a Python dict, reconstruct_tree finds each kept node's nearest kept ancestor by pointer jumping instead of
a per-node Python walk, and per-graph errors are scatter means instead of a loop over graphs.
"""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, TopKPooling
from torch_geometric.utils import add_self_loops, scatter, softmax, to_undirected

TAU_RELEASED = 0.6077955268297938  # test_overall.py threshold_1, for SpecularNet_with_domain.ckpt
BETA = 1.0


class Vocab:
    """The Word2Vec tables from data/specularnet/vocab.npz (see scripts/export_specularnet_vocab.py)."""

    def __init__(self, path: Path):
        v = np.load(path)
        self.tree_vectors = v["tree_vectors"]
        self.domain_vectors = v["domain_vectors"]
        self.domain_char = {c: i for i, c in enumerate(v["domain_chars"].tolist())}

    def domain(self, domain: str) -> np.ndarray:
        """One vector per character with a vector, trying the lowercase character second, as upstream does."""
        idx = [i for c in domain if (i := self.domain_char.get(c, self.domain_char.get(c.lower()))) is not None]
        return self.domain_vectors[idx]


def levels(parents: np.ndarray) -> np.ndarray:
    """Depth of each node, from preorder parent positions (-1 for the root), by pointer jumping."""
    up = np.where(parents < 0, np.arange(len(parents)), parents)
    depth = (parents >= 0).astype(np.int64)
    while True:
        moving = up != up[up]
        if not moving.any():
            return depth
        depth = depth + np.where(moving, depth[up], 0)
        up = up[up]


def to_data(row: dict, vocab: Vocab) -> Data | None:
    """A DomGraph row in upstream's tensor layout, or None when its domain has no character with a vector.

    Nodes are sorted deepest level first, and within a level in reverse preorder (upstream reverses an unstable
    argsort, so its order within a level is arbitrary). When TopK scores tie at the pooling cutoff, the order decides
    which tied node is kept, so a page can differ slightly from upstream there. The domain dummy node, all -1, comes
    last and is the root. edge_index is [child; parent], one edge per node, the html root's edge pointing to the dummy.
    """
    domain = vocab.domain(row["domain"])
    if not len(domain):
        return None
    parents = np.asarray(row["parents"], dtype=np.int64)
    n = len(parents)
    order = np.argsort(levels(parents), kind="stable")[::-1]
    position = np.empty(n + 1, dtype=np.int64)
    position[order] = np.arange(n)
    position[-1] = n  # parent -1, the html root, maps to the dummy
    x = np.empty((n + 1, vocab.tree_vectors.shape[1]), dtype=np.float32)
    x[:n] = vocab.tree_vectors[np.asarray(row["tokens"], dtype=np.int64)[order]]
    x[n] = -1
    edge_index = np.stack([np.arange(n), position[parents[order]]])
    return Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index),
        y=torch.tensor(float(row["y"])),
        domain=torch.from_numpy(np.ascontiguousarray(domain, dtype=np.float32)),
        len_domain=torch.tensor(len(domain)),
    )


class DomainFeatureUpdateModel(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.lstm_model = nn.LSTM(input_size=32, hidden_size=hidden_size, batch_first=True)

    def forward(self, domain: Tensor, len_domain: Tensor) -> Tensor:
        padded = pad_sequence(list(torch.split(domain, len_domain.tolist())), batch_first=True)
        packed = pack_padded_sequence(padded, len_domain.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm_model(packed)
        return h_n[-1]


class GNNBaseModel(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, in_channels)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = F.leaky_relu(self.conv1(x, edge_index))
        x = F.leaky_relu(self.conv2(x, edge_index))
        return self.conv3(x, edge_index)


class TreeGNNEncoder(nn.Module):
    """Bottom-up: a node updates once all its children have, from an attention-weighted sum of them."""

    def __init__(self, n_dim: int):
        super().__init__()
        self.linear = nn.Linear(n_dim * 2, n_dim)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        child, parent = edge_index
        n = x.size(0)
        degrees = torch.bincount(parent, minlength=n)
        processed = torch.zeros(n, dtype=torch.bool, device=x.device)
        level = (degrees == 0).nonzero(as_tuple=True)[0]
        is_leaf = True
        while level.numel() > 0:
            processed[level] = True
            if is_leaf:
                is_leaf = False
                messages = torch.zeros_like(x[level])
            else:
                mask = torch.isin(parent, level)
                active_parents, active_children = parent[mask], child[mask]
                x_child = x[active_children]
                scores = (x_child * x[active_parents]).sum(dim=1)
                # Every node of a later level is a parent, so the sorted unique parents are exactly `level`.
                index = torch.unique(active_parents, return_inverse=True)[1]
                weights = softmax(scores, index, num_nodes=len(level))
                messages = scatter(x_child * weights.unsqueeze(1), index, dim=0, dim_size=len(level), reduce="sum")
            x[level] = self.linear(torch.cat([messages, x[level]], dim=1))
            degrees -= torch.bincount(parent[torch.isin(child, level)], minlength=n)
            level = ((degrees == 0) & ~processed).nonzero(as_tuple=True)[0]
        return x


class TreeGNNDecoder(nn.Module):
    """Top-down from the roots: each level's nodes update from their parent's updated features."""

    def __init__(self, n_dim: int):
        super().__init__()
        self.linear = nn.Linear(n_dim * 2, n_dim)

    def forward(self, x: Tensor, edge_index: Tensor, roots: Tensor) -> Tensor:
        child, parent = edge_index
        level = roots
        while True:
            mask = torch.isin(parent, level)
            if not mask.any():
                return x
            children = child[mask]
            x[children] = self.linear(torch.cat([x[parent[mask]], x[children]], dim=1))
            level = children


def reconstruct_tree(perm: Tensor, parent_old: Tensor, roots_old: Tensor) -> tuple[Tensor, Tensor]:
    """Edges [child; parent] over the kept nodes, each linked to its nearest kept ancestor, and the roots' new index.

    perm holds the old index of each kept node, roots included. parent_old is each old node's parent, -1 at a root.
    """
    n_old = parent_old.numel()
    arange_old = torch.arange(n_old, device=perm.device)
    kept = torch.zeros(n_old, dtype=torch.bool, device=perm.device)
    kept[perm] = True
    new_index = torch.full((n_old,), -1, dtype=torch.long, device=perm.device)
    new_index[perm] = torch.arange(perm.numel(), device=perm.device)
    # up[v]: nearest kept ancestor-or-self of v. Each pass doubles how far a pointer can jump past dropped nodes.
    up = torch.where(kept | (parent_old < 0), arange_old, parent_old)
    while not (done := kept[up]).all():
        up = torch.where(done, up, up[up])
    is_root = torch.zeros(n_old, dtype=torch.bool, device=perm.device)
    is_root[roots_old] = True
    children_old = perm[~is_root[perm]]
    edges = torch.stack([new_index[children_old], new_index[up[parent_old[children_old]]]])
    return edges, new_index[roots_old]


class SpecularNet(nn.Module):
    """DomTreeAutoencoderWithDomain. forward gives each graph's reconstruction error and P(benign) logit."""

    def __init__(self, base_feat_size: int = 32, hidden_channel: int = 64, topk_ratio: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(base_feat_size)
        self.domain_model = DomainFeatureUpdateModel(base_feat_size)
        self.gnn_base = GNNBaseModel(base_feat_size, hidden_channel)
        self.topk_pool = TopKPooling(base_feat_size, ratio=topk_ratio)
        self.tree_model_encoder = TreeGNNEncoder(base_feat_size)
        self.tree_model_decoder = TreeGNNDecoder(base_feat_size)
        self.bottleneck_layer = nn.Linear(base_feat_size, base_feat_size)
        self.error_mapping_layer = nn.Sequential(
            nn.Linear(base_feat_size, base_feat_size // 2), nn.LeakyReLU(), nn.Linear(base_feat_size // 2, 1)
        )
        self.task_weights = nn.Parameter(torch.zeros(3))

    def forward(self, data: Data) -> tuple[Tensor, Tensor]:
        edge_index, batch = data.edge_index, data.batch
        roots_old = data.ptr[1:] - 1  # each graph's domain dummy
        x_original = data.x.clone()
        x_original[roots_old] = self.domain_model(data.domain, data.len_domain)
        x_original = self.norm(x_original)

        x = self.gnn_base(x_original, add_self_loops(to_undirected(edge_index, num_nodes=x_original.size(0)))[0])

        # Top-k pooling that always keeps each graph's root, appending it unscaled when the top k left it out.
        x_gcn = x
        x, _, _, batch, perm, _ = self.topk_pool(x=x, edge_index=edge_index, batch=data.batch)
        kept = torch.zeros(x_gcn.size(0), dtype=torch.bool, device=x.device)
        kept[perm] = True
        missing = roots_old[~kept[roots_old]]
        x = torch.cat([x, x_gcn[missing]])
        batch = torch.cat([batch, data.batch[missing]])
        perm = torch.cat([perm, missing])

        parent_old = torch.full((x_gcn.size(0),), -1, dtype=torch.long, device=x.device)
        parent_old[edge_index[0]] = edge_index[1]
        tree_edges, roots = reconstruct_tree(perm, parent_old, roots_old)

        x = self.tree_model_encoder(x, tree_edges)
        x_hat = x_original[perm]
        x_hat[roots] = self.bottleneck_layer(x[roots])
        x_hat = self.tree_model_decoder(x_hat, tree_edges, roots)

        error = (x_hat - x) ** 2
        n_graphs = roots_old.numel()
        errors = scatter(error.mean(dim=1), batch, dim=0, dim_size=n_graphs, reduce="mean")
        x_errors = scatter(error, batch, dim=0, dim_size=n_graphs, reduce="mean")
        return errors, self.error_mapping_layer(x_errors).squeeze(1)

    def loss(self, errors: Tensor, logits: Tensor, label: Tensor) -> Tensor:
        """Upstream's calc_loss. label is 1 for phish; upstream flips it so the targets mean benign."""
        y = 1 - label
        reconstruction = (y * errors - (1 - y) * torch.log(1 - torch.exp(-errors) + 1e-8)).sum()
        reconstruction = torch.exp(-self.task_weights[0]) * reconstruction + self.task_weights[0]
        classification = F.binary_cross_entropy_with_logits(logits, y)
        classification = torch.exp(-self.task_weights[1]) * classification + self.task_weights[1]
        return reconstruction + classification


def phish_score(errors: Tensor, logits: Tensor, tau: float, beta: float = BETA) -> Tensor:
    """Minus test_overall.py's P(benign), the mean of the MLP's and the error threshold's benign probabilities.
    Not 1 - P(benign): near P(benign) = 0 that rounds distinct pages to a tie at 1.0, where low-FPR thresholds sit."""
    return -(torch.sigmoid(logits) + 1 / (1 + torch.exp(beta * (errors - tau)))) / 2


def load_released(path: Path) -> SpecularNet:
    """The Lightning checkpoint's weights. load_state_dict is strict, so a missing or unexpected key raises."""
    model = SpecularNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    return model
