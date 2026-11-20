import numpy as np
import pytest
import torch

from antiphish.specularnet import Vocab, phish_score, to_data

DIM = 32


@pytest.fixture
def vocab(tmp_path):
    """Token t's tree vector is all t, so a row of x names its token. Domain chars a, b, c have vectors 1, 2, 3."""
    path = tmp_path / "vocab.npz"
    tree = np.repeat(np.arange(10, dtype=np.float32)[:, None], DIM, axis=1)
    domain = np.repeat(np.array([1, 2, 3], dtype=np.float32)[:, None], DIM, axis=1)
    np.savez(path, names=np.array([f"n{i}" for i in range(10)]), tree_vectors=tree,
             domain_chars=np.array(["a", "b", "c"]), domain_vectors=domain)
    return Vocab(path)


# html(0) -> head(1) -> meta(2); html -> body(3) -> div(4) -> span(5); body -> p(6). Token = preorder position.
TREE = {"sha256": "x", "y": 1, "domain": "ab-C", "tokens": list(range(7)), "parents": [-1, 0, 1, 0, 3, 4, 3]}
DEPTH = {0: 0, 1: 1, 2: 2, 3: 1, 4: 2, 5: 3, 6: 2}


def test_domain_dummy_is_the_last_node_and_the_html_root_hangs_from_it(vocab):
    d = to_data(TREE, vocab)

    assert d.x.shape == (8, DIM)
    assert (d.x[-1] == -1).all()
    child, parent = d.edge_index.tolist()
    assert len(child) == 7
    root = int(d.x[child[parent.index(7)], 0])
    assert root == 0  # the only edge into the dummy comes from html
    assert 7 not in child


def test_edges_point_from_child_to_parent_and_nodes_run_deepest_first(vocab):
    d = to_data(TREE, vocab)

    token = d.x[:-1, 0].int().tolist()
    child, parent = d.edge_index.tolist()
    parent_token = {token[c]: (token[p] if p < 7 else None) for c, p in zip(child, parent)}
    assert parent_token == {0: None, 1: 0, 2: 1, 3: 0, 4: 3, 5: 4, 6: 3}
    depths = [DEPTH[t] for t in token]
    assert depths == sorted(depths, reverse=True)


def test_domain_keeps_characters_with_a_vector_and_tries_lowercase(vocab):
    d = to_data(TREE, vocab)

    assert d.domain[:, 0].tolist() == [1, 2, 3]  # a, b, C via c; "-" has no vector
    assert int(d.len_domain) == 3
    assert float(d.y) == 1


def test_a_domain_with_no_known_character_cannot_be_scored(vocab):
    assert to_data(TREE | {"domain": "xyz"}, vocab) is None
    assert to_data(TREE | {"domain": ""}, vocab) is None


def test_phish_score_keeps_confident_phish_apart():
    errors, logits = torch.tensor([50.0, 60.0], dtype=torch.float64), torch.tensor([-40.0, -50.0], dtype=torch.float64)
    score = phish_score(errors, logits, tau=0.6)
    assert score[1] > score[0]
