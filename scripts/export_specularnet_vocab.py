"""Export the SpecularNet vocabulary and Word2Vec tables to <dir>/vocab.npz, so nothing else needs gensim.

Run by scripts/fetch.py in a throwaway env: uv run --isolated --no-project --with gensim==4.3.3 python -I <this> <dir>.
<dir> holds the files fetch.py downloaded from stlssg/SpecularNet (MIT). vocab.npz holds:

- names: upstream's feat_vocabulary, built as data_preprocessing.py builds it. A token is an index into it.
- tree_vectors: the dom-tree Word2Vec vector of each name, NaN where the model has none.
- domain_chars, domain_vectors: the domain-name Word2Vec vocabulary (single characters) and their vectors.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec


def main(folder: Path) -> None:
    tags = pickle.loads((folder / "tags_html.pickle").read_bytes())
    attrs = pickle.loads((folder / "attributes_html.pickle").read_bytes())
    names = list(tags) + ["external_script", "internal_script", "unknown_tag", "unknown_attr", "title_attr", "label_attr"]
    names += list(attrs)
    names.remove("script")
    names.sort()

    tree = Word2Vec.load(str(folder / "word2vec_dom_tree.model")).wv
    vectors = np.full((len(names), tree.vector_size), np.nan, dtype=np.float32)
    for i, name in enumerate(names):
        if name in tree.key_to_index:
            vectors[i] = tree[name]

    domain = Word2Vec.load(str(folder / "word2vec_domain_name.model")).wv
    chars = list(domain.index_to_key)
    out = folder / "vocab.npz"
    tmp = folder / "vocab.tmp.npz"
    np.savez(tmp, names=np.array(names), tree_vectors=vectors, domain_chars=np.array(chars), domain_vectors=domain[chars])
    tmp.replace(out)
    print(f"{out}: {len(names)} names, {int(np.isnan(vectors[:, 0]).sum())} without a vector, {len(chars)} domain chars")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
