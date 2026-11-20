import numpy as np

from antiphish.domgraph import dom_tree, known_names

NAMES = ["html", "head", "title", "external_script", "internal_script", "comment", "body", "label", "input", "lang",
         "for", "title_attr", "label_attr", "unknown_tag", "unknown_attr", "div", "id", "p", "span"]
KNOWN = {name: i for i, name in enumerate(NAMES)}


def named(tokens):
    return [NAMES[t] for t in tokens]


def test_preorder_tags_then_attributes_then_children_with_upstream_renames():
    html = (
        '<html lang="en"><head><title>T</title><style>p {}</style><script src="a.js"></script><script>x()</script>'
        '</head><!-- note --><body><label for="u" title="t">L</label><input label="x" data-zz="1"><blink></blink>'
        "</body></html>"
    )
    tokens, parents = dom_tree(html, KNOWN)

    assert named(tokens) == [
        "html", "lang", "head", "title", "external_script", "unknown_attr", "internal_script", "comment",
        "body", "label", "for", "title_attr", "input", "label_attr", "unknown_attr", "unknown_tag",
    ]
    assert parents == [-1, 0, 0, 2, 2, 4, 2, 0, 0, 8, 9, 9, 8, 12, 12, 8]


def test_page_without_html_element_gets_a_synthetic_root_over_its_top_level_nodes():
    tokens, parents = dom_tree('<!-- top --><div id="a"><p>hi</p></div><span></span>', KNOWN)

    assert named(tokens) == ["html", "comment", "div", "id", "p", "span"]
    assert parents == [-1, 0, 0, 2, 2, 0]


def test_empty_page_is_a_lone_html_root():
    assert dom_tree("", KNOWN) == ([KNOWN["html"]], [-1])


def test_deep_nesting_does_not_hit_the_recursion_limit():
    tokens, parents = dom_tree("<html>" + "<div>" * 3000 + "</html>", KNOWN)

    assert len(tokens) == 3001
    assert parents == list(range(-1, 3000))


def test_names_without_a_word2vec_vector_are_not_known(tmp_path):
    path = tmp_path / "vocab.npz"
    vectors = np.ones((4, 32), dtype=np.float32)
    vectors[2] = np.nan
    np.savez(path, names=np.array(["a", "title", "other", "title"]), tree_vectors=vectors)

    assert known_names(path) == {"a": 0, "title": 1}
