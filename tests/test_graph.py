import json

from model_genealogy.evaluate import evaluate
from model_genealogy.viz import render_html


def test_merges_are_found_with_their_exact_parents(family):
    _, nodes, _, lin = family
    for n in nodes:
        if n.type == "merge":
            assert lin.nodes[n.id]["kind"] == "merge", n.id
            assert sorted(lin.parents(n.id)) == sorted(n.parents), n.id
        elif n.type:
            assert lin.nodes[n.id]["kind"] != "merge", n.id


def test_quantizations_and_chains(family):
    _, nodes, _, lin = family
    by_id = {n.id: n for n in nodes}
    for q in ("base.Q8_0", "ft-a.Q4_0", "merge-slerp.Q8_0"):
        assert lin.nodes[q]["kind"] == "quantization" and lin.parents(q) == by_id[q].parents
    assert lin.parents("ft-a2") == ["ft-a"]
    assert lin.parents("ft-of-merge") == ["merge-slerp"]
    assert lin.parents("other-ft") == ["other"]
    assert lin.nodes["lora-d"]["kind"] == "finetune"


def test_every_documented_edge_is_recovered_ignoring_direction(family):
    # the direction of the edge touching the root is not identifiable from weights only (see README)
    _, nodes, _, lin = family
    res = evaluate(lin, nodes)
    assert res["undirected"].hits == res["undirected"].total
    assert res["merge_counts"] == {"tp": 4, "fp": 0, "fn": 0}
    assert res["parent"].hits >= res["parent"].total - 1


def test_permuted_copy_is_flagged_not_linked(family):
    _, _, _, lin = family
    assert lin.parents("ft-b-permuted") == []
    assert any("permut" in f for f in lin.nodes["ft-b-permuted"]["flags"])


def test_outputs_serialize(family, tmp_path):
    _, nodes, _, lin = family
    json.dumps(lin.to_json())
    page = render_html(lin, tmp_path / "g.html", rows=evaluate(lin, nodes)["rows"]).read_text()
    assert page.count('<g class="node') == len(nodes) and "merge-slerp" in page
