import math

from model_genealogy.evaluate import evaluate
from model_genealogy.showcase import RADIUS, dataset, radial_layout, render_showcase


def test_radial_layout_places_every_family_member_once(family):
    _, _, _, lin = family
    lay = radial_layout(lin)
    placed = set(lay["pos"])
    islands = {n for group in lay["islands"] for n in group}
    assert placed | islands == set(lin.ids) and not placed & islands
    assert lay["pos"][lay["root"]]["r"] == 0
    assert max(p["r"] for p in lay["pos"].values()) <= RADIUS + 0.1
    for child, parent in lay["primary"].items():  # un hijo nunca queda más cerca del centro que su padre
        if child in placed and parent in placed:
            assert lay["pos"][child]["r"] > lay["pos"][parent]["r"]
    leaves = sorted(p["a"] for p in lay["pos"].values() if p["leaf"])
    assert all(0 <= a < 2 * math.pi for a in leaves) and len(set(leaves)) == len(leaves)


def test_showcase_page_carries_stats_and_merge_mix(family, tmp_path):
    _, nodes, _, lin = family
    data = dataset(lin, "sintética", evaluate(lin, nodes))
    assert data["stats"]["merges"] == [4, 4] and data["stats"]["merge_fp"] == 0
    assert data["nodes"]["merge-slerp"]["mix"], "el SLERP debe traer su perfil de mezcla por capa"
    assert "t_by_tensor" not in data["nodes"]["merge-slerp"]["detail"]
    page = render_showcase([data], tmp_path / "index.html").read_text()
    assert "merge-slerp" in page and "__DATA__" not in page
