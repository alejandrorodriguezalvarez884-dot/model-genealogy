import numpy as np

from model_genealogy.compare import pair_stats, profile_distance
from model_genealogy.fingerprint import block_plan, get_fingerprint


def test_block_plan_is_bounded_and_aligned():
    for shape in [(256, 256), (4096, 4096), (32000, 4096), (14336, 4096), (151936, 896)]:
        row0, n = block_plan(shape)
        assert 0 < n <= 64 and n * shape[1] <= 262_144 and row0 % 256 == 0 and row0 + n <= shape[0]


def test_cache_hit_reads_nothing(family):
    root, nodes, fps, _ = family
    n = nodes[0]
    again = get_fingerprint(n.id, path=n.path, filename=n.file, cache_dir=root / "cache")
    assert again.meta["revision"] == fps[0].meta["revision"]
    assert all(np.array_equal(again.blocks[k], fps[0].blocks[k]) for k in fps[0].blocks)
    assert len(list((root / "cache").glob(f"{n.id}@*.npz"))) == 1


def test_distance_separates_family_quantization_and_strangers(family):
    _, _, fps, _ = family
    fp = {f.node_id: f for f in fps}
    quant = pair_stats(fp["base"], fp["base.Q8_0"]).distance
    tuned = pair_stats(fp["base"], fp["ft-a"]).distance
    alien = pair_stats(fp["base"], fp["other"]).distance
    assert quant < tuned < 0.2 < 0.9 < alien
    # el GGUF llega con las filas de q/k permutadas por llama.cpp: la huella debe deshacerlo
    assert pair_stats(fp["ft-a"], fp["ft-a.Q4_0"]).distance < 0.2


def test_invariant_profile_survives_row_permutation(family):
    _, _, fps, _ = family
    fp = {f.node_id: f for f in fps}
    assert pair_stats(fp["ft-b"], fp["ft-b-permuted"]).distance > 0.9
    assert profile_distance(fp["ft-b"], fp["ft-b-permuted"]) < 0.1 < profile_distance(fp["ft-b"], fp["other"])
