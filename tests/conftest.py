import pytest

from model_genealogy.fingerprint import get_fingerprint
from model_genealogy.graph import reconstruct
from model_genealogy.manifest import load_manifest
from model_genealogy.synthetic import build_family


@pytest.fixture(scope="session")
def family(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn")
    nodes = load_manifest(build_family(root, seed=0))
    fps = [get_fingerprint(n.id, path=n.path, filename=n.file, cache_dir=root / "cache") for n in nodes]
    return root, nodes, fps, reconstruct(fps)
