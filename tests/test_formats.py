import numpy as np

from model_genealogy.formats import bf16_to_f32, canonical_key, layer_of, read_gguf_header, read_safetensors_header
from model_genealogy.sources import LocalSource


def test_canonical_key_unifies_hf_and_gguf_names():
    assert canonical_key("model.layers.3.self_attn.q_proj.weight") == canonical_key("blk.3.attn_q.weight")
    assert canonical_key("model.layers.3.mlp.down_proj.weight") == canonical_key("blk.3.ffn_down.weight")
    assert layer_of(canonical_key("blk.7.attn_v.weight")) == 7


def test_bf16_roundtrip():
    x = np.array([1.0, -0.5, 0.0, 3.25], dtype=np.float32)
    u16 = (x.view(np.uint32) >> 16).astype(np.uint16)
    assert np.array_equal(bf16_to_f32(u16), x)


def test_headers_agree_between_formats(family):
    root, nodes, _, _ = family
    by_id = {n.id: n for n in nodes}
    st = read_safetensors_header(LocalSource(by_id["base"].path), by_id["base"].file or "model.safetensors")
    gg, meta = read_gguf_header(LocalSource(by_id["base.Q8_0"].path), by_id["base.Q8_0"].file)
    keys_st = {canonical_key(t.name) for t in st if len(t.shape) == 2}
    keys_gg = {canonical_key(t.name) for t in gg if len(t.shape) == 2}
    assert keys_st == keys_gg
    assert any(k.endswith("attention.head_count") for k in meta)
