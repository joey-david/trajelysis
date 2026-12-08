"""Structure and tiles of a tiny Qwen3 saved locally: no network needed."""

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from loupe.source import Source
from loupe.structure import load_structure
from loupe.tiles import TILE, Store


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    config = Qwen3Config(hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=600, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config).to(torch.bfloat16)
    model.save_pretrained(path)
    return path, model


def test_structure(tiny):
    path, _ = tiny
    s = load_structure(Source(str(path)))
    assert s["model"]["params"] == sum(t["params"] for t in s["tensors"].values())
    attn = s["root"]["children"][0]["children"][1]["children"][0]["children"][0]
    q = next(c for c in attn["children"] if c["path"].endswith("q_proj"))
    assert q["groups"] == {"axis": 0, "size": 16, "count": 4, "label": "head"}
    head = next(c for c in s["root"]["children"] if c["kind"] == "lm_head")
    assert head["tensors"][0]["tied"] and head["params"] == 0


def test_tiles_match_weights(tiny, tmp_path):
    path, model = tiny
    store = Store(Source(str(path)), cache=tmp_path, workers=1)
    name = "model.embed_tokens.weight"  # 600 x 64: three levels
    store.prepare(name)
    w = model.state_dict()[name].float().numpy()
    tile = np.frombuffer(store.tile(name, 0, 1, 0), np.float16).reshape(TILE, TILE, 2)
    np.testing.assert_allclose(tile[:, :64, 0], w[256:512], rtol=1e-3, atol=1e-6)
    assert (tile[:, 64:, 1] == -1).all()
    # Level 2 averages 4 x 4 blocks; rms is the root of the mean square.
    tile = np.frombuffer(store.tile(name, 2, 0, 0), np.float16).reshape(TILE, TILE, 2)
    block = w[:4, :4]
    np.testing.assert_allclose(tile[0, 0], [block.mean(), np.sqrt((block ** 2).mean())], rtol=2e-3, atol=1e-5)
    # The ragged last row block (600 = 4 * 150) is weighted by what it covers.
    stats = store.stats(name)
    np.testing.assert_allclose([stats["mean"], stats["std"]], [w.mean(), w.std()], rtol=1e-3, atol=1e-6)
    assert store.value(name, 5, 7) == pytest.approx(float(w[5, 7]))
