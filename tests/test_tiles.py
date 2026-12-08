"""Structure and tiles of a tiny Qwen3 saved locally: no network needed."""

import time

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
    # The top level is the whole tensor as one texel; the ragged last blocks are weighted by what they cover.
    top = np.frombuffer(store.tile(name, store.top(name), 0, 0), np.float16).reshape(TILE, TILE, 2)
    np.testing.assert_allclose(top[0, 0], [w.mean(), np.sqrt((w ** 2).mean())], rtol=2e-3, atol=1e-5)
    assert top[0, 1, 1] == -1 and top[1, 0, 1] == -1
    assert store.value(name, 5, 7) == pytest.approx(float(w[5, 7]))


def tile_of(store, *key):
    for _ in range(200):
        if (data := store.tile(*key)) is not None:
            return np.frombuffer(data, np.float16).reshape(TILE, TILE, 2)
        time.sleep(0.01)
    raise TimeoutError(key)


def test_streamed_tiles(tiny, tmp_path):
    """Tiles read by ranges equal the exact pyramid wherever a block has no more rows than are sampled from it,
    and stay close above."""
    path, _ = tiny
    exact = Store(Source(str(path)), cache=tmp_path / "a", workers=1)
    stream = Store(Source(str(path)), cache=tmp_path / "b", workers=2, stream=True)
    name = "model.embed_tokens.weight"
    exact.prepare(name)
    for k, ty in [(0, 0), (0, 2), (1, 1)]:
        np.testing.assert_array_equal(tile_of(stream, name, k, ty, 0), tile_of(exact, name, k, ty, 0))
    a, b = tile_of(stream, name, 4, 0, 0), tile_of(exact, name, 4, 0, 0)
    assert (a[..., 1] < 0).sum() == (b[..., 1] < 0).sum()  # same footprint
    inside = b[..., 1] >= 0
    assert np.corrcoef(a[..., 1][inside], b[..., 1][inside])[0, 1] > 0.5
