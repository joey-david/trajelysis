"""Editing a tiny Qwen3 through the tool registry: edits show in the outputs and the tiles, undo restores the
model bit for bit, and an export with a skipped layer reloads to the same logits."""

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast, Qwen3Config
from tokenizers import Tokenizer, models, pre_tokenizers

from loupe.session import Session
from loupe.tools import Context, call


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    config = Qwen3Config(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=64, tie_word_embeddings=True)
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(path)
    vocab = {chr(97 + i): i for i in range(26)} | {"[UNK]": 26}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="[UNK]").save_pretrained(path)
    session = Session(str(path), cache=tmp_path_factory.mktemp("cache"), device="cpu")
    return Context(session, lambda name: session)


def logits(ctx, prompt="abcabc"):
    live = ctx.session.live
    ids = live.tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        return live.model(**ids).logits[0, -1].float()


def test_edits_and_undo(ctx):
    s = ctx.session
    call(ctx, "run", {"prompt": "abcabc", "tokens": 3})
    base = logits(ctx)
    weights = {n: p.clone() for n, p in s.live.model.named_parameters()}
    name = "model.layers.1.mlp.down_proj.weight"
    s.store.prepare(name)

    call(ctx, "edit_weights", {"tensor": name, "rows": [0, 64], "cols": [5, 9], "op": "set", "value": 0.0})
    tile = np.frombuffer(s.store.tile(name, 0, 0, 0), np.float16).reshape(256, 256, 2)
    assert (tile[:64, 5:9, 0] == 0).all() and s.store.versions[name] == 1
    call(ctx, "edit_neurons", {"layer": 0, "neurons": [1, 2, 3, 10], "op": "scale", "value": 0})
    call(ctx, "edit_heads", {"layer": 2, "heads": [1], "op": "scale", "value": 0})
    out = call(ctx, "skip_layers", {"layers": [1]})
    assert out[0]["label"] == "skip layer 1" and len(s.live.edits) == 5  # neurons 1-3 and 10 are two edits
    assert not torch.allclose(logits(ctx), base)
    r = call(ctx, "run", {"prompt": "abcabc", "tokens": 3})
    assert r["kl"] > 0 and len(r["rows"]) > 0
    assert len(call(ctx, "top_neurons", {"layer": 0, "k": 5})) == 5

    assert len(call(ctx, "undo", {"steps": 10})) == 5
    assert torch.equal(logits(ctx), base)
    assert all(torch.equal(p, weights[n]) for n, p in s.live.model.named_parameters())
    assert s.store.versions[name] == 2 and not s.store.patches[name]


def test_export_reloads(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr("loupe.tools.EXPORTS", tmp_path)
    call(ctx, "skip_layers", {"layers": [1]})
    call(ctx, "edit_neurons", {"layer": 2, "neurons": [4], "op": "scale", "value": 0.5})
    edited = logits(ctx)
    folder = call(ctx, "export", {})["folder"]
    call(ctx, "undo", {"steps": 2})
    reloaded = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16)
    assert reloaded.config.num_hidden_layers == 2
    ids = AutoTokenizer.from_pretrained(folder)("abcabc", return_tensors="pt")
    with torch.no_grad():
        torch.testing.assert_close(reloaded(**ids).logits[0, -1].float(), edited, rtol=0, atol=1e-2)
