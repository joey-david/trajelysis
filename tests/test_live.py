"""Editing a tiny Qwen3 and a tiny GPT-2 (whose Conv1D weights are stored [in, out]) through the tool registry:
edits show in the outputs and the tiles, undo restores the model bit for bit, an export with a reordered stack
reloads to the same logits, and a stepped answer matches generate."""

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, PreTrainedTokenizerFast, Qwen3Config
from tokenizers import Tokenizer, models, pre_tokenizers

from loupe.session import Session
from loupe.tools import Context, call, open_session, save_session


CONFIGS = {
    "qwen3": lambda: Qwen3Config(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                                 num_key_value_heads=2, head_dim=16, vocab_size=64, tie_word_embeddings=True),
    "gpt2": lambda: GPT2Config(n_embd=64, n_inner=96, n_layer=3, n_head=4, vocab_size=64, n_positions=64),
}


@pytest.fixture(scope="module", params=list(CONFIGS))
def ctx(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    config = CONFIGS[request.param]()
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
        return live.model(**ids, use_cache=False).logits[0, -1].float()  # a repeated layer would share a cache slot


def test_edits_and_undo(ctx):
    s = ctx.session
    call(ctx, "run", {"prompt": "abcabc", "tokens": 3})
    base = logits(ctx)
    weights = {n: p.clone() for n, p in s.live.model.named_parameters()}
    name = s.tensor_of(s.layer(1, "down"))
    s.store.prepare(name)

    call(ctx, "edit_weights", {"tensor": name, "rows": [0, 64], "cols": [5, 9], "op": "set", "value": 0.0})
    tile = np.frombuffer(s.store.tile(name, 0, 0, 0), np.float16).reshape(256, 256, 2)
    assert (tile[:64, 5:9, 0] == 0).all() and s.store.versions[name] == 1
    call(ctx, "edit_neurons", {"layer": 0, "neurons": [1, 2, 3, 10], "op": "scale", "value": 0})
    call(ctx, "edit_heads", {"layer": 2, "heads": [1], "op": "scale", "value": 0})
    assert call(ctx, "skip_layers", {"layers": [1]})["order"] == [0, 2]
    call(ctx, "run", {"prompt": "abcabc", "tokens": 3})  # layer 2 is now second in the stack, still found by name
    assert call(ctx, "set_layer_order", {"order": [0, 2, 2]})["order"] == [0, 2, 2]
    edits = 6  # neurons 1-3 and 10 are two edits
    if "k" in s.layer(0):
        assert len(call(ctx, "merge_kv_heads", {"groups": 1, "layers": [0]})) == 2
        edits += 2
    assert len(s.live.edits) == edits
    assert not torch.allclose(logits(ctx), base)
    r = call(ctx, "run", {"prompt": "abcabc", "tokens": 3})
    assert r["kl"] > 0 and len(r["rows"]) > 0
    assert len(call(ctx, "top_neurons", {"layer": 0, "k": 5})) == 5
    assert len(call(ctx, "neuron_info", {"layer": 2, "neuron": 3})["acts"]) == 6

    assert len(call(ctx, "undo", {"steps": 10})) == edits
    assert torch.equal(logits(ctx), base)
    assert all(torch.equal(p, weights[n]) for n, p in s.live.model.named_parameters())
    assert s.store.versions[name] == 2 and not s.store.patches[name]


def test_export_reloads(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr("loupe.tools.EXPORTS", tmp_path)
    call(ctx, "set_layer_order", {"order": [0, 2, 2]})
    call(ctx, "edit_neurons", {"layer": 2, "neurons": [4], "op": "scale", "value": 0.5})
    edited = logits(ctx)
    folder = call(ctx, "export", {})["folder"]
    call(ctx, "undo", {"steps": 2})
    reloaded = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16)
    assert reloaded.config.num_hidden_layers == 3
    ids = AutoTokenizer.from_pretrained(folder)("abcabc", return_tensors="pt")
    with torch.no_grad():
        torch.testing.assert_close(reloaded(**ids).logits[0, -1].float(), edited, rtol=0, atol=1e-2)


def test_stepped_answer(ctx):
    """Stepping through an answer gives what generate gives; a poke while paused changes the pass it is in."""
    s = ctx.session
    msgs = [{"role": "user", "content": "abcab"}]
    ids = s.live.tokenizer("abcab", return_tensors="pt")["input_ids"]
    expected = s.live.model.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=s.live.tokenizer.eos_token_id)[0, ids.shape[1]:]
    call(ctx, "start_answer", {"messages": msgs, "tokens": 4, "template": False})
    assert call(ctx, "step", {"until": "layer"})["event"]["kind"] == "layer"
    call(ctx, "step", {"until": "answer"})
    assert s.stepper.ids[s.stepper.prompt:].tolist() == expected.tolist()

    call(ctx, "start_answer", {"messages": msgs, "tokens": 1, "template": False})
    r = call(ctx, "step", {"to": {"index": 1, "kind": "neurons"}})  # run to a point of the pass
    assert (r["event"]["kind"], r["event"]["index"]) == ("neurons", 1)
    assert set(s.stepper.flow(1)) >= {"o", "down"} and set(s.stepper.record["resid"][1]) == {"in", "mid"}
    before = s.stepper.record["neurons"][r["event"]["index"]].copy()
    call(ctx, "poke", {"units": [0, 1, 2], "op": "set", "value": 0})
    assert (s.stepper.record["neurons"][r["event"]["index"]][:3] == 0).all() and before[:3].any()
    assert call(ctx, "step", {"until": "answer"})["event"]["kind"] == "done"
    assert call(ctx, "compare_pass", {})["first_changed_layer"] is None  # nothing edited since
    call(ctx, "skip_layers", {"layers": [1]})
    assert call(ctx, "compare_pass", {})["kl"] > 0
    saved = save_session(ctx)
    call(ctx, "undo", {})
    open_session(ctx, saved)  # replays the skip
    assert [e["kind"] for e in call(ctx, "list_edits", {})] == ["layers"]
    assert len(call(ctx, "word_lens", {"text": "a"})["columns"]) == len(s.stepper.history)
    assert call(ctx, "attention_pattern", {"layer": 0, "head": 0, "k": 2})["reads"]
    for source in ("weights", "answer"):  # a word's neurons and heads, from the weights and from this answer
        found = call(ctx, "lookup_concept", {"text": "ab", "source": source, "k": 3})
        assert len(found["neurons"]) == 3 and len(found["heads"]) == 3
