"""End-to-end ``analyze`` on a small synthetic run: no model, no GPU."""

import json

import numpy as np
import yaml

from trajelysis.analysis.pipeline import analyze
from trajelysis.io import write_jsonl


def make_run(root, n_items=8, traces=2, cuts=6, samples=8, layers=3, dim=12):
    rng = np.random.default_rng(0)
    (root / "capture" / "states").mkdir(parents=True)
    yaml.safe_dump({"name": "synthetic", "model": {"name": "toy"}, "dataset": {"path": "toy"},
                    "branching": {"samples": samples, "max_cuts": cuts},
                    "analysis": {"probe_folds": 4}}, (root / "config.yaml").open("w"))
    items, trace_rows, branch_rows, capture_rows = [], [], [], []
    for i in range(n_items):
        gold = str(i)
        items.append({"id": f"q{i}", "question": f"question {i}", "gold_answer": gold})
        for k in range(traces):
            tid = f"q{i}#{k}"
            settle = rng.integers(1, cuts)  # cut at which the futures collapse
            final = gold if k == 0 else str(i + 100)
            n_tok = 40 * cuts
            text = " ".join(f"w{j}." for j in range(n_tok))
            trace_rows.append({"trace_id": tid, "item_id": f"q{i}", "k": k, "token_ids": list(range(n_tok)),
                               "text": text, "finish": "stop", "think_end": n_tok - 5, "answer": final})
            pos = np.linspace(0, n_tok - 5, cuts).astype(int).tolist()
            commit = np.clip((np.arange(cuts) - settle + 1) / 2, 0.2, 1.0)
            for c in range(cuts):
                hits = rng.random(samples) < commit[c]
                answers = [final if h else str(rng.integers(500, 503)) for h in hits]
                branch_rows.append({"trace_id": tid, "item_id": f"q{i}", "cut": c, "pos": pos[c], "char": pos[c] * 3,
                                    "answers": answers, "lengths": [10] * samples, "finish": ["stop"] * samples,
                                    "heads": ["..."] * samples, "forced": answers[:2]})
            # Hidden states carry the commitment signal along one direction, plus noise.
            states = rng.normal(size=(cuts, layers, dim)).astype(np.float16)
            states[:, -1, 0] += (4 * commit).astype(np.float16)
            name = tid.replace("#", "__")
            np.savez(root / "capture" / "states" / f"{name}.npz", cut_pos=np.array(pos), cut_states=states,
                     token_pos=np.arange(0, n_tok, 8), token_layers=np.array([1]),
                     token_states=rng.normal(size=(len(range(0, n_tok, 8)), 1, dim)).astype(np.float16),
                     entropy=rng.random(n_tok).astype(np.float16), surprisal=rng.random(n_tok).astype(np.float16))
            capture_rows.append({"trace_id": tid, "file": f"states/{name}.npz"})
    write_jsonl(root / "dataset.jsonl", items)
    write_jsonl(root / "traces" / "part-00.jsonl", trace_rows)
    write_jsonl(root / "branches" / "part-00.jsonl", branch_rows)
    write_jsonl(root / "capture" / "part-00.jsonl", capture_rows)


def test_analyze_writes_every_artifact(tmp_path):
    make_run(tmp_path)
    summary = analyze(tmp_path)
    assert summary["n_traces"] == 16 and summary["accuracy"] == 0.5
    probes = json.loads((tmp_path / "analysis" / "probes.json").read_text())
    # The planted direction lives in the last layer, so that layer must read commitment best.
    assert probes["best_layer"]["p_final"] == 2
    assert probes["layers"][2]["p_final"]["r2"] > 0.3
    index = json.loads((tmp_path / "analysis" / "web" / "index.json").read_text())
    assert len(index["items"]) == 8 and index["dynamics"]["n_transitions"] == 16 * 5
    item = json.loads((tmp_path / "analysis" / "web" / index["items"][0]["file"]).read_text())
    assert item["traces"][0]["trajectory"]["xyz"] and "latent_p_final" in item["traces"][0]["cuts"][0]
