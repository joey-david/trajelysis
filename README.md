# Trajelysis

**When does a reasoning model decide?** Trajelysis answers this for every trace, by measuring it four ways at
the same points and putting them side by side:

| Clock | Question | How it is measured |
|---|---|---|
| **Settled** | Has the outcome been decided? | Resample the model many times from the prefix; settled once ≥80% of those futures reach the trace's final answer, for good |
| **Written** | Has the text said so? | The text first declares it as the answer (`the answer is a`, `\boxed{a}`) |
| **Forced** | Would it say so if stopped? | Close the reasoning and force an answer from the prefix |
| **Predicted** | Do the hidden states know? | A ridge probe on the residual stream, trained to forecast the resampled outcome |

## What it finds

Qwen3-1.7B and R1-Distill-Qwen-1.5B on 120 MATH-500 problems (levels 3–5), and on their own *contested*
problems: those solved by 10–90% of the model's own traces, from 467 drawn from MATH-500, AIME 2024–25 and AMC 2023
(51 for Qwen3, up to six traces each; 105 for R1-Distill, two each), alternating correct and wrong traces; plus
Qwen3-1.7B on 120 MMLU-Pro questions. About 20 cuts per trace, 16 futures and 4 forced answers per cut:

| | MATH, Qwen3 | MATH, R1-Distill | Contested, Qwen3 | Contested, R1-Distill | MMLU-Pro, Qwen3 |
|---|---|---|---|---|---|
| Traces (correct) | 182 (96%) | 187 (95%) | 275 (70%) | 229 (53%) | 200 (63%) |
| Settled before any reasoning | 93% | 86% | 31% | 14% | 59% |
| Median point where futures settle | 0% | 0% | 21% | 63% | 0% |
| Median point where a forced answer gives the final answer | 29% | 41% | 53% | 74% | 32% |
| Median point where the text declares it | 79% | 100% | 79% | 100% | 73% |
| Reasoning tokens *computing*: settled, but a forced answer does not give it yet | 32% | 41% | 32% | 24% | 19% |
| Futures reaching the reference answer in traces that end wrong, first → last tenth | – | – | 66% → 10% | 70% → 4% | 16% → 3% |
| Forks per trace | 0.02 | 0.01 | 0.26 | 0.39 | 0.18 |
| AUROC within problems for settled cuts: position and entropy / hidden / both | 0.70 / 0.62 / 0.68 | 0.55 / 0.59 / 0.60 | 0.72 / 0.68 / 0.71 | 0.71 / 0.70 / 0.73 | 0.67 / 0.69 / 0.70 |

Three findings:

1. **Settled is not known.** Even where the outcome is fixed from the first token, a forced answer misses it for
   a fifth to two fifths of the reasoning (ranges across the analysis variants in `summary.json`: 25–34% for
   Qwen3 on MATH, 29–45% for R1-Distill). Counting performative reasoning with forced answers alone misses this
   stretch; counting it with resampling alone calls it decided.
2. **On contested problems, wrong answers are built, not chosen.** In both models, traces that end wrong start
   with most futures still reaching the reference answer and drift to their error over many steps: the largest
   single step carries a median 23–28% of the change, and fewer than a third of traces hold a significant fork.
   (The start is partly by design, since all traces of a problem share the empty prefix; the finding is the slow
   descent.) On MMLU-Pro, wrong traces start wrong.
3. **Scored fairly, hidden states add little to position and entropy.** A fair test uses only what a monitor
   has at the cut (no trace length, final answer or reference answer), compares cuts within a problem, and asks
   what hidden states add when stacked on the text features. Across five runs the gain is between −0.03 and
   +0.05 AUROC, and on contested cuts where the answer is not yet in sight it vanishes. Pooled across problems
   the probe looks better (0.71 against 0.59 within problems on R1-Distill's standard set): it knows which
   problems stay open more than when a trace settles. An earlier, unfair version of this comparison reported a
   gain of +0.27 AUROC for R1-Distill; the fair one gives +0.04 [−0.07, +0.15].

## Why

Reasoning models often look as if they know the answer long before they finish writing. Recent work reads
this off in three ways: forcing an early answer ([Lanham et al., 2023](https://arxiv.org/abs/2307.13702);
[Boppana et al., 2026](https://arxiv.org/abs/2603.05488)), the logit lens
([Li et al., 2026](https://arxiv.org/abs/2605.11746)), or probes trained on the answer each trace happened to give
([Zhang et al., 2025](https://arxiv.org/abs/2504.05419); [Cox et al., 2026](https://arxiv.org/abs/2603.01437)).
Each is a proxy for a decision, and [Han et al. (2026)](https://arxiv.org/abs/2611.11892) show such readouts
can track what the model is about to write rather than what it has decided.

The behavioural ground truth is to resample the model from a prefix and see where it goes
([Bigelow et al., 2024](https://arxiv.org/abs/2412.07961); [Bogdan et al., 2025](https://arxiv.org/abs/2506.19143);
[Macar et al., 2025](https://arxiv.org/abs/2510.27484); [Bigelow et al., 2026](https://arxiv.org/abs/2608.19611)).
But resampling studies do not look inside the model, and probing studies do not resample.
[Zur et al. (2025)](https://arxiv.org/abs/2511.04527) linked the two once, on ten multiple-choice questions with a
3B instruction model.

Trajelysis joins them for thinking models on free-form problems: the same cuts are resampled, force-answered and
read out from hidden states. That makes three things measurable that were not:

1. **How long models reason after deciding**, against a behavioural definition of deciding.
2. **Whether proxies agree with behaviour**: forced answers, written answers, and probes trained on realised
   outcomes, each scored against the resampled outcome they stand in for.
3. **What marks a fork**, the step where the futures change, among signals one forward pass can read: how far
   the hidden state moves, how far the probe's forecast jumps, token entropy and surprisal.

## How a run works

```text
prepare   pin the config and dataset                         dataset.jsonl
sample    draw full traces (vLLM or Transformers)            traces/part-*.jsonl
branch    at ~20 sentence-end cuts per trace, draw 16        branches/part-*.jsonl
          continuations and 4 forced answers
capture   one teacher-forced pass per trace: every layer's   capture/states/*.npz
          state at each cut, plus token entropy
analyze   curves, clocks, forks, probes, web bundle          analysis/
```

Every stage is resumable and shardable (`--shard i/n`, one per GPU). `analyze` runs on a laptop from stored
artifacts. Answers are grouped with [math-verify](https://github.com/huggingface/Math-Verify), so `\frac12`,
`0.5` and `\dfrac{1}{2}` count as one outcome. Continuations that run out of budget count as unanswered, not as
another answer.

The probes are ridge regressions, out of fold with folds grouped by problem. They are scored by **AUROC within
problems** and **within-trace R²**, which ignore which problems are hard, against the ceiling that sampling
noise allows, and against baselines on the same folds that use only what is known at the cut: position, token
entropy, and how far forced answers agree.

## Use

```bash
./setup                     # .venv with Transformers; ./setup --gpu adds vLLM
source .venv/bin/activate
trajelysis run configs/smoke.yaml        # Qwen3-0.6B, a few minutes on a laptop
trajelysis web                           # open the analysed runs
```

On a GPU cluster, run the stages one shard per GPU (a Slurm launcher is in `scripts/slurm/`):

```bash
trajelysis prepare configs/qwen3-1.7b-math500.yaml runs/qwen3-1.7b-math500
RUN=runs/qwen3-1.7b-math500 sbatch scripts/slurm/trajelysis.sbatch
trajelysis analyze runs/qwen3-1.7b-math500
trajelysis web runs/qwen3-1.7b-math500 runs/qwen3-8b-math500      # several runs: adds a comparison view
trajelysis figures runs/*/ --out figures                           # paper figures, models overlaid
trajelysis export site/ runs/*/                                    # static site for any host
```

A config names a Hugging Face model, a dataset (or several `sources`), how answers are read (`boxed`,
`numeric`, `choice`, or a `regex`), and the sampling budget. Any causal LM works; set `task.think_end: null`
for models without a reasoning span.

## The viewer

`trajelysis web` serves the analysed runs on your machine and opens them in the browser. It shows one page at a
time; a contents rail lists them, and the left and right arrow keys step through them.

* **Summary**: what the run measured, and each finding's heading as a link.
* **Findings**: one figure or table per page, headed by what it shows, with a numbered caption.
* **Problems**: a sortable table of every problem. A problem's page shows one trace at a time in three views:
  its *futures river* (the share of resampled continuations reaching each answer, with the four clocks, forks,
  phases and token entropy) read cut by cut, its full text split at the cuts, and its path through hidden states.
* **All runs**: the same measurements side by side when the viewer opens several runs.
