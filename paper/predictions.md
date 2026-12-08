# Predictions, written before any multi-item result was analysed

Recorded 2026-12-07 17:02 CET, while the first runs were still branching. Only the 3-trace smoke run had been seen.

1. Settled precedes Written: median (written − settled) > 0.2 of reasoning on MATH-500 levels 3–5.
2. A large share of reasoning tokens is *computing* (settled, not yet known); prior "performative" estimates that
   use forced answers or probes alone overstate how much reasoning is theatre in the "known" sense, and
   understate how much is decided.
3. Forced answers are poor proxies early: JS(forced, resampled) is high in the first decile and falls late.
4. Hidden-state probes forecast commitment beyond text features, including on cuts where the answer is at
   least a full step from being written (within-trace R², latent > text on that subset).
5. Probes trained on resampled values beat probes trained on realised outcomes, most clearly with few
   training problems.
6. The jump in the probe's forecast marks forks better than token entropy (length-matched AUROC).

Any of these may fail; failures will be reported with the checks run.
