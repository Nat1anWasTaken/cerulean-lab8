# RegMix data

- `dolma-scored-tokens.json`: clean (Paloma-decontaminated) tokens of each Dolma v1.7
  source over the fragments scored so far, as `s3://mix-and-match/recipes/dolma-v1_7-30b-lance`'s
  compile printed them (estimated from `text_length`, 2026-11-30; 166.7B in all).
  `src.regmix.sample --available` caps by it, for mixtures that must be compiled from
  what is scored now at a given `--final-tokens` (e.g. 150M/30B validation runs). Score more
  fragments to raise it.
- `mixtures-*/`: mixtures written by `src.regmix.sample` (one JSON per mixture, plus
  `mixtures.csv` and `sampling.json` with the sampling settings).
- `fit-a/`: mixtures picked from the `mixtures-a` proxies (`regmix-150m-1b-*`) by
  `fit-a/make_fit_a.py`: `fit` (mean of the 100 of 1M sampled mixtures the per-target
  LightGBM regressors predict lowest), `fit-code5` (`fit` with starcoder set to 5%, the
  mixture of the final 1B runs `regmix-1b-30b-fit-code5-trunk` and
  `regmix-1b-7.5b-fit-code5-branch8586`), `top20` (mean of the 20 best proxies) and `olmo`.
  Run from the repo root with the proxies' logs in `logs/`.
- `analysis/`: one-off analyses of the proxies (`analyze.py`: per-source correlations, top
  mixtures, seed spread; `top.py`: out-of-fold accuracy of the regressors on the best mixtures).
- `runs/`: the sbatch commands that compiled the `fit-a` recipes (`compile-m5.sbatch`, 5%
  margin) and trained the 150M validation runs on them, kept as a record; their node
  excludes and job dependencies are from 2026-11-30/12-01.
