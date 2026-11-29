# RegMix data

- `dolma-scored-tokens.json`: clean (Paloma-decontaminated) tokens of each Dolma v1.7
  source over the fragments scored so far, as `s3://mix-and-match/recipes/dolma-v1_7-30b-lance`'s
  compile printed them (estimated from `text_length`, 2026-11-30; 166.7B in all).
  `src.regmix.sample --available` caps by it, for mixtures that must be compiled from
  what is scored now at a given `--final-tokens` (e.g. 150M/30B validation runs). Score more
  fragments to raise it.
- `mixtures-*/`: mixtures written by `src.regmix.sample` (one JSON per mixture, plus
  `mixtures.csv` and `sampling.json` with the sampling settings).
