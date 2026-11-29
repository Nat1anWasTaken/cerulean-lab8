# RegMix data

- `dolma-store-tokens.json`: tokens in each `s3://mix-and-match/sources/dolma-v1_7-{source}-llama3`
  store (summed shard offsets, measured 2026-11-29) times 0.97, a margin for documents the
  Paloma decontamination removes. `src.regmix.sample --available` caps by it, for stage 1's
  150M/30B reference mixtures, which must fit in the existing stores.
- `mixtures-*/`: mixtures written by `src.regmix.sample` (one JSON per mixture, plus
  `mixtures.csv` and `sampling.json` with the sampling settings).
