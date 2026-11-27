"""
PreSelect (Shum et al., 2025, arXiv:2503.00808) with Paloma as the target: our own
predictive-strength classifier, trained on Dolma v1.7 documents whose losses rank a pool
of public models the way their Paloma val bits per byte does.

    sample.py         a sample of each source's clean documents, with their text
    score_models.py   one model: its Paloma val scores and every sampled document's loss
    labels.py         predictive strength, per-source positives/negatives, fastText
"""
