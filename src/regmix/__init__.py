"""
RegMix (Liu et al. 2024, arXiv 2407.01492) over Dolma v1.7's 19 sources: train many
small proxies on random mixtures (sample.py), fit one regressor per Paloma source on
their val bits per byte, and pick the mixture whose predicted macro is lowest (fit.py)
"""
