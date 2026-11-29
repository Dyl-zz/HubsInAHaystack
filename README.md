# Hubs in the Haystack

Does correcting hubness improve what a vector search system retrieves, and what does it cost an HNSW index?

Setup: `python3 -m venv ~/venvs/hubs && ~/venvs/hubs/bin/pip install -r requirements.txt`

| File | What it does | Status |
|---|---|---|
| `hubness.py` | kNN, k-occurrence, hubness report (Definition 1), LID MLE, anisotropy, centering, CSLS-doc (+ inner-product augmentation), mutual proximity, nDCG/Recall, paired bootstrap, FAISS HNSW sweep, HNSW base-graph hubness. `python hubness.py` runs a smoke test. | Done |
| `exp1_synthetic.py` | Experiment 1, noise-free arm → `exp1_results.json` | Done |
| `exp1_noise_arm.py` | Experiment 1, noisy arm → `exp1_noise_results.json` | Done |
| `plot_exp1.py` | Experiment 1 figures → `figures/exp1_noise_free.png`, `figures/exp1_noisy.png` | Done |
| `exp2_audit.py` | BEIR hubness audit + per-query features | To write |
| `exp3_corrections.py` | Corrections scored on nDCG@10 / Recall@100 | To write |
| `exp4_hnsw.py` | HNSW efSearch sweeps, MP rerank, Pareto plots | To write |
# HubsInAHaystack
