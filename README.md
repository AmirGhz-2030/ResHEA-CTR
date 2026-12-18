# Cacheable Signed Residual Adaptors for Cold-User LLM-Enhanced CTR Prediction

Official experimental codebase evaluating the final-`ReLU` non-negativity bottleneck in **KAR's Hybrid-Expert Adaptor (`HEA`)** and benchmarking two offline-cacheable (`O(|U| + |I|)`) signed residual adaptors—plain **`LinResHEA`** and gated/normalized **`GNResHEA`**—across **4 CTR backbones** (`DeepFM`, `DCNv2`, `AutoInt`, `DIN`), **2 cold-user datasets** (`MovieLens-1M`, `Amazon Reviews 2023 — Video Games`), **2 LLM knowledge sources** (`GPT-3.5` and local `Gemma 4 E2B`), and **5 fixed random seeds** (`[1234, 2024, 42, 7, 99]`).

---

## Key Verified Findings

All locked metrics live in [`reports/metrics/`](reports/metrics/) and are audited against all 320 raw `.npy` test predictions (`max_err = 5.00e-07`, zero user overlap, zero prompt-target leakage):

- **Breaking KAR's `ReLU` Bottleneck:** Adding a signed residual highway (`LinResHEA` / `GNResHEA`) improves 5-seed mean Test AUC over `KAR` on **10/10** active cells (`DeepFM`, `DCNv2`, `DIN` on `ML-1M`; all 4 backbones on `Amazon VG`). Under **Paired User-Cluster Bootstrap (`B = 2,000`) + Holm-Bonferroni**, `GNResHEA` significantly outperforms `KAR` on **5/12** cells (`7/12` raw 95% cluster CI, `0` losses), compared to **1/12** (`5/12` raw CI) for plain `LinResHEA`. Direct `GNResHEA` vs. `LinResHEA` differences favor `GNResHEA` on `ML-1M` (3/12 raw 95% CI, strongest on `DIN` at `+0.0016` AUC) but are not significant after 12-way Holm-Bonferroni correction.
- **Local Free LLM Parity:** With `GNResHEA`, a local 2B-parameter model (**`Gemma 4 E2B`**) matches paid **`GPT-3.5` + `KAR`** statistically across all 4 `ML-1M` backbones (including `AutoInt`, zero significant loss) and is numerically higher on all 3 active backbones (`DIN`: `0.7980` vs. `0.7962`, `5/5` seed wins).
- **Pareto Serving Efficiency (`O(|U| + |I|)` Detachment):** Detaching `GNResHEA` offline matches online predictions to `2.38e-07`, cuts serving latency by **`3.42×`** (`0.819 ms` vs. `2.803 ms` per batch of 512 on RTX 3070 Laptop GPU; `1.18×` of ID-only `Base`), uses **32× smaller cache** (`1.25 MB` vs. `39.93 MB`), and requires **4× fewer online parameters** (`184K` vs. `730K`) than online `FLIP`-style fusion while tying statistically on `9/12` cells after Holm-Bonferroni.
- **Causality & Scaling:** Replacing real LLM vectors with `zero`, `noise`, or `shuffled` vectors collapses `GNResHEA` back to `Base` with identical parameter count. Scaling embeddings from `MiniLM (384D)` to `ModernBERT (1024D)` favors `GNResHEA` over `KAR` on **8/8** cells.

---

## Repository Structure

```text
ResHEA-CTR/
├── notebooks/
│   ├── 01_data_splits_and_embeddings.ipynb   # 80/10/10 cold-user splits & 14 cached .pt embeddings
│   ├── 02_kar_vs_gnreshea_main.ipynb         # 220 runs: Base, KAR, LinResHEA, GNResHEA (5 seeds)
│   ├── 03_competing_ctr_baselines.ipynb      # 100 runs: LLaCTR (zero-shot) & FLIP-style (5 seeds)
│   ├── 04_ablations_and_efficiency.ipynb     # 120 ablation runs (3 seeds) + GPU latency/cache audit
│   └── 05_stats_and_audit.ipynb              # 80 User-Cluster Bootstrap tests + Zero-Drift audit
├── scripts/
│   └── extract_gemma_knowledge.py            # Offline Gemma 4 E2B generation script (local endpoint)
├── reports/metrics/                          # Locked Phase 1–5 JSON summaries & per-seed CSVs
├── artifacts/splits/                         # Locked cold-user split manifests (zero overlap)
├── requirements.txt
└── LICENSE
```

*(Raw datasets, pretrained weights, `.pt` caches, and `.npy`/`.json` prediction dumps are intentionally git-ignored via `.gitignore` for size and licensing; they must be downloaded/placed locally before re-running the notebooks end-to-end.)*

---

## Setup

**Tested environment:** Python `3.11`, PyTorch `2.5.1+cu121`, NVIDIA GeForce RTX 3070 Laptop GPU (8 GB VRAM).

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Required Raw Data & Pretrained Encoders

Place raw files under `data/raw/` and local encoder weights under `models/` before running Notebook 01:

```text
data/raw/
├── ml-1m/                       # MovieLens-1M: movies.dat, ratings.dat, users.dat
├── amazon_vg_2023/              # Amazon Reviews 2023 Video Games: Video_Games.csv, meta_Video_Games.jsonl.gz
└── knowledge/
    ├── ml1m_official/           # Official KAR GPT-3.5 files: begin_index.json, user.klg, item.klg
    ├── ml1m_gemma/              # Local Gemma 4 E2B knowledge: user.klg, item.klg
    └── amz_gemma/               # Local Gemma 4 E2B knowledge: user.klg, item.klg

models/
└── modernbert_embed_large/      # lightonai/modernbert-embed-large (1024D)
```

- **Datasets:** [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/), [Amazon Reviews 2023 (Video Games)](https://amazon-reviews-2023.github.io/), and the official `ml1m_official` GPT-3.5 knowledge files from [KAR](https://github.com/YunjiaXi/Open-World-Knowledge-Augmented-Recommendation).
- **Pretrained Encoders & Local LLM:** [`lightonai/modernbert-embed-large`](https://huggingface.co/lightonai/modernbert-embed-large) (`1024D`), [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (`384D`, auto-downloaded in Notebook 01), and [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) (served locally via `gemma-4-E2B-it-Q8_0.gguf`, using `--model google/gemma-4-e2b` in `scripts/extract_gemma_knowledge.py` for optional `.klg` regeneration):
  ```bash
  python scripts/extract_gemma_knowledge.py --dataset ml1m --endpoint http://127.0.0.1:1234/v1/chat/completions
  python scripts/extract_gemma_knowledge.py --dataset amazon_vg --endpoint http://127.0.0.1:1234/v1/chat/completions
  ```

---

## Reproducing All Experiments

Run the 5 notebooks sequentially (all training notebooks support **Auto-Resume** via saved `.npy` / `.json` files in `artifacts/predictions/`):

| Step | Notebook | Runs | Locked Output |
| :--- | :--- | :---: | :--- |
| 1 | `notebooks/01_data_splits_and_embeddings.ipynb` | — | `reports/metrics/phase1_data_summary.json` |
| 2 | `notebooks/02_kar_vs_gnreshea_main.ipynb` | 220 | `reports/metrics/phase2_main_summary.json`, `phase2_per_seed.csv` |
| 3 | `notebooks/03_competing_ctr_baselines.ipynb` | 100 | `reports/metrics/phase3_baselines_summary.json`, `phase3_per_seed.csv` |
| 4 | `notebooks/04_ablations_and_efficiency.ipynb` | 120 + latency | `reports/metrics/phase4_ablation_efficiency_summary.json` |
| 5 | `notebooks/05_stats_and_audit.ipynb` | 80 tests | `reports/metrics/phase5_stats_audit_summary.json` |

---

## Methodological & Implementation Notes

- **Leak-Free Splits:** Both datasets use a single deterministic shuffle (`seed=1234`) to form strict **80/10/10 user-disjoint** train/val/test splits (`0` user overlap, `0` prompt-target overlap). Unlike official KAR's `preprocess_ml-1m.py` (two sequential shuffles, 90/10 split), our split isolates a dedicated validation set for strict `val_auc` early stopping with zero test peeking.
- **Backbone Alignment:** All model definitions are implemented directly inside the notebooks (upstream repositories are external references and not vendored in this repo). `HEA` matches upstream KAR's `RS/layers.py`, and the 4 CTR backbones follow upstream KAR's `RS/models.py` with three explicit details: masked history mean (excluding zero padding), per-dimension `BatchNorm1d` `Dice`, and `AutoInt` with `2×32` heads instead of `1×64`.
- **Competing Baseline Scope:** `LLaCTR` implements the `FRE` + `FIE` equations from upstream LLaCTR's `DeepFM.py` (L75–109) using 5 zero-shot ModernBERT field embeddings (without LoRA `train_emb.py`). `FLIP`-style adaptation applies 2-stage alignment (`L_ICL + L_MTM + L_MLM` via MSE feature reconstruction) and 3-term BCE fusion with `sigmoid(alpha)` on the same frozen KAR semantic embeddings rather than fine-tuning a PLM end-to-end on raw text.
- **Diagnostics & Separation:** Phase 4 ablations use 3 seeds (`[1234, 2024, 42]`) in `AblationCTRModel` and are reported separately from Phase 2's 5-seed benchmark. `Amazon VG` `GAUC` is excluded from ranking claims due to a verified short-sequence protocol artifact (`4.5` rows/user, where a trivial history-mean heuristic gets `AUC = 0.7489` but `GAUC = 0.2632`). Per-model GPU VRAM is omitted from the latency table because benchmarked models share one resident GPU session.

---

## Upstream Repositories & Acknowledgements

Our implementations and comparisons build directly on the following official open-source repositories:

- **KAR (RecSys '24 / ACM TORS '26):** [YunjiaXi/Open-World-Knowledge-Augmented-Recommendation](https://github.com/YunjiaXi/Open-World-Knowledge-Augmented-Recommendation) (`HEA` adaptor, CTR backbones, and `ML-1M` GPT-3.5 knowledge files)
- **FLIP (RecSys '24):** [justarter/FLIP](https://github.com/justarter/FLIP) (2-stage alignment and logit-fusion paradigm adapted to frozen embeddings)
- **LLaCTR (WWW '26):** [istarryn/LLaCTR](https://github.com/istarryn/LLaCTR) (`FRE` + `FIE` field-level enhancement equations)

---

## License

See [`LICENSE`](LICENSE).
