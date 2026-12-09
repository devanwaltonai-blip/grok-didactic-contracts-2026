# 🍴 Four Tines, Three Handles: Public Algorithmic Didactic Contracts Dataset (`@grok` on X, 2026)

[![Interactive Dataset Website](https://img.shields.io/badge/Interactive_Website-GitHub_Pages-0F4D92?style=for-the-badge)](https://devanwaltonai-blip.github.io/grok-didactic-contracts-2026/)
[![Dataset License: CC BY 4.0](https://img.shields.io/badge/Dataset-CC_BY_4.0-2B7A4B?style=for-the-badge)](https://creativecommons.org/licenses/by/4.0/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-EAB308?style=for-the-badge)](LICENSE)

> **Explore the interactive dataset portal, case-study replays, live filterable thread browser, and 6 research recipes:**
> 👉 **[https://devanwaltonai-blip.github.io/grok-didactic-contracts-2026/](https://devanwaltonai-blip.github.io/grok-didactic-contracts-2026/)**

---

## Overview

When X users summon `@grok` inside a public reply tree, human–AI dialogue unfolds in front of ratified overhearers who can audit the answer, supply counter-evidence, or turn a bot hallucination into ironic spectacle. This repository releases the de-identified full-year 2026 dataset, deductive codebook, multi-vendor calibrated coding harness, Epistemic Network Analysis (ENA) & Markov turn corpus, and reproducible figure scripts accompanying:

> ***Four Tines, Three Handles: Public Algorithmic Didactic Contracts, Refractory Arbiters, and Collective Epistemic Repair Around `@grok` on X***

![Domain Stratification and Anti-Topaze Refractory Arbiter](figures/pub/fig1_domain_and_anti_topaze.png)

### Key Corpus Numbers
- **1,743 matured multi-turn X threads** spanning all 12 months of 2026 (**33,564 posts**; **80.4% multimodal**) across 10 sampling strata (including an unbiased monthly baseline and 6 epistemic domains).
- **1,627 three-vendor coded threads** scored independently by three zero-output-token calibrated decision models: **Google `gemini-decision-1`**, **OpenAI `gpt-6-luna`**, and **TypeSafe `jev-latest`**.
- **200 active threads (2,459 focal turns)** dual-coded by Google and OpenAI for moving-stanza-window **Epistemic Network Analysis (ENA)** and order-1 **Markov trajectory modeling**.
- **8-model, 3-vendor cross-paradigm benchmark (`n = 99`)** comparing 3 System-One calibrated decision models against 5 System-Two generative structured judges (`gemini-4-hydrogen`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemma-4-26b-a4b-it`, `gemma-4-31b-it`).

---

## Dataset Contents (`dataset/`)

All public files are ethically de-identified (zero raw scraped tweet text; non-`@grok` handles irreversibly hashed via salted SHA-256). See [`dataset/DATASHEET.md`](dataset/DATASHEET.md) for the complete Gebru et al. datasheet, schema, and hydration instructions.

| File | Scope | Description |
|---|---:|---|
| [`dataset/threads_3vendor_ensemble.csv`](dataset/threads_3vendor_ensemble.csv) | 1,627 rows × 98 cols | Full-year 2026 thread-level annotations across all 3 vendors + ensemble labels, agreement counts & probabilities. |
| [`dataset/turns_ena_200threads_deidentified.csv`](dataset/turns_ena_200threads_deidentified.csv) | 2,459 rows × 25 cols | Turn-level ENA binary codes, probabilities, 8-way Markov `turn_function`, phase tags, and hashed speaker IDs. |
| [`dataset/corpus_manifest_tweet_ids.csv`](dataset/corpus_manifest_tweet_ids.csv) | 33,564 rows | Dehydrated manifest of all harvested `tweet_id`s, `conversation_id`s, parent pointers, strata, and timestamps for external re-hydration. |
| [`dataset/benchmark_8models_panel_n99.json`](dataset/benchmark_8models_panel_n99.json) | 99 threads × 8 models | Krippendorff's α, pairwise Cohen's κ, Brier scores, ECE, and confidence-vs-disagreement alignment. |
| [`dataset/system_one_trio_calibration_N1627.json`](dataset/system_one_trio_calibration_N1627.json) | 1,627 threads × 13 codes | Full-corpus cross-vendor calibration verifying 13/13 Yadav (2026) uncertainty–disagreement alignment. |
| [`dataset/statistical_report_full_study.json`](dataset/statistical_report_full_study.json) | Summary | Pre-computed H1–H6 χ², Cramér's V, Welch t, Cohen's d, domain summary, and 12-month trend. |
| [`dataset/ena_markov_report.json`](dataset/ena_markov_report.json) | Summary | Moving-stanza ENA edge weights, MR1/SVD2 centroids, turn-level dual-vendor IRR, and Markov transitions. |

---

## Quickstart (Secondary Analysis — No API Keys Required)

```python
import pandas as pd

threads = pd.read_csv("dataset/threads_3vendor_ensemble.csv")
turns   = pd.read_csv("dataset/turns_ena_200threads_deidentified.csv")

# 1. Breach rates by epistemic domain (χ² = 103.64, p < .001)
print((threads.groupby("domain")["is_breach_ens"].mean() * 100).sort_values(ascending=False).round(1))

# 2. The "Anti-Topaze" Refractory Arbiter (n = 152 Topaze-nudged threads)
topaze = threads[threads["topaze_nudging_present_ens"] == "yes"]
print((topaze["arbiter_authority_management_ens"].value_counts(normalize=True) * 100).round(1))
```

## Running the Automated Coding Harness (`src/grok_didactic/`)

To harvest new threads or extend `codebooks/didactic_contract_v2.yaml` with your own constructs:

```bash
python -m venv .venv
pip install -e ".[dev]"
cp .env.example .env  # Add GEMINI_API_KEY, TWITTERAPI_IO_KEY, OPENAI_API_KEY, TYPESAFE_API_KEY
pytest -v             # Runs offline unit test suite (8/8 passing)
```

---

## Repository Structure

```text
├── dataset/                # De-identified CSV/JSON dataset release & DATASHEET.md
├── docs/                   # GitHub Pages interactive research portal (index.html, assets/, data/)
├── codebooks/              # SHA-256 versioned YAML codebooks (didactic_contract_v2.yaml)
├── figures/pub/            # Publication-ready 300-DPI PNG & vector PDF figures (figures4papers style)
├── src/grok_didactic/      # Modular Python harvesting, Decisions API, multi-model, and ENA package
├── scripts/                # Statistical analysis, ENA/Markov, export, and figure generation scripts
├── tests/                  # Offline unit test suite
├── .env.example            # Safe placeholder environment variables
└── LICENSE                 # MIT (code) + CC BY 4.0 (dataset annotations & docs)
```

## Citation & License

- **Code, Codebooks & Scripts:** MIT License
- **Derived Dataset Annotations, Figures & Documentation:** CC BY 4.0

```bibtex
@misc{four_tines_three_handles_2026,
  title  = {Four Tines, Three Handles: Public Algorithmic Didactic Contracts,
            Refractory Arbiters, and Collective Epistemic Repair Around @grok on X},
  year   = {2026},
  note   = {Dataset, Codebook v2.0, ENA/Markov Turns, and 8-Model Calibrated Benchmark},
  url    = {https://github.com/devanwaltonai-blip/grok-didactic-contracts-2026}
}
```
