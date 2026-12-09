# Datasheet: Public Algorithmic Didactic Contracts Around `@grok` on X (2026)

*Structured following Gebru et al. (2021), "Datasheets for Datasets."*

## 1. Motivation

- **Purpose:** Enable empirical research across the Learning Sciences, Computer-Supported Collaborative Learning (CSCL), Educational Data Mining (EDM), Natural Language Processing (NLP), and Computational Social Science on how public multi-party human–AI interactions construct, breach, and repair epistemic authority.
- **Associated Study:** *Four Tines, Three Handles: Public Algorithmic Didactic Contracts, Refractory Arbiters, and Collective Epistemic Repair Around `@grok` on X*.
- **Sampling Window:** Full calendar year 2026 (January 1 – December 8, 2026).

## 2. Composition & Files

All files in `dataset/` are de-identified and ready for immediate secondary analysis:

| File | Rows / Scope | Description |
|---|---:|---|
| `threads_3vendor_ensemble.csv` | 1,627 threads | Full-year 2026 common three-vendor coded dataset with per-vendor predictions (`gemini-decision-1`, `gpt-6-luna`, `jev-latest`), ensemble majority labels, agreement counts, and mean probabilities across 13 codebook constructs. |
| `turns_ena_200threads_deidentified.csv` | 2,459 focal turns | Turn-level ENA & Markov sub-corpus (100 breached + 100 intact active threads, ≥2 post-`@grok` replies) with 7 binary discourse codes, calibrated probabilities, 8-way `turn_function`, phase tags (`pre_grok`/`grok`/`post_grok`), and hashed pseudonymous speaker IDs (`author_anon_id`). |
| `corpus_manifest_tweet_ids.csv` | 33,564 tweets (1,743 threads) | Complete dehydrated tweet-ID and reply-tree manifest (`tweet_id`, `conversation_id`, `parent_tweet_id`, `stratum`, `domain`, `created_at`, `is_grok`, `has_media`, `author_anon_id`) for external re-hydration. |
| `benchmark_8models_panel_n99.json` | 99 common threads × 8 models | Full cross-vendor, cross-paradigm reliability benchmark comparing 3 System-One calibrated models (`gemini-decision-1`, `gpt-6-luna`, `jev-latest`) against 5 System-Two generative structured judges (`gemini-4-hydrogen`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemma-4-26b-a4b-it`, `gemma-4-31b-it`). |
| `system_one_trio_calibration_N1627.json` | 1,627 threads × 13 codes | Full-corpus Krippendorff's α, pairwise Cohen's κ, Brier scores, Expected Calibration Error (ECE), and confidence-vs-disagreement alignment metrics (Yadav, 2026). |
| `statistical_report_full_study.json` | Summary JSON | Pre-computed χ², Cramér's V, Welch t, Cohen's d, domain summary, and 12-month longitudinal series. |
| `ena_markov_report.json` | Summary JSON | Moving-stanza-window ENA (window = 4, MR1 + SVD2) edge differences, centroid tests, turn-level dual-vendor IRR (`N = 2,454` common turns), and Markov transitions. |

## 3. Collection, Filtering & De-Identification

- **Harvesting:** Public English-language X threads containing `@grok` invocations and verified `@grok` replies collected via `twitterapi.io` across 10 strata: an unfiltered monthly baseline (Jan–Dec), six epistemic domains (STEM/science, health/medicine, history/law/culture, tech/AI/economics, sports/pop culture, satire/memes), and three mechanism-targeted strata (public fact-checking, explanation/sensemaking, cross-domain pushback).
- **Focal Subgraph Extraction:** Viral root threads are pruned to retain the root stimulus, ancestral chain to `@grok` invocations, all `@grok` replies, and all descendant human reactions.
- **Privacy & X Redistribution Compliance:** Raw scraped tweet text and ordinary user handles are **excluded** from the public repository. Non-`@grok` handles are irreversibly hashed (`user_<10-hex>`) using a salted SHA-256 digest while preserving `@grok` identity and thread reply structure. Researchers who require raw post text can re-hydrate `tweet_id`s from `corpus_manifest_tweet_ids.csv` using official X API or `twitterapi.io` endpoints, respecting deleted posts and user privacy.

## 4. Known Limitations & Responsible Use

1. **No Manual Human Gold Standard:** Annotations reflect multi-vendor, cross-paradigm machine consensus (3 System-One calibrated models + 5 System-Two generative judges) rather than blind human annotation. Constructs with low base rates (`produces_absurd_synthesis`, `breach_severity`) exhibit lower nominal Krippendorff's α and should be audited against calibrated confidence scores.
2. **Safety-Filter Attrition:** 113 of 1,743 harvested threads (6.5%) triggered `gemini-decision-1` safety filters (predominantly graphic or violent breaking-news events) and 3 returned transient errors; these 116 threads remain in `corpus_manifest_tweet_ids.csv` but are absent from the `N = 1,627` common three-vendor file.
3. **Observational Design:** Cross-tabulations capture naturally occurring reply-tree associations rather than causal interventions.
4. **Prohibited Uses:** Do not use this dataset to attempt re-identification, harassment, or profiling of individual social media users.

## 5. Licensing

- **Code, Codebooks & Scripts:** MIT License.
- **Derived Annotations, Statistical Tables & Documentation:** CC BY 4.0 (Creative Commons Attribution 4.0 International).
