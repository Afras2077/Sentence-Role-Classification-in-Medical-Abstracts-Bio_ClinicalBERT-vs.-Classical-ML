# Sentence Role Classification in Medical Abstracts

**Bio_ClinicalBERT, PubMedBERT, and classical machine learning on PubMed 20k RCT**

This project labels each sentence in a randomized trial abstract as **Background**, **Objective**, **Methods**, **Results**, or **Conclusions**. It benchmarks biomedical transformers against classical models and makes their predictions available side by side in an interactive website.

The released **PubMedBERT model with position prompts and class-weighted loss** reached **91.41% accuracy** and **0.8702 macro-F1** on **30,135 held-out sentences**. That was **4.07 macro-F1 points** above the strongest classical configuration in the study, logistic regression with positional features. [Final report](docs/F26-07.pdf)

**F26-07 · AI2002 Artificial Intelligence · Research & Development**\
Department of Data Science, National University of Computer and Emerging Sciences\
**Team** Azan Wasty (24L-2557), Nauman Iqbal (24L-2565), and Afras Shahnawaz (24L-2547)\
**Instructor** Hajra Waheed

[GitHub repository](https://github.com/Afras2077/Sentence-Role-Classification-in-Medical-Abstracts-Bio_ClinicalBERT-vs.-Classical-ML) · [Final report](docs/F26-07.pdf)

## Contents

- [Project overview and research questions](#project-overview-and-research-questions)
- [Interactive website](#interactive-website)
- [Dataset and methodology](#dataset-and-methodology)
- [Held-out benchmark](#held-out-benchmark)
- [Error analysis and limitations](#error-analysis-and-limitations)
- [Future work on evidence retrieval](#future-work-on-evidence-retrieval)
- [Implementation challenges](#implementation-challenges)
- [Reproduce the experiments](#reproduce-the-experiments)
- [Repository guide](#repository-guide)
- [Submission files](#submission-files)
- [References](#references)

## Project overview and research questions

Randomized controlled trial abstracts often contain study rationale, design, and findings in a single block of text. Sentence-role classification makes that structure explicit and helps readers locate the evidence they need.

| Role | Meaning |
| --- | --- |
| `BACKGROUND` | Context, epidemiology, and the study rationale. |
| `OBJECTIVE` | The study aim, hypothesis, or endpoint. |
| `METHODS` | Trial design, participants, interventions, and analysis. |
| `RESULTS` | Observed outcomes, effect sizes, and statistical results. |
| `CONCLUSIONS` | Interpretation, implications, and directions for further research. |

1. How accurately can classical TF-IDF models classify sentence roles from text?
2. How do biomedical transformers and models with positional features compare on the same held-out abstracts?
3. How do training time, prediction latency, and hardware requirements differ across the models?

## Interactive website

The Vercel website walks through the model pipeline and presents the study results, including per-role metrics and a confusion matrix explorer. In **Try the model**, paste an abstract or load a fictional example, then select **Classify abstract**.

Each sentence gets a predicted role and score from PubMedBERT, both logistic regression models, XGBoost, and Random Forest. The built-in examples include reference labels and a count of correct predictions for each model. The held-out macro-F1 scores in the table provide a comparison across the full test split.

| Website component | What it runs |
| --- | --- |
| `/api/classify` | Sends each sentence with its position prompt to the fine-tuned PubMedBERT model. [Hugging Face Space](https://huggingface.co/spaces/CoderGamax/medical-abstract-api) |
| `/api/baselines` | Runs the four classical models on CPU in a Vercel Python function. The function loads the fitted weights and vectorizers from `models/classical/demo.joblib`. [Function source](api/baselines.py) |

The website reports the PubMedBERT benchmark score and the scores measured for the bundled classical models on the same test split. The deployed XGBoost variant uses 18,000 stratified training sentences, 40 boosting rounds, and 32 histogram bins. Its held-out macro-F1 is **0.6494**. The study's XGBoost configuration used the full training split and 300 rounds. [Demo training script](scripts/train_demo_models.py)

## Dataset and methodology

The study uses the original-number version of **PubMed 20k RCT**. The train, validation, and test splits are disjoint by abstract. The parser normalizes whitespace and preserves punctuation, numbers, and percentages. Methods and Results account for about 65% of training sentences, so macro-F1 is the primary metric and gives each role equal weight. [Dataset splits](pubmed-rct/PubMed_20k_RCT) · [Dataset paper](https://arxiv.org/abs/1710.06071)

| Split | Abstracts | Sentences |
| --- | ---: | ---: |
| Train | 15,000 | 180,040 |
| Validation | 2,500 | 30,212 |
| Test | 2,500 | 30,135 |

### Training label distribution

| Role | Sentences | Share |
| --- | ---: | ---: |
| Methods | 59,353 | 33.0% |
| Results | 57,953 | 32.2% |
| Conclusions | 27,168 | 15.1% |
| Background | 21,727 | 12.1% |
| Objective | 13,839 | 7.7% |

### Model configurations

- **Classical baselines.** SGD logistic regression uses up to 200,000 TF-IDF unigram and bigram features. Random Forest and XGBoost use up to 20,000. A second logistic regression model adds 14 features for position deciles, sentence boundaries, numeric content, and sentence length. [Feature engineering](src/features/feature_engineering.py) · [Classical training pipeline](src/models/classical/train_classical.py)
- **Transformer baseline.** Bio_ClinicalBERT was fine-tuned on sentence text with a maximum sequence length of 128 tokens. [Phase 3 notebook](notebooks/F26-07.ipynb)
- **Final transformer.** The PubMedBERT configuration adds a `[LINE i OF N] [PCT p%]` prefix and uses inverse-frequency class weights in the training loss. The position prefix uses a zero-based sentence index. [Phase 4 notebook](notebooks/F26_07_improved_transformer.ipynb) · [Fine-tuned checkpoint](https://huggingface.co/CoderGamax/medical-paper-abstract-classifier)

The classical vectorizers use sublinear term-frequency scaling and a minimum document frequency of three. Logistic regression uses log loss, L2 regularization with `alpha=2e-6`, balanced class weights, and up to 30 epochs. Random Forest uses 100 trees with a minimum of three samples per leaf. The study's XGBoost configuration uses 300 rounds, depth six, a learning rate of 0.2, and row and feature sampling rates of 0.8 and 0.5. [Training pipeline](src/models/classical/train_classical.py)

The transformer experiments use a training batch size of 32, five epochs, a learning rate of `2e-5`, and mixed-precision training on a Tesla T4. The baseline is Bio_ClinicalBERT, which draws on PubMed and MIMIC-III clinical notes. The final configuration uses the abstract-pretrained PubMedBERT backbone and weights each role's loss by the inverse of its training frequency. [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) · [PubMedBERT](https://huggingface.co/microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract)

## Held-out benchmark

The released weights come from the **second run** (0.9141 accuracy, 0.8702 macro-F1). The original Phase 4 CSVs in `results/metrics/` and `results/live_*.csv` record the **first run** (0.9143 accuracy, 0.8705 macro-F1). [Released-run metrics](results/released_run/) · [First-run comparison CSV](results/metrics/phase4_comparison_benchmark.csv)

| Study model | Accuracy | Weighted F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| **PubMedBERT + position + class weights** | **0.9141** | **0.9135** | **0.8702** |
| Logistic regression + position | 0.8792 | 0.8788 | 0.8295 |
| Bio_ClinicalBERT, text only | 0.8698 | 0.8689 | 0.8143 |
| Logistic regression, text only | 0.8236 | 0.8232 | 0.7630 |
| XGBoost, text only | 0.7862 | 0.7891 | 0.7305 |
| Random Forest, text only | 0.7722 | 0.7726 | 0.7135 |

Adding positional features raised logistic regression's macro-F1 by **6.65 points**. Positional logistic regression scored **1.52 points** above text-only Bio_ClinicalBERT. The released PubMedBERT model improved on Bio_ClinicalBERT by **5.59 points**. The Phase 3 report also compares text-only models using McNemar's exact test and a paired bootstrap that resamples abstracts. [Phase 3 report](results/reports/phase3_summary_report.md) · [First-run Phase 4 report](results/reports/phase4_live_evaluation_report.md)

| PubMedBERT role | Precision | Recall | F1 | Test sentences |
| --- | ---: | ---: | ---: | ---: |
| Background | 0.7755 | 0.8451 | 0.8088 | 3,621 |
| Objective | 0.7416 | 0.6494 | 0.6924 | 2,333 |
| Methods | 0.9429 | 0.9703 | 0.9564 | 9,897 |
| Results | 0.9705 | 0.9226 | 0.9460 | 9,713 |
| Conclusions | 0.9319 | 0.9639 | 0.9476 | 4,571 |

### Agreement, validation scores, and runtime

| Study model | Cohen's kappa | Validation macro-F1 | Training time (s) | Inference (s per 1,000 sentences) | Reported hardware |
| --- | ---: | ---: | ---: | ---: | --- |
| PubMedBERT + position + class weights | 0.8847 | 0.8692 | 4,461.6 | 1.445 | Tesla T4 |
| Logistic regression + position | 0.8378 | 0.8329 | 11.7 | 0.073 | CPU |
| Bio_ClinicalBERT, text only | 0.8247 | 0.8253 | 4,999.7 | 1.656 | Tesla T4 |
| Logistic regression, text only | 0.7630 | 0.7733 | 9.3 | 0.073 | CPU |
| XGBoost, text only | 0.7149 | 0.7392 | 78.6 | 0.045 | CPU |
| Random Forest, text only | 0.6946 | 0.7230 | 159.8 | 0.067 | CPU |

These timings come from the research runs and reflect their recorded hardware. [Final report](docs/F26-07.pdf)

### Phase 3 per-role results and significance tests

| Role | Logistic regression F1 | Bio_ClinicalBERT precision | Bio_ClinicalBERT recall | Bio_ClinicalBERT F1 | F1 gain for the released model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Background | 0.655 | 0.701 | 0.752 | 0.726 | +0.0828 |
| Objective | 0.614 | 0.699 | 0.614 | 0.654 | +0.0384 |
| Methods | 0.904 | 0.927 | 0.950 | 0.938 | +0.0184 |
| Results | 0.885 | 0.917 | 0.923 | 0.920 | +0.0260 |
| Conclusions | 0.757 | 0.863 | 0.807 | 0.834 | +0.1136 |

The Phase 3 significance tests compare text-only Bio_ClinicalBERT with each text-only classical baseline. The tests use 1,000 abstract-level bootstrap resamples and a Bonferroni threshold of 0.0167 for the three McNemar comparisons. [Per-role metrics](results/metrics/phase3_per_class_metrics.csv) · [Significance results](results/metrics/phase3_significance.csv)

| Text-only baseline | Bio_ClinicalBERT macro-F1 gain | 95% bootstrap interval | Baseline alone correct | Bio_ClinicalBERT alone correct | McNemar p-value |
| --- | ---: | --- | ---: | ---: | ---: |
| Logistic regression | +0.0512 | [+0.0456, +0.0570] | 1,046 | 2,439 | 2.3e-126 |
| XGBoost | +0.0838 | [+0.0775, +0.0898] | 1,092 | 3,611 | 5.0e-311 |
| Random Forest | +0.1008 | [+0.0943, +0.1070] | 1,078 | 4,020 | <1e-300 |

## Error analysis and limitations

The released model classified **27,545** of 30,135 test sentences correctly. Its most common errors were **Objective → Background** (760 sentences) and **Background → Objective** (477), together accounting for **47.8%** of all errors. Accuracy was **78.88%** in the first position decile and **98.18%** in the last. Across sentence-length quartiles, accuracy ranged from **90.62% to 92.32%**. The Phase 5 notebook records the earlier diagnostic run. [Phase 5 notebook](notebooks/F26_07_phase_5.ipynb) · [Released confusion matrix](results/released_run/confusion_matrix.csv) · [Position analysis](results/released_run/live_error_analysis_position.csv) · [Length analysis](results/released_run/live_error_analysis_length.csv)

The evaluation covers held-out abstracts from PubMed 20k RCT. The two runs used the same training seed. PubMedBERT, position prompts, and class weighting changed together, so the measured gain describes the combined configuration. One application for literature review is grouping reported outcomes separately from descriptions of study design. [Final report](docs/F26-07.pdf)

### Confusion patterns and subgroup results

The final report counts 2,590 errors, compared with 3,923 for the Phase 3 text-only transformer, a reduction of 1,333 errors (34.0%). Other frequent errors were Results → Methods (441), Results → Conclusions (303), Methods → Results (148), and Conclusions → Results (114). [Final report](docs/F26-07.pdf)

| Abstract position decile | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 78.88% | 84.44% | 90.55% | 93.36% | 95.68% | 97.22% | 95.89% | 92.73% | 93.60% | 98.18% |

| Sentence length quartile | Characters | Accuracy |
| --- | --- | ---: |
| Q1 | At most 96 | 91.67% |
| Q2 | 97–138 | 91.01% |
| Q3 | 139–190 | 90.62% |
| Q4 | At least 191 | 92.32% |

The subgroup audit measured Objective recall at 0.6494 and Methods recall at 0.9703, a recall ratio of 0.6693. Accuracy at the abstract boundaries was 85.17% and accuracy in the interior was 93.03%, a ratio of 0.9155. The shortest and longest sentence quartiles differed by 0.65 accuracy points. [Released-run audit](results/released_run/live_fairness_audit.csv)

## Future work on evidence retrieval

Sentence roles could help retrieval systems group text into evidence units, distinguish trial findings from background, and select Results and Conclusions sentences for review. A follow-up study could compare role-aware and standard retrieval and measure the effect on evidence coverage and factual grounding. [Final report](docs/F26-07.pdf)

## Implementation challenges

- **GPU memory.** The transformer runs used mixed precision and dynamic batch padding to fit on a Tesla T4.
- **Class imbalance.** Inverse-frequency weights increased the training loss contribution of less frequent roles such as Objective.
- **Evaluation leakage.** Train, validation, and test sets were kept disjoint by abstract.
- **Label ambiguity.** Trial aims sometimes read like background, and numeric details can describe either methods or results.

## Reproduce the experiments

From the repository root, install the research dependencies with `python -m pip install -r requirements.txt`. The transformer notebooks were run on a Tesla T4 GPU. The repository contains the raw splits under `pubmed-rct/PubMed_20k_RCT/`.

### Setup

Use Python 3.12 and clone the repository. The submission is on the default branch, `main`.

```bash
git clone https://github.com/Afras2077/Sentence-Role-Classification-in-Medical-Abstracts-Bio_ClinicalBERT-vs.-Classical-ML.git medical-abstracts
cd medical-abstracts
python -m venv .venv
```

Activate the environment with `\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install the research dependencies.

```bash
python -m pip install -r requirements.txt
```

### Usage

Use [Try the model](#interactive-website) for interactive predictions. To reproduce the experiments, open the notebook for the relevant phase or use the Phase 4 command below. The transformer notebooks were run on a Tesla T4 GPU. The raw splits are included under `pubmed-rct/PubMed_20k_RCT/`.

| Notebook | Purpose |
| --- | --- |
| [Dataset exploration](notebooks/01_data_exploration.ipynb) | Explore abstract lengths, role frequencies, and sentence positions. |
| [Phase 3 models and significance tests](notebooks/F26-07.ipynb) | Fit the classical baselines and Bio_ClinicalBERT and compare their test performance. |
| [Phase 4 PubMedBERT training](notebooks/F26_07_improved_transformer.ipynb) | Fine-tune the final configuration, export its weights and metrics, and verify that reloading preserves predictions. |
| [Phase 5 diagnostic figures](notebooks/F26_07_phase_5.ipynb) | Examine confusion pairs, position, sentence length, and per-role performance. |

The Phase 4 command-line entry point accepts paths to the included splits.

```bash
python -m scripts.train_and_evaluate_phase4 \
  --train_path pubmed-rct/PubMed_20k_RCT/train.txt \
  --dev_path pubmed-rct/PubMed_20k_RCT/dev.txt \
  --test_path pubmed-rct/PubMed_20k_RCT/test.txt
```

Run `python -m scripts.train_demo_models` to rebuild the website's classical model bundle. Run `python -m pytest -q` to run the project tests.

### Preprocessing and classical benchmarks

The modular parser reads the included PubMed RCT files into data frames with the sentence text, role, and position. The Phase 3 notebook shows how to fit and evaluate the classical baselines. For a script-based run, call `train_classical_pipeline` with the three parsed splits and `LABEL2ID`. The fitted weights and vectorizers are saved under `models/classical/`. [Parser](src/data/preprocess.py) · [Classical training script](src/models/classical/train_classical.py) · [Phase 3 notebook](notebooks/F26-07.ipynb)

## Repository guide

| Path | Contents |
| --- | --- |
| [`index.html`](index.html), [`api/`](api/), [`vercel.json`](vercel.json) | Interactive website, inference endpoints, and Vercel configuration. |
| [`src/`](src/), [`configs/`](configs/) | Data parsing, TF-IDF and position features, model training, and evaluation. |
| [`notebooks/`](notebooks/), [`scripts/`](scripts/) | Experimental notebooks and command-line training scripts. |
| [`results/`](results/) | Reports, metric CSVs, and test predictions and logits. |
| [`docs/`](docs/), [`tests/`](tests/) | Project reports and automated tests. |

## Submission files

| Item | Files and instructions |
| --- | --- |
| Updated notebooks and Python source | [Phase 4 training notebook](notebooks/F26_07_improved_transformer.ipynb) · [Phase 5 diagnostics](notebooks/F26_07_phase_5.ipynb) · [Python source](src/) · [Tests](tests/) |
| Setup and usage | [Research environment setup](#setup) · [Usage](#usage) |
| Scripts and supporting files | [Training and evaluation scripts](scripts/) · [Requirements](requirements.txt) · [Configuration](configs/) · [Dataset splits](pubmed-rct/PubMed_20k_RCT/) · [Results](results/) |
| Website and model files | [Website](index.html) · [Inference endpoints](api/) · [Vercel configuration](vercel.json) · [Classical model bundle](models/classical/demo.joblib) |
| Final report | [F26-07 Final Report](docs/F26-07.pdf) |

## References

- Dernoncourt, F., and Lee, J. Y. (2017). *PubMed 200k RCT: A Dataset for Sequential Sentence Classification in Medical Abstracts*. IJCNLP. [Paper](https://arxiv.org/abs/1710.06071)
- Alsentzer, E., et al. (2019). *Publicly Available Clinical BERT Embeddings*. ClinicalNLP Workshop. [Paper](https://arxiv.org/abs/1904.03323)
- Gu, Y., et al. (2021). *Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing*. ACM Transactions on Computing for Healthcare. [Paper](https://arxiv.org/abs/2007.15779)
- Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT. [Paper](https://arxiv.org/abs/1810.04805)
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
- Chen, T., and Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. ACM KDD.
