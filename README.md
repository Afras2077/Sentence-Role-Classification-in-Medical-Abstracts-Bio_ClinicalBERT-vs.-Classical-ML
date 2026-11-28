# Sentence Role Classification in Medical Abstracts

**Bio_ClinicalBERT, PubMedBERT, and classical machine learning on PubMed 20k RCT**

This project labels each sentence in a randomized trial abstract as **Background**, **Objective**, **Methods**, **Results**, or **Conclusions**. It benchmarks biomedical transformers against classical models and makes their predictions available side by side in an interactive website.

The strongest study configuration, **PubMedBERT with position prompts and class-weighted loss**, reached **91.43% accuracy** and **0.8705 macro-F1** on **30,135 held-out sentences**. That was **4.10 macro-F1 points** above the strongest classical configuration in the study, logistic regression with positional features. [Benchmark results](results/metrics/phase4_comparison_benchmark.csv)

**F26-07 · AI2002 Artificial Intelligence · Research & Development**\
Department of Data Science, National University of Computer and Emerging Sciences\
**Team** Azan Wasty (24L-2557), Nauman Iqbal (24L-2565), and Afras Shahnawaz (24L-2547)\
**Instructor** Hajra Waheed

[GitHub repository](https://github.com/Afras2077/Sentence-Role-Classification-in-Medical-Abstracts-Bio_ClinicalBERT-vs.-Classical-ML) · [Submission branch](https://github.com/Afras2077/Sentence-Role-Classification-in-Medical-Abstracts-Bio_ClinicalBERT-vs.-Classical-ML/tree/feature/hugging-face-model)

## Contents

- [Interactive website](#interactive-website)
- [Dataset and methodology](#dataset-and-methodology)
- [Held-out benchmark](#held-out-benchmark)
- [Error analysis and limitations](#error-analysis-and-limitations)
- [Reproduce the experiments](#reproduce-the-experiments)
- [Submission files](#submission-files)
- [References](#references)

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

- **Classical baselines.** SGD logistic regression uses up to 200,000 TF-IDF unigram and bigram features. Random Forest and XGBoost use up to 20,000. A second logistic regression model adds 14 features for position deciles, sentence boundaries, numeric content, and sentence length. [Feature engineering](src/features/feature_engineering.py) · [Classical training pipeline](src/models/classical/train_classical.py)
- **Transformer baseline.** Bio_ClinicalBERT was fine-tuned on sentence text with a maximum sequence length of 128 tokens. [Phase 3 notebook](notebooks/F26-07.ipynb)
- **Final transformer.** The PubMedBERT configuration adds a `[LINE i OF N] [PCT p%]` prefix and uses inverse-frequency class weights in the training loss. The position prefix uses a zero-based sentence index. [Phase 4 notebook](notebooks/F26_07_improved_transformer.ipynb) · [Fine-tuned checkpoint](https://huggingface.co/CoderGamax/medical-paper-abstract-classifier)

## Held-out benchmark

| Study model | Accuracy | Weighted F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| **PubMedBERT + position + class weights** | **0.9143** | **0.9140** | **0.8705** |
| Logistic regression + position | 0.8792 | 0.8788 | 0.8295 |
| Bio_ClinicalBERT, text only | 0.8698 | 0.8689 | 0.8143 |
| Logistic regression, text only | 0.8236 | 0.8232 | 0.7630 |
| XGBoost, text only | 0.7862 | 0.7891 | 0.7305 |
| Random Forest, text only | 0.7722 | 0.7726 | 0.7135 |

Adding positional features raised logistic regression's macro-F1 by **6.65 points**. Positional logistic regression scored **1.52 points** above text-only Bio_ClinicalBERT. The final PubMedBERT configuration improved on Bio_ClinicalBERT by **5.62 points**. The Phase 3 report also compares text-only models using McNemar's exact test and a paired bootstrap that resamples abstracts. [Phase 3 report](results/reports/phase3_summary_report.md) · [Phase 4 report](results/reports/phase4_live_evaluation_report.md)

| PubMedBERT role | Precision | Recall | F1 | Test sentences |
| --- | ---: | ---: | ---: | ---: |
| Background | 0.7829 | 0.8238 | 0.8029 | 3,621 |
| Objective | 0.7238 | 0.6695 | 0.6956 | 2,333 |
| Methods | 0.9435 | 0.9700 | 0.9566 | 9,897 |
| Results | 0.9681 | 0.9277 | 0.9475 | 9,713 |
| Conclusions | 0.9387 | 0.9619 | 0.9502 | 4,571 |

## Error analysis and limitations

PubMedBERT classified **27,553** of 30,135 test sentences correctly. Its largest error was **Objective → Background** (709 sentences), followed by **Background → Objective** (543). Accuracy was **78.50%** in the first position decile and **98.08%** in the last. Across sentence-length quartiles, accuracy ranged from **90.57% to 92.40%**. The Phase 5 notebook examines these patterns and generates the diagnostic figures. [Phase 5 notebook](notebooks/F26_07_phase_5.ipynb) · [Confusion matrix](results/metrics/phase4_confusion_matrix.csv) · [Position analysis](results/live_error_analysis_position.csv) · [Length analysis](results/live_error_analysis_length.csv)

The evaluation covers held-out abstracts from PubMed 20k RCT and one training seed. PubMedBERT, position prompts, and class weighting changed together, so the measured gain describes the combined configuration. One application for literature review is grouping reported outcomes separately from descriptions of study design. [Evaluation report](results/reports/phase4_live_evaluation_report.md)

## Reproduce the experiments

### Setup

Use Python 3.12 and clone the submission branch.

```bash
git clone --branch feature/hugging-face-model https://github.com/Afras2077/Sentence-Role-Classification-in-Medical-Abstracts-Bio_ClinicalBERT-vs.-Classical-ML.git medical-abstracts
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
| [Phase 4 PubMedBERT training](notebooks/F26_07_improved_transformer.ipynb) | Fine-tune the final configuration and export the held-out predictions and metrics. |
| [Phase 5 diagnostic figures](notebooks/F26_07_phase_5.ipynb) | Examine confusion pairs, position, sentence length, and per-role performance. |

The Phase 4 command-line entry point accepts paths to the included splits.

```bash
python -m scripts.train_and_evaluate_phase4 \
  --train_path pubmed-rct/PubMed_20k_RCT/train.txt \
  --dev_path pubmed-rct/PubMed_20k_RCT/dev.txt \
  --test_path pubmed-rct/PubMed_20k_RCT/test.txt
```

Run `python -m scripts.train_demo_models` to rebuild the website's classical model bundle. Run `python -m pytest -q` to run the project tests.

## Submission files

| Item | Files and instructions |
| --- | --- |
| Updated notebooks and Python source | [Phase 4 training notebook](notebooks/F26_07_improved_transformer.ipynb) · [Phase 5 diagnostics](notebooks/F26_07_phase_5.ipynb) · [Python source](src/) · [Tests](tests/) |
| Setup and usage | [Research environment setup](#setup) · [Usage](#usage) |
| Scripts and supporting files | [Training and evaluation scripts](scripts/) · [Requirements](requirements.txt) · [Configuration](configs/) · [Dataset splits](pubmed-rct/PubMed_20k_RCT/) · [Results](results/) |
| Website and model files | [Website](index.html) · [Inference endpoints](api/) · [Vercel configuration](vercel.json) · [Classical model bundle](models/classical/demo.joblib) |
| Final report | The updated submission PDF is pending. [Project report currently in the repository](docs/F26-07.pdf) |

## References

- Dernoncourt, F., and Lee, J. Y. (2017). *PubMed 200k RCT: A Dataset for Sequential Sentence Classification in Medical Abstracts*. IJCNLP. [Paper](https://arxiv.org/abs/1710.06071)
- Alsentzer, E., et al. (2019). *Publicly Available Clinical BERT Embeddings*. ClinicalNLP Workshop. [Paper](https://arxiv.org/abs/1904.03323)
- Gu, Y., et al. (2021). *Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing*. ACM Transactions on Computing for Healthcare. [Paper](https://arxiv.org/abs/2007.15779)
- Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT. [Paper](https://arxiv.org/abs/1810.04805)
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
- Chen, T., and Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. ACM KDD.
