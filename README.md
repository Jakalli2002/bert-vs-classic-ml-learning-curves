# Classic Machine Learning vs. BERT for German Text Classification

**A learning-curve analysis on German news articles**
Bachelor's thesis, Information Management (B.A.), Hochschule Hannover, 2026

How much training data does a fine-tuned language model need before it beats a classic text classifier? This project compares a classic pipeline (TF-IDF + logistic regression) with a fine-tuned German BERT model on 23 training set sizes, from 0.5 % to 100 % of the data.

![Learning curves: accuracy](figures/learning_curve_accuracy.png)

## Key findings

- **The learning curves cross at roughly 2.5–3 % of the training data** (about 230–280 articles, i.e. 26–31 per category). Below that, the classic approach is more accurate; above it, BERT pulls ahead quickly.
- **With the full training set, BERT reaches 90.7 % accuracy** vs. 84.9 % for the classic approach, which is in line with published benchmarks for this dataset.
- **BERT is less stable with little data:** its results vary much more across random seeds than those of the classic approach.
- **BERT is far more expensive:** depending on training set size, one BERT run took about 60–85 times longer than the classic run (Tesla T4 GPU).

| Training data | Classic (accuracy) | BERT (accuracy) |
|---:|---:|---:|
| 0.5 % | 33.3 % | 24.3 % |
| 1 % | 47.7 % | 32.7 % |
| 2 % | 54.1 % | 48.8 % |
| 2.5 % | 55.9 % | 54.4 % |
| 3 % | 57.8 % | 61.3 % |
| 5 % | 62.5 % | 72.7 % |
| 10 % | 67.3 % | 82.7 % |
| 25 % | 77.2 % | 88.0 % |
| 50 % | 82.4 % | 88.9 % |
| 100 % | 84.9 % | 90.7 % |

Mean over 3 seeds, evaluated on the full test set (1,028 articles).

## Dataset

[10kGNAD](https://github.com/tblock/10kGNAD): 10,273 German news articles from DER STANDARD in 9 categories. The predefined train/test split (9,245 / 1,028) is used unchanged so results stay comparable with existing benchmarks.

## Method

**Classic approach**
- Lemmatization with HanTa, stopword removal with NLTK
- TF-IDF, fitted on each training subset only (no vocabulary leakage from unseen data)
- Multinomial logistic regression (scikit-learn)

**BERT approach**
- `deepset/gbert-base`, fine-tuned with the Hugging Face `Trainer`
- Max. sequence length 256, 3 epochs, learning rate 2e-5, batch size 16

**Experiment design**
- 23 training set sizes from 0.5 % to 100 %, each with 3 seeds
- Subsets are stratified by category and identical for both approaches
- Metrics: accuracy and macro F1 (the dataset is slightly unbalanced)

## Limitations

- The exact crossover point depends on the number of optimization steps: with a smaller batch size (more steps), BERT caught up earlier.
- BERT only sees the first 256 tokens of each article, while the classic approach uses the full text.

## Project structure

```
src/
├── config.py      # all parameters, no logic
├── data.py        # loading the dataset, drawing stratified subsets
├── classic.py     # preprocessing, TF-IDF + logistic regression
├── bert.py        # tokenization and fine-tuning
├── experiment.py  # runs all sizes and seeds, writes results/results.csv
└── analysis.py    # averages over seeds, plots learning curves, prints tables
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# place train.csv and test.csv from 10kGNAD in data/
cd src
python experiment.py   # resumes automatically if interrupted
python analysis.py     # plots and tables in results/
```

A GPU is strongly recommended for the BERT runs; the results above were computed on Google Colab (Tesla T4).
