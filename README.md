# COMP41680 Assignment 2 — Retail Review Classification

Analysis of product review data from an online retail website for **COMP41680** (Spring 2025/26). The project evaluates binary classifiers on two related text classification tasks:

1. **Sentiment classification** — predict whether a review is positive or negative.
2. **Helpfulness classification** — predict whether a review is helpful or unhelpful.

The full analysis is implemented in [`script.ipynb`](script.ipynb), with supporting documentation in markdown cells and inline comments.

## Project structure

```
.
├── script.ipynb              # Main analysis notebook
├── reviews/
│   ├── review-text.json      # Review text (title, body, metadata)
│   └── review-scores.json    # Star ratings and helpfulness votes
├── reviews.csv               # Merged dataset produced in Task 1 (generated on run)
└── README.md
```

## Dataset

Raw data is available from UCD:

http://mlg.ucd.ie/modules/python/reviews.zip

The archive contains two JSON files:

| File | Contents |
|------|----------|
| `review-text.json` | `review_id`, `product_id`, `user_id`, `review_title`, `review_body`, `review_date` |
| `review-scores.json` | `review_id`, `rating` (star symbols), `helpful_votes`, `total_votes` |

After merging on `review_id`, preprocessing, and removing rows with empty title or body, the working dataset contains **15,311 reviews**.

## Requirements

- Python 3.9+
- Jupyter Notebook or JupyterLab

Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

## Running the notebook

1. Download and extract the dataset into a `reviews/` folder at the project root (alongside `script.ipynb`).
2. Start Jupyter from the project directory:

```bash
jupyter notebook script.ipynb
```

3. Run all cells in order. The notebook saves the merged dataset as `reviews.csv` after Task 1.

## Analysis overview

### Task 1 — Data preparation and characterisation

- Load and parse both JSON files; merge on `review_id` (inner join, 15,375 records with no mismatches).
- Save the merged table to `reviews.csv`.
- Preprocess features:
  - Convert star ratings (`*`, `**`, …) to integers 1–5.
  - Normalise inconsistent `review_date` formats using regex patterns and a chronological anchor (records are ordered from 2021-01-01).
  - Strip whitespace and drop reviews with empty title or body.
  - Compute `helpful_ratio = helpful_votes / total_votes`.
- Characterise the dataset with summary statistics and distribution plots for rating, vote counts, helpful ratio, and date formats.

### Task 2 — Review sentiment classification

- **Label:** positive (1) if rating ≥ 4 stars; negative (0) otherwise (median rating is 4).
- **Features:** separate TF-IDF vectorisers on `review_title` (unigrams + bigrams, max 500 features) and `review_body` (unigrams + bigrams, max 5,000 features), combined via `ColumnTransformer`.
- **Models:**
  - **Linear SVM** (`LinearSVC`, `max_iter=5000`)
  - **Random Forest** (`RandomForestClassifier`, 300 trees)
- **Evaluation:** 90/10 stratified train–test split (`random_state=42`), 10-fold stratified cross-validation on the training portion (out-of-fold predictions), then final evaluation on the held-out test set. Metrics include accuracy, precision, recall, F1, and confusion matrices.

**Approximate results:**

| Model | OOF accuracy (trainval) | Test accuracy |
|-------|-------------------------|---------------|
| Linear SVM | ~0.90 | ~0.89 |
| Random Forest | ~0.88 | ~0.89 |

Linear SVM performs slightly better on cross-validation; both models generalise similarly on the test set.

### Task 3 — Review helpfulness classification

- **Label:** helpful (1) if `helpful_ratio` ≥ 0.9; unhelpful (0) otherwise (median ratio ≈ 0.9).
- **Features and models:** same TF-IDF pipelines and classifiers as Task 2.
- **Evaluation:** identical split and cross-validation strategy.

**Approximate results:**

| Model | OOF accuracy (trainval) | Test accuracy |
|-------|-------------------------|---------------|
| Linear SVM | ~0.77 | ~0.78 |
| Random Forest | ~0.78 | ~0.79 |

Helpfulness is harder to predict than sentiment: all metrics are lower, which is expected because helpfulness depends on writing quality and informativeness rather than overt positive/negative language that TF-IDF captures well. Random Forest performs best on this task.
