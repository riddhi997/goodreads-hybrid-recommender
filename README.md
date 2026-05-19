# 📚 Goodreads Hybrid Book Recommender

A hybrid book recommendation engine built on the Goodreads dataset, combining collaborative filtering, content-based filtering, and implicit feedback signals. Deployed as a local Streamlit web app with fuzzy book/author search.

---

## Overview

This project builds a recommendation system using three complementary signals:

| Signal | Method | Weight |
|--------|--------|--------|
| Collaborative filtering | SVD++ (Surprise library) | 0.20 |
| Content-based filtering | TF-IDF on user-assigned tags | 0.70 |
| Implicit feedback | to_read bookmark signal | 0.10 |

Weights were tuned by maximising **NDCG@10** on a held-out test set — not MAE. This distinction matters: MAE measures rating prediction accuracy, while NDCG measures whether the right books appear at the top of the ranked list, which is what actually matters in a recommender system.

---

## Dataset

[Goodreads Books Dataset](https://www.kaggle.com/datasets/zygmunt/goodbooks-10k) — 10,000 most popular books from Goodreads.

| File | Description |
|------|-------------|
| `ratings.csv` | 6M explicit ratings (1–5 stars), 53,424 users |
| `to_read.csv` | 891k implicit bookmarks (user_id, book_id) |
| `books.csv` | Book metadata (title, author, cover image, etc.) |
| `book_tags.csv` | User-assigned tag counts per book |
| `tags.csv` | Tag ID to name mapping |

> The dataset files are not included in this repo due to size. Download from the link above and place in the project root.

---

## Project Structure

```
goodreads-hybrid-recommender/
│
├── recsys_assignment_basic.ipynb    # Basic tasks: kNN + SVD baselines
├── recsys_advanced.ipynb            # Advanced: SVD++, TF-IDF, hybrid ensemble
├── recsys_weight_tuning.ipynb       # Weight tuning via Precision/Recall/NDCG
├── app.py                           # Streamlit web app
│
├── svdpp_model.pkl                  # Trained SVD++ model
├── surprise_trainset.pkl            # Surprise trainset (required after pickle load)
├── tfidf_vectorizer.pkl             # Fitted TF-IDF vectorizer
├── tfidf_matrix.npz                 # Sparse TF-IDF matrix
├── book_tag_strings.csv             # Weighted tag strings per book
├── svdpp_best_params.json           # Best SVD++ hyperparameters
├── ensemble_best_weights.json       # Final ensemble weights (tuned on NDCG@10)
│
└── recsys_presentation.pdf          # Project summary presentation
```

---
## Reproducing the Models
Model artifacts are not included due to file size. To reproduce:
1. Download the dataset from Kaggle (link above)
2. Run `recsys_assignment_basic.ipynb` for the basic models
3. Run `recsys_advanced.ipynb` to train SVD++ and build TF-IDF artifacts
4. Saved model files will appear in the project root

## Approach

### Basic Tasks
- **User-based kNN** and **item-based kNN** using cosine similarity on a sparse user-item matrix
- **Truncated SVD** matrix factorization with mean-centering
- Temporal train/val/test split (80/10/10) preserving time order
- Evaluation: MAE, MSE, RMSE, Coverage

### Advanced Tasks

#### SVD++ (Collaborative Filtering)
- Trained on 4.7M explicit ratings using the Surprise library
- Extends plain SVD by incorporating the set of rated items as internal implicit signal
- Hyperparameters tuned on validation set: `n_factors=50`, `n_epochs=10`, `lr=0.005`, `reg=0.02`

#### TF-IDF Content Filtering
- Noise tags removed (reading status, format: "to-read", "kindle", "dnf", etc.)
- Each book represented as a weighted tag string (tag count-proportional repeats)
- User profile = mean TF-IDF vector of their top-10 rated books
- Score = cosine similarity between user profile and candidate book

#### Implicit Feedback
- 891k to_read bookmarks filtered and cleaned (0.2% overlap with rated books)
- Used as a binary signal: 1.0 if bookmarked, 0.0 otherwise
- Kept separate from SVD++ to preserve interpretability

#### Hybrid Ensemble
- Two-step pipeline: SVD++ scores 500 candidates → top 50 re-ranked with TF-IDF + implicit
- Final score: `0.20 × CF + 0.70 × content + 0.10 × implicit`
- Weights tuned by grid search maximising NDCG@10 over 200 evaluation users

---

## Key Results

### MAE / RMSE

| Model | MAE | RMSE | Coverage |
|-------|-----|------|----------|
| SVD++ | 0.6779 | 0.8611 | 100% |
| SVD (basic baseline) | 0.6784 | 0.8622 | 100% |
| Hybrid (SVD++ + TF-IDF + implicit) | 0.8170 | 0.9829 | 100% |
| Item-kNN | 0.7225 | 0.9613 | 72.5% |
| User-kNN | 0.8086 | 1.0370 | 59.7% |

### Ranking Metrics (NDCG-tuned weights)

| Model | Precision@10 | Recall@10 | NDCG@10 |
|-------|-------------|-----------|---------|
| SVD++ only | 0.0380 | 0.0285 | 0.0435 |
| Hybrid (w_cf=0.2, w_cb=0.7) | 0.0575 | 0.0441 | 0.0685 |

**The hybrid achieves 57% better NDCG@10 than pure SVD++**, confirming that content-based filtering improves ranking quality even though it increases MAE. MAE is a poor metric for hybrid systems — NDCG is more faithful to real-world recommendation quality.

---

## Why Content Dominates (w_cb=0.70)

The strong TF-IDF performance likely reflects Goodreads' own discovery mechanism — users find books through genre shelves and curated lists, so future reads tend to share tags with past reads. The content signal captures this pattern directly.

However, **collaborative filtering is kept in the ensemble** because:
- It enables cross-genre discovery that content-based filtering cannot (users break out of genre echo chambers)
- It encodes the social reading dimension of Goodreads — a book circulating among similar readers carries a different kind of endorsement than one that merely shares tags
- Content-only recommendations risk perpetual genre loops — more dystopian for dystopian readers, forever

---

## Web App — BookMind

A local Streamlit app with fuzzy book/author search.

### Setup

```bash
# Install dependencies
conda activate your_env
pip install streamlit rapidfuzz scikit-surprise scipy scikit-learn pandas numpy

# Run
streamlit run app.py
```

### How it works

1. **Search** — type a book title or author name (typos fine — fuzzy matching handles it)
2. **Profile** — click to confirm matches, build a reading profile of up to 10 books
3. **Recommend** — hybrid engine finds the nearest Goodreads user and generates top-N recommendations with cover images and component scores
4. **Fallback** — if no matching user found, falls back to pure TF-IDF content recommendations

---

## Requirements

```
pandas
numpy
scipy
scikit-learn
scikit-surprise
streamlit
rapidfuzz
matplotlib
seaborn
```

> **Note:** scikit-surprise requires Python <= 3.11. Use a conda environment with Python 3.9 to avoid build errors on newer Python versions.

---

## Course

Data Driven Business (DDB-BTS-04) — Barcelona Technology School
