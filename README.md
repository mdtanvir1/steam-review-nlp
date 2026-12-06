# Predicting Steam review recommendations from review text

A web crawler, data-wrangling pipeline and comparison of NLP models that predict whether a Steam user
review **recommends** the game, tested on games and genres not seen in training.

## Research question

How well can the text of a Steam review predict the reviewer's Recommended / Not Recommended verdict,
and does performance hold for unseen games and unseen genres?

## Results (held-out test games)

| Model | Test macro-F1 (95% CI) | Test ROC-AUC | Natural-ratio test macro-F1 | Change on unseen genre |
|---|---|---|---|---|
| VADER (lexicon) | 0.725 (0.664-0.787) | 0.806 | 0.718 | -0.008 |
| TF-IDF + logistic regression | 0.745 (0.683-0.804) | 0.817 | 0.767 | -0.019 |
| Word2Vec + logistic regression | 0.734 (0.668-0.791) | 0.840 | 0.756 | +0.003 |
| DistilBERT frozen + logistic regression | 0.831 (0.778-0.882) | 0.918 | 0.804 | +0.001 |
| DistilBERT SST-2, zero-shot | 0.854 (0.801-0.902) | 0.923 | 0.848 | -0.005 |
| DistilBERT fine-tuned (base) | 0.873 (0.825-0.920) | 0.943 | 0.844 | not run |
| **DistilBERT fine-tuned (SST-2 start)** | **0.877 (0.830-0.920)** | **0.953** | **0.868** | -0.007 |

- The fine-tuned DistilBERT is significantly better than VADER, TF-IDF and Word2Vec on both test sets
  (McNemar, Holm-adjusted p < 0.01), but not significantly better than the zero-shot or base fine-tuned DistilBERT.
- No model loses significantly on a genre left out of training (all changes within ±0.02).
- Errors concentrate in high-popularity games, very short or long reviews, reviews after 50+ hours of play,
  and reviews whose text and verdict disagree (mixed reviews, jokes, label noise).

## Data

| | |
|---|---|
| Source | Steam Store search and store pages; Steam Community review pages |
| Sampling | 5 genres x 3 popularity bands x 2 rating groups = 30 games, released 2021-2025 |
| Corpus | 1,012 English reviews (34 per game, 50/50 label balance by design, at least 20 words) |
| Split | 24 training games (5 game-grouped CV folds), 6 held-out test games, plus a natural-ratio test set (469 reviews) |
| Unlabelled text | 5,637 further reviews of the training games, used only to train Word2Vec |

**Access and ethics.** `api.steampowered.com` is disallowed by its robots.txt, so reviews are read from
Steam Community pages, which robots.txt allows. No Cloudflare challenge was met. The crawler waits 1.5 s
before every page, identifies itself with a contact address in its User-Agent, caches every page so
nothing is downloaded twice, and stores no usernames or profile links (reviews are keyed by a hash).

## Project structure

```
steam-review-nlp/
├── steam_review_nlp.ipynb     main notebook: crawler, wrangling, modelling, evaluation
├── steamnlp/                  package used by the notebook
│   ├── config.py              crawl and project settings
│   ├── net.py, barriers.py    polite HTTP session; robots.txt and Cloudflare checks
│   ├── browser.py             Selenium browser (scrolling, caching)
│   ├── discovery.py           sampling frame from Steam search
│   ├── sampling.py            stratified game selection
│   ├── details.py             store pages (age gate, software filter)
│   ├── review_parser.py       review cards -> rows (BeautifulSoup)
│   ├── reviews.py             review pools and label-balanced sampling
│   ├── pipeline.py            full crawl with logging and replacement of failed games
│   ├── analysis.py            corpus size, Heaps and Zipf fits
│   ├── quality.py, clean.py   audit and cleaning rules
│   ├── preprocess.py, eda.py  model-specific text versions; exploratory analysis
│   ├── split.py               game-held-out split, CV folds, natural-ratio test set
│   ├── features.py            TF-IDF and Word2Vec
│   ├── storage.py             SQLite database and integrity checks
│   ├── models.py, bert.py     evaluation, VADER, LR models, DistilBERT
│   └── compare.py, errors.py  bootstrap intervals, significance tests, error analysis
├── development_notebooks/     step-by-step development record (00-08)
└── data/
    ├── processed/             crawl outputs, cleaned data, features, predictions, model caches
    │   └── figures/           EDA and evaluation figures
    └── raw/                   cached HTML pages (not in the repository)
```

## Running

1. Python 3.11 and the packages in `requirements.txt` (`pip install -r requirements.txt`).
   The live crawl also needs Google Chrome (Selenium Manager finds a matching ChromeDriver).
2. Open `steam_review_nlp.ipynb` from the project folder and run all cells.
   - `RUN_CRAWL = False` (default) uses the saved crawl in `data/processed/`.
   - Transformer outputs are cached as `.npz` files in `data/processed/`. With the caches, the notebook
     runs in about 15-20 minutes on a laptop CPU; without them, fine-tuning and the leave-one-genre-out
     runs take several hours on CPU.
3. All random steps use seed 5851.

## Limitations

- 1,012 labelled reviews and 6 test games: confidence intervals are about ±0.05 macro-F1, and game-to-game
  variation is larger than the genre effect.
- Each game is assigned one genre, although Steam games often span several.
- DistilBERT fine-tuning settings were chosen on one validation fold (CPU time), not full cross-validation.
- The Steam thumb is a binary verdict on text that is often mixed, so part of the error is label-text mismatch.
