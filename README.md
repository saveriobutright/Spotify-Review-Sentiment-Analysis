# Spotify Review Sentiment Analysis
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/saveriobutright/Spotify-Review-Sentiment-Analysis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/saveriobutright/Spotify-Review-Sentiment-Analysis/actions/workflows/ci.yml)

A Python data pipeline and Streamlit dashboard for exploring Spotify reviews collected from Trustpilot. The project includes a reproducible classification experiment on an imbalanced review dataset.

![Streamlit dashboard showing review counts, ratings, and sentiment distributions](docs/images/dashboard_preview.png)

## Quick Start

Try the dashboard with the [processed review data included in the repository](data/processed_reviews.csv). Use Python 3.10+ and run these commands from a new terminal:

```bash
git clone https://github.com/saveriobutright/Spotify-Review-Sentiment-Analysis.git
cd Spotify-Review-Sentiment-Analysis
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open [the dashboard](http://localhost:8501). On first launch, the app downloads the VADER lexicon if it is missing, so keep an internet connection available for that step.

Browse the ratings and review distributions, then enter a short review in the interactive demo. The dashboard shows star-rating counts, the share labeled negative by rating, and a chart of saved logistic regression predictions. The interactive text box uses **VADER** to score new text. The [held-out evaluation](#classification-model-performance) reports results for the separate **TF-IDF + logistic regression** experiment.

## Architecture

```mermaid
flowchart TD
    raw["Raw review CSV"] --> preprocess["Normalize text and map ratings"]
    preprocess --> evaluate["Fit and evaluate TF-IDF + logistic regression"]
    preprocess --> processed["Processed review CSV"]
    processed --> dashboard["Streamlit dashboard"]
    vader["VADER live text scoring"] --> dashboard
```

The data pipeline writes the processed CSV. Streamlit reads that file at runtime and uses VADER for the interactive text input.

## Pipeline & Scoring Methodology
### Labels derived from ratings

The number of stars serves as a proxy for sentiment. The pipeline maps ratings to classes using these rules.

| Review rating | Sentiment label |
| --- | --- |
| 1–2 stars | Negative |
| 3 stars | Neutral |
| 4–5 stars | Positive |

### Classification Model Performance

We used a stratified 75/25 split of 197 reviews. The TF-IDF vectorizer and logistic regression model were fitted on 147 training reviews.
The results below are from the remaining 50 reviews.

| Sentiment | Precision | Recall | F1 score | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 0.90 | 1.00 | 0.95 | 45 |
| Neutral | 0.00 | 0.00 | 0.00 | 1 |
| Positive | 0.00 | 0.00 | 0.00 | 4 |

The model predicted every test review as negative, matching the
majority-class baseline at **90% accuracy**. Macro F1 was **0.32**.
With only one neutral review and four positive reviews in the test set,
these results offer limited evidence about performance on those classes.

## Reproduce the offline evaluation

With the project dependencies installed, run the preprocessor from the repository root using the included raw CSV:

```bash
python -m src.nlp_processor
```

This prints the held-out classification report and rewrites `data/processed_reviews.csv`. The raw review snapshot is included under `data/`, and the collection code is in [`src/scraper.py`](src/scraper.py).

## Run the Tests

With the virtual environment active, run:

```bash
python -m pytest -q
```

The tests cover text normalization, star-rating-to-sentiment mapping, and
dashboard startup and text scoring with the bundled CSV. GitHub Actions runs
them on pushes to `main` and pull requests targeting `main`.

## Project Structure
```
.
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw_reviews.csv
│   └── processed_reviews.csv
├── docs/
│   └── images/
│       └── dashboard_preview.png
├── src/
│   ├── __init__.py
│   ├── scraper.py
│   └── nlp_processor.py
└── tests/
    ├── test_dashboard.py
    └── test_nlp.py
```
## Data Source and Attribution
Review data is retrieved live from publicly accessible pages on [Trustpilot](https://www.trustpilot.com/). This project is intended solely for educational, research, and portfolio demonstration purposes.

## Roadmap
- [x] Multi-page review collection with Playwright

- [x] Text normalization and regex cleaning pipeline

- [x] Ground-truth rating-to-label mapping

- [x] TF-IDF feature extraction with bigrams

- [x] Supervised Logistic Regression classification with class balancing

- [x] Streamlit web dashboard with executive KPI cards and Plotly charts

- [x] Hybrid inference sandbox using VADER for single-text inputs

- [x] Pytest automated test coverage for core NLP utility functions

## Releases
The current stable release is v1.0.0

## License

Spotify Review Sentiment Analysis is available under the [MIT License](LICENSE).

## Author

**Saverio Polito**

- [GitHub](https://github.com/saveriobutright)
- [LinkedIn](https://www.linkedin.com/in/saverio-polito)
