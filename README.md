# FIFA Match Predictor

Machine Learning Model that predicts the outcome (home win / draw / away win) of a match between any two
national football teams, trained on historical international results
(1872–present).

## How it works

1. Loads match history from [`data/results.csv`](data/results.csv) (sourced from
   [martj42/international_results](https://github.com/martj42/international_results)).
2. Builds leak-free features for each historical match:
   - **Rolling form** — each team's average goal difference and win rate over
     their last 10 matches *before* that date.
   - **Head-to-head win rate** — the home team's historical win rate against
     that specific opponent, prior matches only.
   - **Neutral venue** flag.
3. Trains a `RandomForestClassifier` (scikit-learn) to predict `home_win` /
   `draw` / `away_win`.
4. Computes the same features for the two teams you specify, using their most
   recent known form, and prints the predicted probabilities.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
```

## Usage

```bash
python train_predict.py "England" "France"
python train_predict.py "Brazil" "Argentina" --neutral
python train_predict.py   # prompts for team names interactively
```

Team names must match the `home_team`/`away_team` spelling used in
`data/results.csv`.

## Web app

A FastAPI backend ([`api.py`](api.py)) serves predictions and a simple static
frontend ([`static/index.html`](static/index.html)) with team dropdowns.

```bash
uvicorn api:app --reload
```

Then open http://localhost:8000, pick two teams, and click **Predict**.

- `GET /api/teams` — list of all known team names
- `POST /api/predict` — `{"home_team": "...", "away_team": "...", "neutral": false}` → win/draw/loss probabilities

### Example output

```
Test accuracy: 0.502

              precision    recall  f1-score   support

    away_win       0.48      0.55      0.51      2814
        draw       0.27      0.33      0.30      2263
    home_win       0.68      0.55      0.61      4893

England (home) vs France (away) prediction:
  draw      : 38.3%
  away_win  : 33.1%
  home_win  : 28.6%
```

## Notes

This is a quick prototype, not a production forecasting model:
- No hyperparameter tuning or cross-validation.
- Features are limited to recent form and head-to-head record — no player
  data, rankings, or squad news.
- `neutral` venue advantage is a single flag rather than a learned effect per
  team.
