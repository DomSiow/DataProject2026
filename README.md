# 🏀 NBA Automated Matchup Predictor & Analytics Pipeline

An advanced machine learning pipeline and prediction tool designed to forecast NBA game outcomes using official team efficiencies, Four Factors, minutes-weighted player impact estimates (`PlayerEstimatedMetrics`), live injury scraping, travel distance calculations, and strength-of-schedule (SOS) adjustments.

---

## 🚀 Features

* **Team Efficiency & Pace Layer:** Ingests league game logs to compute possession-normalized offensive and defensive ratings, net ratings, and pace tracking.
* **The Four Factors Integration:** Tracks rolling 5-game averages for Effective Field Goal Percentage (`eFG%`), Turnover Rate (`TOV%`), Offensive Rebounding Percentage (`OREB%`), and Free Throw Rate (`FTr%`).
* **Player Impact & Rotation Modeling:** Utilizes official NBA estimated impact metrics (`PlayerEstimatedMetrics`) mapped to team rosters, weighted by playing time (Minutes) for active rotations.
* **Live Injury Scraping:** Dynamically pulls current injury reports to strip out players listed as "OUT" before calculating active rotation impact scores.
* **Contextual & Travel Factors:** Calculates great-circle travel distances using stadium coordinate mapping, back-to-back (`B2B`) status, rest-day differentials, and opponent-adjusted strength of schedule (SOS).
* **Flexible Prediction Engine:** Supports custom head-to-head matchup testing as well as automated next-game schedule lookups via the NBA API, with optional Vegas odds blending.

---

## 🛠️ Project Structure

### Core Pipeline Scripts
* `prepare_matchup_data.py`: Fetches raw game logs and player impact metrics, computes advanced rolling stats, applies SOS adjustments, and generates `league_matchup_features.csv`.
* `train_league_model.py`: Trains a Logistic Regression classification model using 5-fold cross-validation and exports the serialized model artifact (`nba_model.pkl`).
* `predict_any_game.py`: Interactive CLI tool that scrapes live injury reports, calculates real-time team stats, and predicts upcoming matchups.
* `update_pipeline.py`: Orchestrator script to run data refreshes and model retraining seamlessly.

### Modular & Helper Scripts
* `get_league_data.py`: Standalone utility for pulling raw league-wide game logs.
* `get_player_impact.py`: Standalone utility for fetching official player estimation matrices.
* `team_roster_viewer.py`: Utility tool to inspect active team rosters and player efficiency metrics.

---

## 📋 Requirements

Make sure you have the required Python packages installed:

```bash
pip install pandas numpy scikit-learn joblib requests nba_api html5lib bs4