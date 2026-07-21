# 🏀 NBA Matchup Predictor & Analytics Pipeline

An automated machine learning pipeline that fetches multi-season NBA game logs, player performance metrics, and live injury reports to predict game outcomes and evaluate team rotations.

---

## 📂 Project Structure

* **`update_pipeline.py`** – Master orchestration script that refreshes player stats, game logs, feature engineering, and model weights in one go.
* **`get_league_data.py`** – Fetches multi-season league-wide game logs from the NBA API.
* **`get_player_impact.py`** – Pulls active player statistics (PTS, REB, AST, EFF) and updates roster mappings.
* **`prepare_matchup_data.py`** – Computes rolling 5-game advanced team metrics (eFG%, turnovers, plus-minus) and merges home/away matchups.
* **`train_league_model.py`** – Trains the logistic regression classifier on historical matchups and saves the model.
* **`predict_any_game.py`** – Scrapes live ESPN injury reports, calculates active top-8 rotation efficiencies, and outputs win probabilities for upcoming or custom matchups.
* **`team_roster_viewer.py`** – CLI utility to inspect any team's full roster, seasonal per-game stats (PTS, REB, AST), and live injury status.

---

## ⚡ Quick Start & Automation

Instead of running scripts individually, update your entire data and model stack using the pipeline runner:

```bash
python3 update_pipeline.py