# 🏀 NBA Matchup Predictor

An automated machine learning pipeline that predicts win probabilities for NBA matchups. The model uses rolling 5-game team performance metrics, back-to-back rest indicators, and a dynamic top-8 rotation efficiency metric adjusted for real-time player injury reports scraped from ESPN.

---

## 🛠️ Features
- **Dynamic Season Handling:** Automatically determines the active NBA season string based on the current calendar year and month.
- **Rolling Team Metrics:** Computes 5-game rolling averages for Points (`PTS`), Field Goal Percentage (`FG_PCT`), and Turnovers (`TOV`).
- **Live Injury Scraping:** Scrapes live injury status reports (e.g., ESPN) to remove unavailable players from team availability metrics in real time.
- **Rotation Efficiency Metric:** Evaluates active top-8 rotation impact using minutes-weighted player efficiency ratings.
- **Automated Matchup & Schedule Lookups:** Leverages `nba_api` to automatically fetch upcoming scheduled games for any team.

---

## 📂 Project Structure

```text
├── prepare_matchup_data.py  # Fetches league game logs & generates feature datasets
├── train_league_model.py    # Trains the Logistic Regression model & saves nba_model.pkl
├── predict_any_game.py      # Interactive CLI for custom or scheduled game predictions
├── get_player_impact.py     # Helper script for calculating player-level stats
├── .gitignore               # Ignores environment files, binaries, and local CSVs
└── README.md                # Project documentation