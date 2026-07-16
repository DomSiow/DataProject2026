import pandas as pd
from sklearn.linear_model import LogisticRegression

# 1. Load your prepared model features
df = pd.read_csv("okc_model_features.csv")

# 2. Train the model on the entire dataset to maximize its learning
X = df.drop(columns=['GAME_DATE', 'MATCHUP', 'WON'])
y = df['WON']
model = LogisticRegression()
model.fit(X, y)

# 3. Automatically fetch OKC's stats from their last 5 actual games
raw_df = pd.read_csv("okc_season_log.csv")
raw_df = raw_df.iloc[::-1].reset_index(drop=True)  # Chronological order
last_5_games = raw_df.tail(5)

# Calculate the rolling averages for the upcoming game
next_pts = last_5_games['PTS'].mean()
next_fg_pct = last_5_games['FG_PCT'].mean()
next_tov = last_5_games['TOV'].mean()

print("==================================================")
print("   OKC THUNDER WIN PREDICTOR                      ")
print("==================================================")
print("Automatically pulled rolling stats from OKC's last 5 games:")
print(f"  • Points Scored Average:  {next_pts:.1f}")
print(f"  • Field Goal % Average:   {next_fg_pct * 100:.1f}%")
print(f"  • Turnovers Average:      {next_tov:.1f}")
print("--------------------------------------------------")

# 4. Ask user for the upcoming game scenario
home_input = input("Is the upcoming game at HOME? (y/n): ").strip().lower()
home_game = 1 if home_input == 'y' else 0

b2b_input = input("Is this game a BACK-TO-BACK? (y/n): ").strip().lower()
back_to_back = 1 if b2b_input == 'y' else 0

# 5. Format the inputs to match our training features exact order
next_game_features = pd.DataFrame([{
    'HOME_GAME': home_game,
    'BACK_TO_BACK': back_to_back,
    'PTS_ROLLING_5': next_pts,
    'FG_PCT_ROLLING_5': next_fg_pct,
    'TOV_ROLLING_5': next_tov
}])

# 6. Run the prediction
win_probability = model.predict_proba(next_game_features)[0][1]
prediction = model.predict(next_game_features)[0]

# 7. Print output
print("\n================ PREDICTION RESULT ================")
print(f" OKC Win Probability: {win_probability * 100:.2f}%")
if prediction == 1:
    print(" Projected Outcome:   OKC WINS! 🏀")
else:
    print(" Projected Outcome:   OKC LOSES. ❌")
print("==================================================\n")