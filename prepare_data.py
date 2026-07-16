import pandas as pd

# 1. Load the raw data
df = pd.read_csv("okc_season_log.csv")

# 2. Reverse to Chronological Order (oldest to newest)
df = df.iloc[::-1].reset_index(drop=True)

# 3. Create Target Variable (1 = Won, 0 = Lost)
df['WON'] = df['WL'].apply(lambda x: 1 if x == 'W' else 0)

# 4. Create Feature: Home Game (1 = Home, 0 = Away)
df['HOME_GAME'] = df['MATCHUP'].apply(lambda x: 1 if 'vs.' in x else 0)

# 5. Convert Game Date to a real datetime object to calculate rest
df['GAME_DATE_DT'] = pd.to_datetime(df['GAME_DATE'], errors='coerce')

# Calculate days between consecutive games
df['DAYS_REST'] = df['GAME_DATE_DT'].diff().dt.days

# Feature: Is this a Back-to-Back? (Playing with 1 day or less of rest)
# We use .fillna(0) for the first game of the season and force it to an integer
df['BACK_TO_BACK'] = df['DAYS_REST'].apply(lambda x: 1 if x <= 1 else 0).fillna(0).astype(int)

# 6. Calculate Rolling Averages (Shifted by 1 to prevent data leakage)
df['PTS_ROLLING_5'] = df['PTS'].rolling(window=5).mean().shift(1)
df['FG_PCT_ROLLING_5'] = df['FG_PCT'].rolling(window=5).mean().shift(1)
df['TOV_ROLLING_5'] = df['TOV'].rolling(window=5).mean().shift(1)

# 7. Drop the first 5 games (no historical average available yet)
df_cleaned = df.dropna(subset=['PTS_ROLLING_5'])

# 8. Keep only our selected modeling columns (now including BACK_TO_BACK!)
features = [
    'GAME_DATE', 
    'MATCHUP', 
    'HOME_GAME', 
    'BACK_TO_BACK', 
    'PTS_ROLLING_5', 
    'FG_PCT_ROLLING_5', 
    'TOV_ROLLING_5', 
    'WON'
]
final_df = df_cleaned[features]

# Force Pandas to print all columns in the console preview
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("--- Updated Advanced Feature Dataset Preview ---")
print(final_df.head())

# Save our clean, working feature sheet
final_df.to_csv("okc_model_features.csv", index=False)
print("\nAdvanced features successfully saved to okc_model_features.csv!")