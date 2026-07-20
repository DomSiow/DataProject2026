import pandas as pd
from nba_api.stats.endpoints import leaguegamelog
import time

print("Fetching league-wide game logs from NBA API...")

# Fetch game logs for recent seasons
seasons = ['2023-24', '2024-25', '2025-26']
all_games = []

for season in seasons:
    print(f"  --> Downloading {season} season data...")
    try:
        log = leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation='T').get_data_frames()[0]
        all_games.append(log)
        time.sleep(1) # Prevent rate limiting
    except Exception as e:
        print(f"Error fetching {season}: {e}")

# Combine all seasons
df = pd.concat(all_games, ignore_index=True)

# Save raw dataset
df.to_csv("league_game_logs.csv", index=False)
print(f"\nSuccessfully saved {len(df)} game rows to league_game_logs.csv!")