import time
import pandas as pd
from nba_api.stats.endpoints import teamgamelog
from nba_api.stats.static import teams

# 1. Look up the unique ID for the Oklahoma City Thunder
team_lookup = teams.find_teams_by_full_name('Oklahoma City Thunder')
okc_id = team_lookup[0]['id']

print(f"Found team ID for OKC Thunder: {okc_id}")
print("Fetching 2025-26 regular season game logs from NBA servers...")

# 2. Fetch the game logs for the 2025-26 regular season
log = teamgamelog.TeamGameLog(team_id=okc_id, season='2025-26', season_type_all_star='Regular Season')

# 3. Convert the server response into a clean Pandas DataFrame
df = log.get_data_frames()[0]

# 4. Show a quick preview of the raw columns
print("\nSuccess! Here are the available columns:")
print(list(df.columns))

# 5. Save the data offline to prevent getting rate-limited
output_filename = "okc_season_log.csv"
df.to_csv(output_filename, index=False)
print(f"\nData successfully saved offline to {output_filename}!")