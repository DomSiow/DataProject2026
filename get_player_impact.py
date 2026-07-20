import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerstats

def fetch_player_efficiency():
    print("Fetching active player stats from NBA API...")
    
    # Fetch base stats per game for the current season
    stats = leaguedashplayerstats.LeagueDashPlayerStats(
        season='2025-26',
        per_mode_detailed='PerGame'
    ).get_data_frames()[0]

    # Calculate Game Efficiency Rating (EFF)
    # EFF = (PTS + REB + AST + STL + BLK) - ((FGA - FGM) + (FTA - FTM) + TOV)
    stats['EFF'] = (
        stats['PTS'] + stats['REB'] + stats['AST'] + 
        stats['STL'] + stats['BLK'] - stats['TOV'] - 
        (stats['FGA'] - stats['FGM']) - 
        (stats['FTA'] - stats['FTM'])
    )

    # Clean and filter key columns
    df = stats[['PLAYER_ID', 'PLAYER_NAME', 'TEAM_ABBREVIATION', 'MIN', 'EFF', 'PTS']].copy()
    
    # Save locally to avoid hitting the API repeatedly
    df.to_csv('player_efficiency.csv', index=False)
    print("✅ Successfully created 'player_efficiency.csv'!")
    return df

if __name__ == "__main__":
    fetch_player_efficiency()