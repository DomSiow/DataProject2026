import os
from datetime import datetime
import pandas as pd
import numpy as np
from nba_api.stats.endpoints import leaguegamelog

def get_current_nba_season():
    """Returns the active NBA season string formatted for nba_api (e.g., '2026-27')."""
    now = datetime.now()
    start_year = now.year if now.month >= 10 else now.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"

def calculate_baseline_rotation_eff():
    """Calculates baseline top-8 minutes-weighted efficiency for each team from player_efficiency.csv."""
    if not os.path.exists('player_efficiency.csv'):
        raise FileNotFoundError("Missing 'player_efficiency.csv'! Please run your player stats script first.")
    
    player_df = pd.read_csv('player_efficiency.csv')
    team_eff_map = {}

    for team, group in player_df.groupby('TEAM_ABBREVIATION'):
        # Sort by minutes played and take top 8 players
        top_8 = group.sort_values(by='MIN', ascending=False).head(8)
        
        total_min = top_8['MIN'].sum()
        if total_min > 0:
            weighted_eff = (top_8['EFF'] * top_8['MIN']).sum() / total_min
        else:
            weighted_eff = 0
            
        team_eff_map[team] = weighted_eff

    return team_eff_map

def build_matchup_dataset():
    season = get_current_nba_season()
    print(f"1/4 Fetching league-wide game logs from NBA API for the {season} season...")
    
    gamelog = leaguegamelog.LeagueGameLog(
        season=season, 
        player_or_team_abbreviation='T'
    ).get_data_frames()[0]

    # 🔴 ADD THIS LINE SO predict_any_game.py CAN READ IT FROM DISK
    gamelog.to_csv('league_game_logs.csv', index=False)

    # Clean & Sort
    gamelog['GAME_DATE'] = pd.to_datetime(gamelog['GAME_DATE'])
    gamelog = gamelog.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    print("2/4 Computing rolling advanced indicators, points, turnovers, and back-to-back flags...")
    processed_teams = []
    for team_id, group in gamelog.groupby('TEAM_ID'):
        group = group.sort_values('GAME_DATE').copy()
        
        group['WIN'] = (group['WL'] == 'W').astype(int)
        group['DAYS_REST'] = group['GAME_DATE'].diff().dt.days
        group['IS_B2B'] = (group['DAYS_REST'] == 1).astype(int)

        # Compute Effective Field Goal Percentage: (FGM + 0.5 * FG3M) / FGA
        group['EFG_PCT'] = (group['FGM'] + 0.5 * group['FG3M']) / group['FGA']

        # 5-Game Rolling Averages (Traditional + Advanced Efficiency Metrics)
        group['PTS_ROLL5'] = group['PTS'].shift(1).rolling(5, min_periods=3).mean()
        group['EFG_PCT_ROLL5'] = group['EFG_PCT'].shift(1).rolling(5, min_periods=3).mean()
        group['TOV_ROLL5'] = group['TOV'].shift(1).rolling(5, min_periods=3).mean()
        group['PLUS_MINUS_ROLL5'] = group['PLUS_MINUS'].shift(1).rolling(5, min_periods=3).mean()

        processed_teams.append(group)

    df_all = pd.concat(processed_teams, ignore_index=True)

    print("3/4 Pairing Home vs Away matchups...")
    home_df = df_all[df_all['MATCHUP'].str.contains(r'vs\.')].copy()
    away_df = df_all[df_all['MATCHUP'].str.contains('@')].copy()

    matchups = pd.merge(
        home_df, away_df, 
        on='GAME_ID', 
        suffixes=('_HOME', '_AWAY')
    )

    print("4/4 Injecting baseline rotation efficiency & advanced differentials...")
    team_eff_map = calculate_baseline_rotation_eff()

    matchups['HOME_ROTATION_EFF'] = matchups['TEAM_ABBREVIATION_HOME'].map(team_eff_map)
    matchups['AWAY_ROTATION_EFF'] = matchups['TEAM_ABBREVIATION_AWAY'].map(team_eff_map)

    # Compute Advanced Differentials
    matchups['DIFF_PTS_ROLL5'] = matchups['PTS_ROLL5_HOME'] - matchups['PTS_ROLL5_AWAY']
    matchups['DIFF_EFG_PCT_ROLL5'] = matchups['EFG_PCT_ROLL5_HOME'] - matchups['EFG_PCT_ROLL5_AWAY']
    matchups['DIFF_TOV_ROLL5'] = matchups['TOV_ROLL5_HOME'] - matchups['TOV_ROLL5_AWAY']
    matchups['DIFF_PLUS_MINUS_ROLL5'] = matchups['PLUS_MINUS_ROLL5_HOME'] - matchups['PLUS_MINUS_ROLL5_AWAY']
    matchups['DIFF_ROTATION_EFF'] = matchups['HOME_ROTATION_EFF'] - matchups['AWAY_ROTATION_EFF']

    feature_cols = [
        'GAME_ID', 'GAME_DATE_HOME', 
        'TEAM_ABBREVIATION_HOME', 'TEAM_ABBREVIATION_AWAY',
        'WIN_HOME', 'IS_B2B_HOME', 'IS_B2B_AWAY',
        'DIFF_PTS_ROLL5', 'DIFF_EFG_PCT_ROLL5', 'DIFF_TOV_ROLL5',
        'DIFF_PLUS_MINUS_ROLL5', 'DIFF_ROTATION_EFF'
    ]

    final_df = matchups[feature_cols].dropna().reset_index(drop=True)
    
    final_df = final_df.rename(columns={
        'WIN_HOME': 'TARGET_HOME_WIN',
        'IS_B2B_HOME': 'HOME_B2B',
        'IS_B2B_AWAY': 'AWAY_B2B'
    })

    final_df.to_csv('league_matchup_features.csv', index=False)
    print(f"✅ Created advanced 'league_matchup_features.csv' with {len(final_df)} processed matchup rows!")

if __name__ == "__main__":
    build_matchup_dataset()