import os
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
from nba_api.stats.endpoints import leaguegamelog, playerestimatedmetrics
from nba_api.stats.static import teams

ARENA_COORDS = {
    'ATL': (33.7573, -84.3963), 'BOS': (42.3662, -71.0621), 'BKN': (40.6826, -73.9754),
    'CHA': (35.2251, -80.8392), 'CHI': (41.8807, -87.6742), 'CLE': (41.4965, -81.6882),
    'DAL': (32.7905, -96.8103), 'DEN': (39.7487, -105.0076), 'DET': (42.3411, -83.0553),
    'GSW': (37.7680, -122.3877), 'HOU': (29.7508, -95.3621), 'IND': (39.7640, -86.1555),
    'LAC': (34.0430, -118.2673), 'LAL': (34.0430, -118.2673), 'MEM': (35.1382, -90.0505),
    'MIA': (25.7814, -80.1870), 'MIL': (43.0451, -87.9172), 'MIN': (44.9794, -93.2761),
    'NOP': (29.9490, -90.0821), 'NYK': (40.7505, -73.9934), 'OKC': (35.4634, -97.5151),
    'ORL': (28.5392, -81.3836), 'PHI': (39.9012, -75.1719), 'PHX': (33.4457, -112.0712),
    'POR': (45.5316, -122.6668), 'SAC': (38.5802, -121.4997), 'SAS': (29.4270, -98.4375),
    'TOR': (43.6435, -79.3791), 'UTA': (40.7683, -111.9011), 'WAS': (38.8981, -77.0209)
}

def haversine_miles(coord1, coord2):
    if not coord1 or not coord2:
        return 0.0
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    R = 3958.8
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def get_current_nba_season():
    now = datetime.now()
    start_year = now.year if now.month >= 10 else now.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"

def fetch_advanced_player_impact_metrics(season):
    print("🧠 Fetching official advanced player impact estimates...")
    try:
        metrics_df = playerestimatedmetrics.PlayerEstimatedMetrics(season=season).get_data_frames()[0]
        metrics_df.to_csv('player_impact_metrics.csv', index=False)
        return metrics_df
    except Exception as e:
        print(f"⚠️ Advanced player impact fetch warning ({e}).")
    return None

def build_matchup_dataset():
    season = get_current_nba_season()
    print(f"1/4 Fetching league-wide game logs from NBA API for the {season} season...")
    
    gamelog = leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation='T').get_data_frames()[0]
    gamelog.to_csv('league_game_logs.csv', index=False)
    gamelog['GAME_DATE'] = pd.to_datetime(gamelog['GAME_DATE'])
    gamelog = gamelog.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)

    fetch_advanced_player_impact_metrics(season)

    print("2/4 Computing ratings, travel distance, and SOS adjustments...")
    processed_teams = []
    global_poss = gamelog['FGA'] + (0.4 * gamelog['FTA']) + gamelog['TOV'] - gamelog['OREB']
    gamelog['TEMP_OFF_RTG'] = (gamelog['PTS'] / global_poss.replace(0, np.nan)) * 100
    league_avg_eff = gamelog['TEMP_OFF_RTG'].mean()

    for team_id, group in gamelog.groupby('TEAM_ID'):
        group = group.sort_values('GAME_DATE').copy()
        team_abbr = group['TEAM_ABBREVIATION'].iloc[0]
        group['WIN'] = (group['WL'] == 'W').astype(int)
        
        travel_miles = []
        current_home_coord = ARENA_COORDS.get(team_abbr, (38.8981, -77.0209))
        prev_loc = current_home_coord
        adjusted_off_ratings = []

        for _, row in group.iterrows():
            matchup_str = str(row['MATCHUP'])
            if '@' in matchup_str:
                opp_abbr = matchup_str.split('@')[-1].strip()
                current_loc = ARENA_COORDS.get(opp_abbr, prev_loc)
            else:
                current_loc = current_home_coord
                opp_abbr = team_abbr
            
            dist = haversine_miles(prev_loc, current_loc) if len(travel_miles) > 0 else 0.0
            travel_miles.append(dist)
            prev_loc = current_loc

            opp_games = gamelog[(gamelog['TEAM_ABBREVIATION'] == opp_abbr) & (gamelog['GAME_DATE'] < row['GAME_DATE'])]
            if not opp_games.empty:
                opp_poss = opp_games['FGA'] + (0.4 * opp_games['FTA']) + opp_games['TOV'] - opp_games['OREB']
                opp_def_rtg = (opp_games['PTS'] / opp_poss.replace(0, np.nan)).mean() * 100
                sos_multiplier = league_avg_eff / opp_def_rtg if opp_def_rtg > 0 else 1.0
            else:
                sos_multiplier = 1.0
                
            game_poss = row['FGA'] + (0.4 * row['FTA']) + row['TOV'] - row['OREB']
            raw_off_rtg = (row['PTS'] / max(game_poss, 1)) * 100
            adjusted_off_ratings.append(raw_off_rtg * sos_multiplier)

        group['TRAVEL_MILES'] = travel_miles
        group['OFF_RATING'] = adjusted_off_ratings
        group['DAYS_REST'] = group['GAME_DATE'].diff().dt.days.fillna(3)
        group['IS_B2B'] = (group['DAYS_REST'] == 1).astype(int)

        group['POSS'] = group['FGA'] + (0.4 * group['FTA']) + group['TOV'] - group['OREB']
        group['POSS'] = group['POSS'].replace(0, np.nan)
        group['TS_PCT'] = group['PTS'] / (2 * (group['FGA'] + (0.44 * group['FTA'])))
        group['TS_PCT'] = group['TS_PCT'].replace(0, np.nan)
        group['EFG_PCT'] = (group['FGM'] + 0.5 * group['FG3M']) / group['FGA'].replace(0, np.nan)
        group['TOV_PCT'] = group['TOV'] / group['POSS']
        group['FT_RATE'] = group['FTA'] / group['FGA'].replace(0, np.nan)

        group['PTS_ROLL5'] = group['PTS'].shift(1).rolling(5, min_periods=3).mean()
        group['POSS_ROLL5'] = group['POSS'].shift(1).rolling(5, min_periods=3).mean()
        group['OFF_RATING_ROLL5'] = group['OFF_RATING'].shift(1).rolling(5, min_periods=3).mean()
        group['TS_PCT_ROLL5'] = group['TS_PCT'].shift(1).rolling(5, min_periods=3).mean()
        group['EFG_PCT_ROLL5'] = group['EFG_PCT'].shift(1).rolling(5, min_periods=3).mean()
        group['TOV_PCT_ROLL5'] = group['TOV_PCT'].shift(1).rolling(5, min_periods=3).mean()
        group['FT_RATE_ROLL5'] = group['FT_RATE'].shift(1).rolling(5, min_periods=3).mean()
        group['OREB_ROLL5'] = group['OREB'].shift(1).rolling(5, min_periods=3).mean()
        group['DREB_ROLL5'] = group['DREB'].shift(1).rolling(5, min_periods=3).mean()
        group['PLUS_MINUS_ROLL5'] = group['PLUS_MINUS'].shift(1).rolling(5, min_periods=3).mean()
        group['TRAVEL_MILES_ROLL5'] = group['TRAVEL_MILES'].shift(1).rolling(5, min_periods=3).mean()
        group['DAYS_REST_ROLL'] = group['DAYS_REST'].shift(1)
        group['IS_B2B_ROLL'] = group['IS_B2B'].shift(1)

        processed_teams.append(group)

    df_all = pd.concat(processed_teams, ignore_index=True)

    print("3/4 Pairing Home vs Away matchups & deriving Net Ratings...")
    home_df = df_all[df_all['MATCHUP'].str.contains(r'vs\.')].copy()
    away_df = df_all[df_all['MATCHUP'].str.contains('@')].copy()
    matchups = pd.merge(home_df, away_df, on='GAME_ID', suffixes=('_HOME', '_AWAY'))

    matchups['DEF_RATING_ROLL5_HOME'] = matchups['OFF_RATING_ROLL5_AWAY']
    matchups['DEF_RATING_ROLL5_AWAY'] = matchups['OFF_RATING_ROLL5_HOME']
    matchups['NET_RATING_ROLL5_HOME'] = matchups['OFF_RATING_ROLL5_HOME'] - matchups['DEF_RATING_ROLL5_HOME']
    matchups['NET_RATING_ROLL5_AWAY'] = matchups['OFF_RATING_ROLL5_AWAY'] - matchups['DEF_RATING_ROLL5_AWAY']

    matchups['OREB_PCT_ROLL5_HOME'] = matchups['OREB_ROLL5_HOME'] / (matchups['OREB_ROLL5_HOME'] + matchups['DREB_ROLL5_AWAY']).replace(0, np.nan)
    matchups['OREB_PCT_ROLL5_AWAY'] = matchups['OREB_ROLL5_AWAY'] / (matchups['OREB_ROLL5_AWAY'] + matchups['DREB_ROLL5_HOME']).replace(0, np.nan)

    print("4/4 Integrating Estimated Player Impact (EPM-style) Rotation Scores...")
    team_impact = {}
    if os.path.exists('player_impact_metrics.csv'):
        impact_df = pd.read_csv('player_impact_metrics.csv')
        # Use nba_api static teams module to map team IDs to 3-letter abbreviations cleanly
        nba_teams = teams.get_teams()
        id_to_abbr = {team['id']: team['abbreviation'] for team in nba_teams}
        
        if 'TEAM_ID' in impact_df.columns:
            impact_df['TEAM_ABBREVIATION'] = impact_df['TEAM_ID'].map(id_to_abbr)
            team_impact = impact_df.groupby('TEAM_ABBREVIATION')['E_NET_RATING'].mean().to_dict()

    matchups['HOME_ROTATION_EFF'] = matchups['TEAM_ABBREVIATION_HOME'].map(team_impact).fillna(0.0)
    matchups['AWAY_ROTATION_EFF'] = matchups['TEAM_ABBREVIATION_AWAY'].map(team_impact).fillna(0.0)

    matchups['DIFF_PTS_ROLL5'] = matchups['PTS_ROLL5_HOME'] - matchups['PTS_ROLL5_AWAY']
    matchups['DIFF_POSS_ROLL5'] = matchups['POSS_ROLL5_HOME'] - matchups['POSS_ROLL5_AWAY']
    matchups['DIFF_OFF_RATING_ROLL5'] = matchups['OFF_RATING_ROLL5_HOME'] - matchups['OFF_RATING_ROLL5_AWAY']
    matchups['DIFF_NET_RATING_ROLL5'] = matchups['NET_RATING_ROLL5_HOME'] - matchups['NET_RATING_ROLL5_AWAY']
    matchups['DIFF_TS_PCT_ROLL5'] = matchups['TS_PCT_ROLL5_HOME'] - matchups['TS_PCT_ROLL5_AWAY']
    matchups['DIFF_EFG_PCT_ROLL5'] = matchups['EFG_PCT_ROLL5_HOME'] - matchups['EFG_PCT_ROLL5_AWAY']
    matchups['DIFF_TOV_PCT_ROLL5'] = matchups['TOV_PCT_ROLL5_HOME'] - matchups['TOV_PCT_ROLL5_AWAY']
    matchups['DIFF_FT_RATE_ROLL5'] = matchups['FT_RATE_ROLL5_HOME'] - matchups['FT_RATE_ROLL5_AWAY']
    matchups['DIFF_OREB_PCT_ROLL5'] = matchups['OREB_PCT_ROLL5_HOME'] - matchups['OREB_PCT_ROLL5_AWAY']
    matchups['DIFF_PLUS_MINUS_ROLL5'] = matchups['PLUS_MINUS_ROLL5_HOME'] - matchups['PLUS_MINUS_ROLL5_AWAY']
    matchups['DIFF_ROTATION_EFF'] = matchups['HOME_ROTATION_EFF'] - matchups['AWAY_ROTATION_EFF']
    matchups['DIFF_DAYS_REST'] = matchups['DAYS_REST_ROLL_HOME'] - matchups['DAYS_REST_ROLL_AWAY']
    matchups['DIFF_TRAVEL_MILES'] = matchups['TRAVEL_MILES_ROLL5_HOME'] - matchups['TRAVEL_MILES_ROLL5_AWAY']

    matchups['HOME_B2B'] = matchups['IS_B2B_ROLL_HOME']
    matchups['AWAY_B2B'] = matchups['IS_B2B_ROLL_AWAY']

    feature_cols = [
        'GAME_ID', 'GAME_DATE_HOME', 
        'TEAM_ABBREVIATION_HOME', 'TEAM_ABBREVIATION_AWAY',
        'WIN_HOME', 'HOME_B2B', 'AWAY_B2B', 'DIFF_DAYS_REST', 'DIFF_TRAVEL_MILES',
        'DIFF_PTS_ROLL5', 'DIFF_POSS_ROLL5', 'DIFF_OFF_RATING_ROLL5', 
        'DIFF_NET_RATING_ROLL5', 'DIFF_TS_PCT_ROLL5', 'DIFF_EFG_PCT_ROLL5', 
        'DIFF_TOV_PCT_ROLL5', 'DIFF_FT_RATE_ROLL5', 'DIFF_OREB_PCT_ROLL5',
        'DIFF_PLUS_MINUS_ROLL5', 'DIFF_ROTATION_EFF'
    ]

    final_df = matchups[feature_cols].dropna().reset_index(drop=True)
    final_df = final_df.rename(columns={'WIN_HOME': 'TARGET_HOME_WIN'})
    final_df.to_csv('league_matchup_features.csv', index=False)
    print(f"✅ Created EPM-Integrated Dataset with {len(final_df)} matchup rows!")

if __name__ == "__main__":
    build_matchup_dataset()