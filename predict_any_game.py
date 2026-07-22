import os
from datetime import datetime
import requests
import pandas as pd
import numpy as np
import joblib
from nba_api.stats.endpoints import scheduleleaguev2, playerestimatedmetrics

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

def fetch_live_out_players():
    url = "https://www.espn.com/nba/injuries"
    headers = {'User-Agent': 'Mozilla/5.0'}
    out_players = set()
    try:
        response = requests.get(url, headers=headers, timeout=10)
        tables = pd.read_html(response.text)
        for table in tables:
            if 'NAME' in table.columns and 'STATUS' in table.columns:
                out_rows = table[table['STATUS'].str.contains('Out', case=False, na=False)]
                for name in out_rows['NAME']:
                    clean_name = name.split(' PG')[0].split(' SG')[0].split(' SF')[0].split(' PF')[0].split(' C')[0]
                    out_players.add(clean_name.strip())
        print(f"🏥 Live Injury Report Loaded ({len(out_players)} players listed OUT league-wide).")
    except Exception as e:
        print(f"⚠️ Could not fetch live injury report ({e}). Proceeding assuming full health.")
    return out_players

def calculate_team_rolling_stats(team_abbr, game_logs):
    team_games = game_logs[game_logs['TEAM_ABBREVIATION'] == team_abbr].copy()
    if team_games.empty or len(team_games) < 5:
        print(f"⚠️ Not enough recent game data found for {team_abbr}!")
        return None

    game_logs['GAME_DATE'] = pd.to_datetime(game_logs['GAME_DATE'])
    team_games['GAME_DATE'] = pd.to_datetime(team_games['GAME_DATE'])
    team_games = team_games.sort_values('GAME_DATE', ascending=True).reset_index(drop=True)

    global_poss = game_logs['FGA'] + (0.4 * game_logs['FTA']) + game_logs['TOV'] - game_logs['OREB']
    game_logs['TEMP_OFF_RTG'] = (game_logs['PTS'] / global_poss.replace(0, np.nan)) * 100
    league_avg_eff = game_logs['TEMP_OFF_RTG'].mean()

    travel_miles = []
    current_home_coord = ARENA_COORDS.get(team_abbr, (38.8981, -77.0209))
    prev_loc = current_home_coord
    adjusted_off_ratings = []

    for _, row in team_games.iterrows():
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

        opp_games = game_logs[(game_logs['TEAM_ABBREVIATION'] == opp_abbr) & (game_logs['GAME_DATE'] < row['GAME_DATE'])]
        if not opp_games.empty:
            opp_poss = opp_games['FGA'] + (0.4 * opp_games['FTA']) + opp_games['TOV'] - opp_games['OREB']
            opp_def_rtg = (opp_games['PTS'] / opp_poss.replace(0, np.nan)).mean() * 100
            sos_multiplier = league_avg_eff / opp_def_rtg if opp_def_rtg > 0 else 1.0
        else:
            sos_multiplier = 1.0
            
        game_poss = row['FGA'] + (0.4 * row['FTA']) + row['TOV'] - row['OREB']
        raw_off_rtg = (row['PTS'] / max(game_poss, 1)) * 100
        adjusted_off_ratings.append(raw_off_rtg * sos_multiplier)

    team_games['TRAVEL_MILES'] = travel_miles
    team_games['ADJ_OFF_RATING'] = adjusted_off_ratings

    team_games['DAYS_REST'] = team_games['GAME_DATE'].diff().dt.days.fillna(3)
    team_games['POSS'] = team_games['FGA'] + (0.4 * team_games['FTA']) + team_games['TOV'] - team_games['OREB']
    team_games['POSS'] = team_games['POSS'].replace(0, np.nan)

    team_games['TS_PCT'] = team_games['PTS'] / (2 * (team_games['FGA'] + (0.44 * team_games['FTA'])))
    team_games['EFG_PCT'] = (team_games['FGM'] + 0.5 * team_games['FG3M']) / team_games['FGA'].replace(0, np.nan)
    team_games['TOV_PCT'] = team_games['TOV'] / team_games['POSS']
    team_games['FT_RATE'] = team_games['FTA'] / team_games['FGA'].replace(0, np.nan)

    last_5 = team_games.tail(5)
    last_row = team_games.iloc[-1]
    today = pd.Timestamp.now().floor('D')
    days_rest = int((today - last_row['GAME_DATE']).days)
    is_b2b = 1 if days_rest == 1 else 0

    return {
        'days_rest': days_rest,
        'b2b': is_b2b,
        'travel_miles': last_5['TRAVEL_MILES'].mean(),
        'pts': last_5['PTS'].mean(),
        'poss': last_5['POSS'].mean(),
        'off_rating': last_5['ADJ_OFF_RATING'].mean(),
        'ts_pct': last_5['TS_PCT'].mean(),
        'efg_pct': last_5['EFG_PCT'].mean(),
        'tov_pct': last_5['TOV_PCT'].mean(),
        'ft_rate': last_5['FT_RATE'].mean(),
        'oreb': last_5['OREB'].mean(),
        'dreb': last_5['DREB'].mean(),
        'plus_minus': last_5['PLUS_MINUS'].mean()
    }

def get_live_estimated_rotation_score(team_abbr, out_players):
    season = get_current_nba_season()
    try:
        metrics_df = playerestimatedmetrics.PlayerEstimatedMetrics(season=season).get_data_frames()[0]
        team_players = metrics_df[metrics_df['TEAM_ID'].astype(str).str.contains(team_abbr, case=False, na=False)].sort_values(by='MIN', ascending=False)
        
        if team_players.empty:
            # Fallback filter matching if TEAM_ABBREVIATION is present
            if 'TEAM_ABBREVIATION' in metrics_df.columns:
                team_players = metrics_df[metrics_df['TEAM_ABBREVIATION'] == team_abbr].sort_values(by='MIN', ascending=False)

        if team_players.empty:
            print(f"⚠️ Warning: No estimated impact metrics found for {team_abbr}.")
            return 0.0

        top_players = team_players.head(10).reset_index(drop=True)
        active_players = top_players[~top_players['PLAYER_NAME'].isin(out_players)]
        
        print(f"\n--- {team_abbr} Rotation Availability (Estimated Impact) ---")
        for _, row in top_players.iterrows():
            is_out = row['PLAYER_NAME'] in out_players
            status_flag = "🔴 OUT" if is_out else "🟢 ACTIVE"
            print(f"  {status_flag} | {row['PLAYER_NAME']:<22} (E-NET: {row['E_NET_RATING']:.2f}, MIN: {row['MIN']:.1f})")
        
        top_8 = active_players.head(8)
        if top_8.empty:
            return 0.0
            
        return (top_8['E_NET_RATING'] * top_8['MIN']).sum() / top_8['MIN'].sum()
    except Exception as e:
        print(f"⚠️ Live estimated impact fetch error ({e}). Defaulting rotation score to 0.0.")
        return 0.0

def find_upcoming_game(team_abbr):
    season = get_current_nba_season()
    print(f"🔎 Querying {season} NBA schedule feed for {team_abbr}'s next game...")
    try:
        sched_data = scheduleleaguev2.ScheduleLeagueV2(season=season).get_data_frames()[0]
        if sched_data.empty or 'gameDateTimeUTC' not in sched_data.columns:
            return None, None, None

        sched_data['gameDateTimeUTC'] = pd.to_datetime(sched_data['gameDateTimeUTC'])
        now = pd.Timestamp.now(tz='UTC')
        
        future_games = sched_data[
            (sched_data['gameDateTimeUTC'] >= now) & 
            ((sched_data['homeTeamTeamTricode'] == team_abbr) | (sched_data['awayTeamTeamTricode'] == team_abbr))
        ].sort_values('gameDateTimeUTC')

        if future_games.empty:
            return None, None, None

        next_game = future_games.iloc[0]
        return next_game['homeTeamTeamTricode'], next_game['awayTeamTeamTricode'], next_game['gameDateTimeUTC'].strftime('%Y-%m-%d %H:%M UTC')
    except Exception as e:
        print(f"⚠️ Schedule lookup error ({e}).")
        return None, None, None

def get_valid_team_input(prompt_msg, valid_teams):
    while True:
        val = input(prompt_msg).strip().upper()
        if val == 'EXIT':
            print("👋 Exiting program. Goodbye!")
            exit(0)
        if val in valid_teams:
            return val
        print(f"❌ Invalid team abbreviation '{val}'. Please enter a valid 3-letter team code.")

def blend_with_vegas_odds(model_prob):
    use_vegas = input("\nDo you want to blend with Vegas closing consensus moneyline odds? (y/n): ").strip().lower()
    if use_vegas != 'y':
        return model_prob
    try:
        american_odds = float(input("Enter Home Team American Odds (e.g., -150 or +130): ").strip())
        vegas_prob = 100 / (american_odds + 100) if american_odds > 0 else abs(american_odds) / (abs(american_odds) + 100)
        blended = (model_prob * 0.70) + (vegas_prob * 0.30)
        print(f"🎲 Vegas Implied: {vegas_prob*100:.1f}% | Blended Final: {blended*100:.1f}%")
        return blended
    except Exception as e:
        print(f"⚠️ Invalid odds format ({e}). Defaulting to model probability.")
        return model_prob

def predict_game():
    for file in ['nba_model.pkl', 'league_game_logs.csv']:
        if not os.path.exists(file):
            print(f"❌ Error: Missing required file '{file}'.")
            return

    model = joblib.load('nba_model.pkl')
    game_logs = pd.read_csv('league_game_logs.csv')
    valid_teams = set(game_logs['TEAM_ABBREVIATION'].unique())

    print("==========================================")
    print("    NBA AUTOMATED MATCHUP PREDICTOR      ")
    print("==========================================")
    print("  [1] Custom Matchup (Home & Away)")
    print("  [2] Next Scheduled Game Auto-Lookup")
    
    mode = input("Choice (1 or 2): ").strip()
    if mode == '2':
        target_team = get_valid_team_input("\nEnter Team Abbreviation (e.g., OKC): ", valid_teams)
        home_team, away_team, game_date = find_upcoming_game(target_team)
        if not home_team or not away_team:
            home_team = get_valid_team_input("Enter HOME team abbreviation: ", valid_teams)
            away_team = get_valid_team_input("Enter AWAY team abbreviation: ", valid_teams)
        else:
            print(f"\n📅 Game Found ({game_date}) | HOME: {home_team} vs AWAY: {away_team}")
    else:
        home_team = get_valid_team_input("\nEnter HOME team abbreviation: ", valid_teams)
        away_team = get_valid_team_input("Enter AWAY team abbreviation: ", valid_teams)

    out_players = fetch_live_out_players()

    home_stats = calculate_team_rolling_stats(home_team, game_logs)
    away_stats = calculate_team_rolling_stats(away_team, game_logs)

    if not home_stats or not away_stats:
        print("❌ Missing data for selected teams. Aborting.")
        return

    home_eff = get_live_estimated_rotation_score(home_team, out_players)
    away_eff = get_live_estimated_rotation_score(away_team, out_players)

    home_net_rating = home_stats['off_rating'] - (away_stats['off_rating'] * 0.98)
    away_net_rating = away_stats['off_rating'] - (home_stats['off_rating'] * 0.98)

    home_oreb_pct = home_stats['oreb'] / (home_stats['oreb'] + away_stats['dreb'])
    away_oreb_pct = away_stats['oreb'] / (away_stats['oreb'] + home_stats['dreb'])

    input_data = pd.DataFrame([{
        'HOME_B2B': home_stats['b2b'],
        'AWAY_B2B': away_stats['b2b'],
        'DIFF_DAYS_REST': home_stats['days_rest'] - away_stats['days_rest'],
        'DIFF_TRAVEL_MILES': home_stats['travel_miles'] - away_stats['travel_miles'],
        'DIFF_PTS_ROLL5': home_stats['pts'] - away_stats['pts'],
        'DIFF_POSS_ROLL5': home_stats['poss'] - away_stats['poss'],
        'DIFF_OFF_RATING_ROLL5': home_stats['off_rating'] - away_stats['off_rating'],
        'DIFF_NET_RATING_ROLL5': home_net_rating - away_net_rating,
        'DIFF_TS_PCT_ROLL5': home_stats['ts_pct'] - away_stats['ts_pct'],
        'DIFF_EFG_PCT_ROLL5': home_stats['efg_pct'] - away_stats['efg_pct'],
        'DIFF_TOV_PCT_ROLL5': home_stats['tov_pct'] - away_stats['tov_pct'],
        'DIFF_FT_RATE_ROLL5': home_stats['ft_rate'] - away_stats['ft_rate'],
        'DIFF_OREB_PCT_ROLL5': home_oreb_pct - away_oreb_pct,
        'DIFF_PLUS_MINUS_ROLL5': home_stats['plus_minus'] - away_stats['plus_minus'],
        'DIFF_ROTATION_EFF': home_eff - away_eff
    }])

    raw_win_prob = model.predict_proba(input_data)[0][1]
    win_prob = blend_with_vegas_odds(raw_win_prob)
    
    print("\n------------------------------------------")
    print(f"📊 FULLY INTEGRATED PREDICTION SUMMARY")
    print(f"   {home_team} SOS-Adj Off Rating: {home_stats['off_rating']:.1f} | {away_team}: {away_stats['off_rating']:.1f}")
    print(f"   {home_team} Active Impact (E-Net): {home_eff:.2f} | {away_team}: {away_eff:.2f}")
    print("------------------------------------------")
    print(f"🔥 Predicted Win Probability for {home_team}: {win_prob * 100:.1f}%")
    print(f"⚡ Predicted Win Probability for {away_team}: {(1 - win_prob) * 100:.1f}%")
    print("==========================================")

if __name__ == "__main__":
    predict_game()