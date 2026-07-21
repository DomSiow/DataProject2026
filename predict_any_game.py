import os
from datetime import datetime
import requests
import pandas as pd
import joblib
from nba_api.stats.endpoints import scheduleleaguev2

def get_current_nba_season():
    """Returns the active NBA season string formatted for nba_api (e.g., '2026-27')."""
    now = datetime.now()
    start_year = now.year if now.month >= 10 else now.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"

def fetch_live_out_players():
    """Scrapes live NBA injury tables from ESPN to detect players marked as 'Out'."""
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
    """Calculates 5-game rolling advanced/traditional metrics and back-to-back flags from local game logs."""
    team_games = game_logs[game_logs['TEAM_ABBREVIATION'] == team_abbr].copy()
    
    if team_games.empty or len(team_games) < 3:
        print(f"⚠️ Not enough recent game data found for {team_abbr}!")
        return None

    team_games['GAME_DATE'] = pd.to_datetime(team_games['GAME_DATE'])
    team_games = team_games.sort_values('GAME_DATE', ascending=True).reset_index(drop=True)

    # Compute Effective Field Goal Percentage locally if not already present
    if 'EFG_PCT' not in team_games.columns:
        team_games['EFG_PCT'] = (team_games['FGM'] + 0.5 * team_games['FG3M']) / team_games['FGA']

    last_5 = team_games.tail(5)

    pts = last_5['PTS'].mean()
    efg_pct = last_5['EFG_PCT'].mean()
    tov = last_5['TOV'].mean()
    plus_minus = last_5['PLUS_MINUS'].mean()

    last_game_date = last_5['GAME_DATE'].iloc[-1]
    today = pd.Timestamp.now().floor('D')
    is_b2b = 1 if (today - last_game_date).days == 1 else 0

    return {
        'pts': pts,
        'efg_pct': efg_pct,
        'tov': tov,
        'plus_minus': plus_minus,
        'b2b': is_b2b
    }

def get_active_rotation_score(team_abbr, player_df, out_players):
    """Filters out injured players and calculates active top-8 rotation efficiency score."""
    team_players = player_df[player_df['TEAM_ABBREVIATION'] == team_abbr].sort_values(by='MIN', ascending=False)
    
    if team_players.empty:
        print(f"⚠️ Warning: No player efficiency data found for {team_abbr}.")
        return 0.0

    top_players = team_players.head(10).reset_index(drop=True)
    active_players = top_players[~top_players['PLAYER_NAME'].isin(out_players)]
    
    print(f"\n--- {team_abbr} Rotation Availability ---")
    for _, row in top_players.iterrows():
        is_out = row['PLAYER_NAME'] in out_players
        status_flag = "🔴 OUT" if is_out else "🟢 ACTIVE"
        print(f"  {status_flag} | {row['PLAYER_NAME']:<22} (EFF: {row['EFF']:.1f}, PPG: {row['PTS']:.1f})")
    
    top_8 = active_players.head(8)
    if top_8['MIN'].sum() == 0:
        return 0.0
        
    return (top_8['EFF'] * top_8['MIN']).sum() / top_8['MIN'].sum()

def find_upcoming_game(team_abbr):
    """
    Fetches official NBA schedule to locate the team's next unplayed/upcoming game.
    Falls back gracefully if called during the offseason when no schedule exists.
    """
    season = get_current_nba_season()
    print(f"🔎 Querying {season} NBA schedule feed for {team_abbr}'s next game...")
    try:
        sched_data = scheduleleaguev2.ScheduleLeagueV2(season=season).get_data_frames()[0]
        
        if sched_data.empty or 'gameDateTimeUTC' not in sched_data.columns:
            print("🌴 Offseason Mode: No schedule published yet for this season.")
            return None, None, None

        sched_data['gameDateTimeUTC'] = pd.to_datetime(sched_data['gameDateTimeUTC'])
        now = pd.Timestamp.now(tz='UTC')
        
        future_games = sched_data[
            (sched_data['gameDateTimeUTC'] >= now) & 
            ((sched_data['homeTeamTeamTricode'] == team_abbr) | (sched_data['awayTeamTeamTricode'] == team_abbr))
        ].sort_values('gameDateTimeUTC')

        if future_games.empty:
            print(f"🌴 Offseason / All games completed for {team_abbr}.")
            return None, None, None

        next_game = future_games.iloc[0]
        home_team = next_game['homeTeamTeamTricode']
        away_team = next_game['awayTeamTeamTricode']
        game_date = next_game['gameDateTimeUTC'].strftime('%Y-%m-%d %H:%M UTC')

        return home_team, away_team, game_date

    except Exception as e:
        print(f"⚠️ Offseason or schedule lookup error ({e}).")
        return None, None, None

def predict_game():
    required_files = ['nba_model.pkl', 'league_game_logs.csv', 'player_efficiency.csv']
    for file in required_files:
        if not os.path.exists(file):
            print(f"❌ Error: Missing required file '{file}'.")
            return

    model = joblib.load('nba_model.pkl')
    game_logs = pd.read_csv('league_game_logs.csv')
    player_df = pd.read_csv('player_efficiency.csv')
    
    print("==========================================")
    print("    NBA AUTOMATED MATCHUP PREDICTOR      ")
    print("==========================================")
    print("Select Mode:")
    print("  [1] Custom Matchup (Enter Home & Away)")
    print("  [2] Next Scheduled Game Auto-Lookup (Enter 1 Team)")
    mode = input("Choice (1 or 2): ").strip()

    if mode == '2':
        target_team = input("\nEnter Team Abbreviation (e.g., OKC): ").strip().upper()
        home_team, away_team, game_date = find_upcoming_game(target_team)
        
        if not home_team or not away_team:
            print(f"❌ Fallback to custom entry.")
            home_team = input("Enter HOME team abbreviation: ").strip().upper()
            away_team = input("Enter AWAY team abbreviation: ").strip().upper()
        else:
            print(f"\n📅 Upcoming Scheduled Game Found! ({game_date})")
            print(f"🏀 Matchup: HOME = {home_team} | AWAY = {away_team}")
    else:
        home_team = input("\nEnter HOME team abbreviation (e.g., OKC): ").strip().upper()
        away_team = input("Enter AWAY team abbreviation (e.g., BOS): ").strip().upper()

    out_players = fetch_live_out_players()

    home_stats = calculate_team_rolling_stats(home_team, game_logs)
    away_stats = calculate_team_rolling_stats(away_team, game_logs)

    if not home_stats or not away_stats:
        print("❌ Invalid team abbreviation or missing data. Aborting.")
        return

    home_eff = get_active_rotation_score(home_team, player_df, out_players)
    away_eff = get_active_rotation_score(away_team, player_df, out_players)

    # Advanced Feature Differentials matching the training schema
    diff_pts = home_stats['pts'] - away_stats['pts']
    diff_efg = home_stats['efg_pct'] - away_stats['efg_pct']
    diff_tov = home_stats['tov'] - away_stats['tov']
    diff_plus_minus = home_stats['plus_minus'] - away_stats['plus_minus']
    diff_rotation_eff = home_eff - away_eff

    input_data = pd.DataFrame([{
        'HOME_B2B': home_stats['b2b'],
        'AWAY_B2B': away_stats['b2b'],
        'DIFF_PTS_ROLL5': diff_pts,
        'DIFF_EFG_PCT_ROLL5': diff_efg,
        'DIFF_TOV_ROLL5': diff_tov,
        'DIFF_PLUS_MINUS_ROLL5': diff_plus_minus,
        'DIFF_ROTATION_EFF': diff_rotation_eff
    }])

    win_prob = model.predict_proba(input_data)[0][1]
    
    print("\n------------------------------------------")
    print(f"📊 AUTOMATED MATCHUP SUMMARY")
    print(f"   {home_team} Last 5 Avg PTS: {home_stats['pts']:.1f} | {away_team}: {away_stats['pts']:.1f}")
    print(f"   {home_team} eFG% Roll5: {home_stats['efg_pct']:.3f} | {away_team}: {away_stats['efg_pct']:.3f}")
    print(f"   {home_team} Active Rotation EFF: {home_eff:.2f} | {away_team}: {away_eff:.2f}")
    print("------------------------------------------")
    print(f"🔥 Predicted Win Probability for {home_team}: {win_prob * 100:.1f}%")
    print(f"⚡ Predicted Win Probability for {away_team}: {(1 - win_prob) * 100:.1f}%")
    print("==========================================")

if __name__ == "__main__":
    predict_game()