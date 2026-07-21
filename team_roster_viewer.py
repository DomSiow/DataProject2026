import os
import requests
import pandas as pd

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
    except Exception as e:
        print(f"⚠️ Could not fetch live injury report ({e}). Assuming full health.")
        
    return out_players

def view_team_roster():
    # Ensure player efficiency data exists
    if not os.path.exists('player_efficiency.csv'):
        print("❌ Error: 'player_efficiency.csv' not found. Run python3 get_player_impact.py first!")
        return

    player_df = pd.read_csv('player_efficiency.csv')
    
    print("==========================================")
    print("       NBA TEAM ROSTER & STATS VIEWER     ")
    print("==========================================")
    
    target_team = input("Enter Team Abbreviation (e.g., OKC, BOS, LAL): ").strip().upper()
    
    # Filter players by team abbreviation
    team_players = player_df[player_df['TEAM_ABBREVIATION'] == target_team].copy()
    
    if team_players.empty:
        print(f"❌ No players found for abbreviation '{target_team}'. Check spelling and try again.")
        return

    # Check if necessary stats exist in dataframe, otherwise fill with 0
    for stat in ['REB', 'AST', 'MIN']:
        if stat not in team_players.columns:
            team_players[stat] = 0.0

    # Sort by minutes played to show main rotation first
    team_players = team_players.sort_values(by='MIN', ascending=False).reset_index(drop=True)

    # Fetch live injuries from ESPN
    print("🔎 Checking live injury reports...")
    out_players = fetch_live_out_players()

    print(f"\n==========================================")
    print(f" 🏀 {target_team} ROSTER & AVAILABILITY REPORT")
    print(f"==========================================")
    print(f"{'PLAYER NAME':<22} | {'PPG':<5} | {'RPG':<5} | {'APG':<5} | {'STATUS'}")
    print("-" * 58)

    for _, row in team_players.iterrows():
        name = row['PLAYER_NAME']
        pts = row['PTS'] if 'PTS' in row else 0.0
        reb = row['REB'] if 'REB' in row else 0.0
        ast = row['AST'] if 'AST' in row else 0.0
        
        is_out = name in out_players
        status = "🔴 OUT" if is_out else "🟢 ACTIVE"
        
        print(f"{name:<22} | {pts:<5.1f} | {reb:<5.1f} | {ast:<5.1f} | {status}")

    print("==========================================")

if __name__ == "__main__":
    view_team_roster()