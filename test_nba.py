from nba_api.stats.static import players
from nba_api.stats.endpoints import commonplayerinfo
import json

print("Connecting to NBA servers...")

# Search for LeBron James' player ID
nba_players = players.find_players_by_full_name('LeBron James')
if nba_players:
    player_id = nba_players[0]['id']
    
    # Fetch his common player information
    player_info = commonplayerinfo.CommonPlayerInfo(player_id=player_id)
    header = player_info.get_dict()['resultSets'][0]['headers']
    data = player_info.get_dict()['resultSets'][0]['rowSet'][0]
    
    # Combine headers and data into a clean layout
    profile = dict(zip(header, data))
    
    print("\n🏀 --- NBA API CONNECTION SUCCESSFUL --- 🏀")
    print(f"Player: {profile['DISPLAY_FIRST_LAST']}")
    print(f"Team: {profile['TEAM_CITY']} {profile['TEAM_NAME']}")
    print(f"Position: {profile['POSITION']}")
    print(f"Experience: {profile['SEASON_EXP']} years")
else:
    print("Could not find the player, but connected successfully!")
