import os

print("🔄 Starting Full NBA Pipeline Update...")

# Step 1: Fetch fresh player data (captures trades)
os.system("python3 get_player_impact.py")

# Step 2: Fetch fresh league game logs
os.system("python3 get_league_data.py")

# Step 3: Prepare advanced matchup features
os.system("python3 prepare_matchup_data.py")

# Step 4: Retrain the model
os.system("python3 train_league_model.py")

print("✨ Pipeline complete! You are ready to run python3 predict_any_game.py")