import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_model():
    if not os.path.exists('league_matchup_features.csv'):
        print("❌ Error: 'league_matchup_features.csv' not found. Run prepare_matchup_data.py first!")
        return

    # Load paired matchup features
    print("📊 Loading processed matchup dataset...")
    df = pd.read_csv("league_matchup_features.csv")

    # Define features and target matching the upgraded advanced pipeline
    feature_cols = [
        'HOME_B2B', 
        'AWAY_B2B',
        'DIFF_PTS_ROLL5', 
        'DIFF_EFG_PCT_ROLL5', 
        'DIFF_TOV_ROLL5', 
        'DIFF_PLUS_MINUS_ROLL5',
        'DIFF_ROTATION_EFF'
    ]

    X = df[feature_cols]
    y = df['TARGET_HOME_WIN']

    # Train/Test Split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Logistic Regression Model
    print("🤖 Training Logistic Regression Model with advanced metrics...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluate
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("============ LEAGUE-WIDE MODEL TRAINED ============")
    print(f" Model Accuracy on Test Matchups: {acc * 100:.2f}%\n")

    print("--- Feature Weights (Positive = Favors Home Team) ---")
    for col, coef in zip(feature_cols, model.coef_[0]):
        print(f"  {col:<25} : {coef:.4f}")
    print("====================================================")

    # Save the trained model for predict_any_game.py
    joblib.dump(model, 'nba_model.pkl')
    print("✅ Saved upgraded trained model to 'nba_model.pkl'")

if __name__ == "__main__":
    train_model()