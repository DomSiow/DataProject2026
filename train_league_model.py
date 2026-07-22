import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

def train_model():
    dataset_path = 'league_matchup_features.csv'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"❌ Error: Missing '{dataset_path}'. Please run your data preparation script first!")

    print(f"📂 Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)

    feature_cols = [
        'HOME_B2B', 'AWAY_B2B', 'DIFF_DAYS_REST', 'DIFF_TRAVEL_MILES',
        'DIFF_PTS_ROLL5', 'DIFF_POSS_ROLL5', 'DIFF_OFF_RATING_ROLL5', 
        'DIFF_NET_RATING_ROLL5', 'DIFF_TS_PCT_ROLL5', 'DIFF_EFG_PCT_ROLL5', 
        'DIFF_TOV_PCT_ROLL5', 'DIFF_FT_RATE_ROLL5', 'DIFF_OREB_PCT_ROLL5',
        'DIFF_PLUS_MINUS_ROLL5', 'DIFF_ROTATION_EFF'
    ]

    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"❌ Missing expected feature columns in CSV: {missing_cols}")

    X = df[feature_cols]
    y = df['TARGET_HOME_WIN']

    print(f"📊 Dataset shape: {X.shape[0]} matchups, {X.shape[1]} features.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("🤖 Training Logistic Regression classification model (EPM-Integrated)...")
    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train, y_train)

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"🔄 5-Fold Cross-Validation Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    print("\n------------------------------------------")
    print("📈 MODEL TRAINING PERFORMANCE RESULTS")
    print(f"   Test Accuracy: {acc * 100:.2f}%")
    print(f"   ROC-AUC Score: {roc_auc:.4f}")
    print("------------------------------------------")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\n🔍 Feature Coefficients:")
    coef_df = pd.DataFrame({'Feature': feature_cols, 'Coefficient': model.coef_[0]})
    coef_df = coef_df.sort_values(by='Coefficient', ascending=False)
    for _, row in coef_df.iterrows():
        print(f"   {row['Feature']:<25} : {row['Coefficient']:.4f}")

    model_filename = 'nba_model.pkl'
    joblib.dump(model, model_filename)
    print(f"\n✅ Successfully saved trained model to '{model_filename}'!")

if __name__ == "__main__":
    train_model()