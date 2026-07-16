import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load our prepared features
df = pd.read_csv("okc_model_features.csv")

# 2. Separate features (X) and the target variable (y)
# We drop non-numeric/metadata columns that the model can't calculate with
X = df.drop(columns=['GAME_DATE', 'MATCHUP', 'WON'])
y = df['WON']

# 3. Split into Training and Testing Sets
# We train the model on 80% of the games, and save 20% to test its accuracy.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Make Predictions on our Test Set
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1] # Probability of winning (class 1)

# 6. Evaluate how well it did
accuracy = accuracy_score(y_test, predictions)

print("============ MODEL TRAINING COMPLETE ============")
print(f"Model Accuracy on Test Games: {accuracy * 100:.2f}%\n")

# 7. Show which features the model found most important
# Coefficients tell us how much each stat pushes the prediction toward a Win or Loss
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
})
print("--- Feature Weights (Coefficients) ---")
print(coefficients.to_string(index=False))