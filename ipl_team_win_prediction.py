# ============================================================
# IPL Team Win Prediction Model
# ============================================================
# This script builds a Machine Learning model to predict
# which team will win an IPL match based on match statistics.
#
# Steps:
#   1. Import Dataset
#   2. Preprocess Data
#   3. Train/Test Split (80/20)
#   4. Choose Model (Decision Tree & Random Forest)
#   5. Train the Model
#   6. Test the Model
#   7. Make Predictions
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ────────────────────────────────────────────────────────────
# STEP 1: Import Dataset
# ────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Import Dataset")
print("=" * 60)

# Load the match analytics dataset (CSV is lighter and faster than xlsx)
match_df = pd.read_csv("ipl_match_analytics.csv")

# Load the players dataset for reference
players_df = pd.read_csv("Players.xlsx - Sheet1.csv")

print("\n[INFO] Match Analytics Dataset:")
print(f"   Shape: {match_df.shape[0]} rows x {match_df.shape[1]} columns")
print(f"   Columns: {list(match_df.columns)}")
print("\n[INFO] Players Dataset:")
print(f"   Shape: {players_df.shape[0]} rows x {players_df.shape[1]} columns")

print("\n--- First 5 rows of Match Data ---")
print(match_df.head().to_string(index=False))

# ────────────────────────────────────────────────────────────
# STEP 2: Preprocess Data
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Preprocess Data")
print("=" * 60)

# 2a. Check for missing values
print("\n[CHECK] Missing values in Match Data:")
print(match_df.isnull().sum())

# 2b. Handle missing values - drop rows with any NaN
match_df = match_df.dropna()
print(f"\n[OK] After dropping missing values: {match_df.shape[0]} rows remain")

# 2c. Create the target variable (Win = 1 if Win Probability > 50, else 0)
#     This converts the continuous Win Probability into a binary classification target.
match_df['Win'] = (match_df['Win Probability'] > 50).astype(int)

print(f"\n[TARGET] Variable 'Win' created from Win Probability:")
print(f"   Win (1): {match_df['Win'].sum()} matches")
print(f"   Loss (0): {(match_df['Win'] == 0).sum()} matches")

# 2d. Encode categorical columns (Team names -> Numbers)
le_team = LabelEncoder()
le_opponent = LabelEncoder()

match_df['Team_Encoded'] = le_team.fit_transform(match_df['Team'])
match_df['Opponent_Encoded'] = le_opponent.fit_transform(match_df['Opponent'])

print("\n[ENCODING] Team Name -> Number:")
for team, code in zip(le_team.classes_, range(len(le_team.classes_))):
    print(f"   {team:5s} -> {code}")

print("\n[ENCODING] Opponent Name -> Number:")
for team, code in zip(le_opponent.classes_, range(len(le_opponent.classes_))):
    print(f"   {team:5s} -> {code}")

# 2e. Select features for the model
feature_columns = [
    'Team_Encoded',
    'Opponent_Encoded',
    'Runs Scored',
    'Wickets Lost',
    'Overs Played',
    'Strike Rate',
    'Economy Rate',
    'Player Performance Index'
]

X = match_df[feature_columns]
y = match_df['Win']

print(f"\n[FEATURES] Used for training: {feature_columns}")
print(f"   Feature matrix shape: {X.shape}")

# ────────────────────────────────────────────────────────────
# STEP 3: Train/Test Split (80% train, 20% test)
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Train/Test Split")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n[SPLIT] Ratio: 80% train / 20% test")
print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Testing set:  {X_test.shape[0]} samples")

# ────────────────────────────────────────────────────────────
# STEP 4: Choose Model
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Choose Model")
print("=" * 60)

print("\n[MODEL 1] Decision Tree Classifier")
print("   -> Works well for categorical data like team names")
print("   -> Easy to interpret and visualize")

print("\n[MODEL 2] Random Forest Classifier")
print("   -> Ensemble of multiple decision trees")
print("   -> More robust and less prone to overfitting")

dt_model = DecisionTreeClassifier(random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

# ────────────────────────────────────────────────────────────
# STEP 5: Train the Model
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Train the Model")
print("=" * 60)

# Train Decision Tree
dt_model.fit(X_train, y_train)
print("\n[OK] Decision Tree trained successfully on training data")

# Train Random Forest
rf_model.fit(X_train, y_train)
print("[OK] Random Forest trained successfully on training data")

# ────────────────────────────────────────────────────────────
# STEP 6: Test the Model
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Test the Model")
print("=" * 60)

# Decision Tree predictions & accuracy
dt_predictions = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_predictions)

print(f"\n--- Decision Tree Results ---")
print(f"   Accuracy: {dt_accuracy * 100:.2f}%")
print(f"\n   Classification Report:")
print(classification_report(y_test, dt_predictions, target_names=['Loss', 'Win']))
print(f"   Confusion Matrix:")
print(confusion_matrix(y_test, dt_predictions))

# Random Forest predictions & accuracy
rf_predictions = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_predictions)

print(f"\n--- Random Forest Results ---")
print(f"   Accuracy: {rf_accuracy * 100:.2f}%")
print(f"\n   Classification Report:")
print(classification_report(y_test, rf_predictions, target_names=['Loss', 'Win']))
print(f"   Confusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))

# Compare both models
print("\n" + "-" * 40)
print("[COMPARISON] Model Accuracy:")
print(f"   Decision Tree Accuracy:  {dt_accuracy * 100:.2f}%")
print(f"   Random Forest Accuracy:  {rf_accuracy * 100:.2f}%")

if rf_accuracy >= dt_accuracy:
    best_model = rf_model
    best_name = "Random Forest"
    best_accuracy = rf_accuracy
else:
    best_model = dt_model
    best_name = "Decision Tree"
    best_accuracy = dt_accuracy

print(f"\n[BEST] {best_name} ({best_accuracy * 100:.2f}%)")

# ────────────────────────────────────────────────────────────
# STEP 7: Make Predictions
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: Make Predictions")
print("=" * 60)

# Show available teams
print("\n[TEAMS] Available Teams:")
for team in le_team.classes_:
    print(f"   * {team}")

# Example prediction: CSK vs MI
print("\n" + "-" * 40)
print("PREDICTION 1: CSK vs MI")
print("-" * 40)

# Encode the teams
team_encoded = le_team.transform(['CSK'])[0]
opponent_encoded = le_opponent.transform(['MI'])[0]

# Create a sample match scenario with realistic stats
sample_match = pd.DataFrame({
    'Team_Encoded': [team_encoded],
    'Opponent_Encoded': [opponent_encoded],
    'Runs Scored': [175],          # Typical T20 score
    'Wickets Lost': [6],           # Average wickets lost
    'Overs Played': [20.0],       # Full innings
    'Strike Rate': [140.0],        # Good strike rate
    'Economy Rate': [8.5],         # Decent economy
    'Player Performance Index': [65.0]  # Above average performance
})

# Predict using the best model
prediction = best_model.predict(sample_match)[0]
result = "WIN" if prediction == 1 else "LOSS"

print(f"\n   Match Details:")
print(f"   Team:     CSK")
print(f"   Opponent: MI")
print(f"   Runs:     175 | Wickets: 6 | Overs: 20.0")
print(f"   SR: 140.0 | Economy: 8.5 | PPI: 65.0")
print(f"\n   >>> Prediction: CSK -> {result}")

# Second example: RCB vs SRH
print("\n" + "-" * 40)
print("PREDICTION 2: RCB vs SRH")
print("-" * 40)

team_encoded2 = le_team.transform(['RCB'])[0]
opponent_encoded2 = le_opponent.transform(['SRH'])[0]

sample_match2 = pd.DataFrame({
    'Team_Encoded': [team_encoded2],
    'Opponent_Encoded': [opponent_encoded2],
    'Runs Scored': [200],
    'Wickets Lost': [4],
    'Overs Played': [18.2],
    'Strike Rate': [155.0],
    'Economy Rate': [7.0],
    'Player Performance Index': [80.0]
})

prediction2 = best_model.predict(sample_match2)[0]
result2 = "WIN" if prediction2 == 1 else "LOSS"

print(f"\n   Match Details:")
print(f"   Team:     RCB")
print(f"   Opponent: SRH")
print(f"   Runs:     200 | Wickets: 4 | Overs: 18.2")
print(f"   SR: 155.0 | Economy: 7.0 | PPI: 80.0")
print(f"\n   >>> Prediction: RCB -> {result2}")

# Feature importance from the best model
print("\n" + "=" * 60)
print("Feature Importance (from Best Model)")
print("=" * 60)

importances = best_model.feature_importances_
for feat, imp in sorted(zip(feature_columns, importances), key=lambda x: x[1], reverse=True):
    bar = "#" * int(imp * 40)
    print(f"   {feat:30s} {imp:.4f} {bar}")

print("\n" + "=" * 60)
print("[DONE] IPL Team Win Prediction Model -- Complete!")
print("=" * 60)
