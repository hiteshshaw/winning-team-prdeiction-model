# ============================================================
# IPL Team Win Prediction - Web Application (Flask Backend)
# ============================================================

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ── Global model variables ──
rf_model = None
dt_model = None
le_team = None
le_opponent = None
feature_columns = []
model_stats = {}

def train_models():
    """Train both models on startup and store them globally."""
    global rf_model, dt_model, le_team, le_opponent, feature_columns, model_stats

    # Load data
    csv_path = os.path.join(os.path.dirname(__file__), "ipl_match_analytics.csv")
    match_df = pd.read_csv(csv_path)
    match_df = match_df.dropna()

    # Create target
    match_df['Win'] = (match_df['Win Probability'] > 50).astype(int)

    # Encode teams
    le_team = LabelEncoder()
    le_opponent = LabelEncoder()
    match_df['Team_Encoded'] = le_team.fit_transform(match_df['Team'])
    match_df['Opponent_Encoded'] = le_opponent.fit_transform(match_df['Opponent'])

    # Features
    feature_columns = [
        'Team_Encoded', 'Opponent_Encoded', 'Runs Scored', 'Wickets Lost',
        'Overs Played', 'Strike Rate', 'Economy Rate', 'Player Performance Index'
    ]

    X = match_df[feature_columns]
    y = match_df['Win']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Decision Tree
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    dt_acc = accuracy_score(y_test, dt_model.predict(X_test))

    # Train Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test))

    # Feature importance
    importances = rf_model.feature_importances_
    feat_imp = sorted(zip(feature_columns, importances), key=lambda x: x[1], reverse=True)

    model_stats = {
        'dt_accuracy': round(dt_acc * 100, 2),
        'rf_accuracy': round(rf_acc * 100, 2),
        'train_size': X_train.shape[0],
        'test_size': X_test.shape[0],
        'total_matches': match_df.shape[0],
        'teams': list(le_team.classes_),
        'feature_importance': [{'name': f, 'value': round(v, 4)} for f, v in feat_imp],
        'win_count': int(match_df['Win'].sum()),
        'loss_count': int((match_df['Win'] == 0).sum()),
    }

    print(f"[OK] Models trained. DT: {dt_acc*100:.1f}% | RF: {rf_acc*100:.1f}%")


# ── Routes ──

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/teams', methods=['GET'])
def get_teams():
    return jsonify({'teams': model_stats['teams']})

@app.route('/api/stats', methods=['GET'])
def get_stats():
    return jsonify(model_stats)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()

    team = data.get('team')
    opponent = data.get('opponent')
    runs = float(data.get('runs', 170))
    wickets = int(data.get('wickets', 5))
    overs = float(data.get('overs', 20.0))
    strike_rate = float(data.get('strike_rate', 140.0))
    economy = float(data.get('economy', 8.0))
    ppi = float(data.get('ppi', 60.0))

    if team == opponent:
        return jsonify({'error': 'Team and Opponent must be different'}), 400

    try:
        team_enc = le_team.transform([team])[0]
        opp_enc = le_opponent.transform([opponent])[0]
    except ValueError:
        return jsonify({'error': 'Invalid team name'}), 400

    sample = pd.DataFrame({
        'Team_Encoded': [team_enc],
        'Opponent_Encoded': [opp_enc],
        'Runs Scored': [runs],
        'Wickets Lost': [wickets],
        'Overs Played': [overs],
        'Strike Rate': [strike_rate],
        'Economy Rate': [economy],
        'Player Performance Index': [ppi],
    })

    dt_pred = int(dt_model.predict(sample)[0])
    rf_pred = int(rf_model.predict(sample)[0])
    rf_proba = rf_model.predict_proba(sample)[0]

    return jsonify({
        'team': team,
        'opponent': opponent,
        'dt_prediction': 'WIN' if dt_pred == 1 else 'LOSS',
        'rf_prediction': 'WIN' if rf_pred == 1 else 'LOSS',
        'win_confidence': round(float(max(rf_proba)) * 100, 1),
        'win_probability': round(float(rf_proba[1]) * 100, 1),
        'loss_probability': round(float(rf_proba[0]) * 100, 1),
    })


if __name__ == '__main__':
    train_models()
    app.run(debug=True, port=5000)
