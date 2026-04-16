import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from scipy.sparse import hstack as sp_hstack, csr_matrix
from train_model import clean_data, engineer_features, ENGINEERED_NUM, RAW_NUM, BINARY, CATEGORICAL, TEXT_COL

app = Flask(__name__)

# ============================================================
# LOAD MODELS
# ============================================================
MODELS_DIR = "./models"

try:
    word_vec = joblib.load(os.path.join(MODELS_DIR, "word_vec.joblib"))
    char_vec = joblib.load(os.path.join(MODELS_DIR, "char_vec.joblib"))
    ohe = joblib.load(os.path.join(MODELS_DIR, "ohe.joblib"))
    clfs = joblib.load(os.path.join(MODELS_DIR, "clfs.joblib"))
    opt_weights = joblib.load(os.path.join(MODELS_DIR, "opt_weights.joblib"))
    print("All models loaded successfully.")
except Exception as e:
    print(f"Warning: Models not found or failed to load. Please run train_model.py first. Error: {e}")
    word_vec = char_vec = ohe = clfs = opt_weights = None

# ============================================================
# ROUTES
# ============================================================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not clfs:
        return jsonify({"error": "Model not trained yet."}), 500

    data = request.get_json()
    comment = data.get("comment", "")
    
    # Optional features (defaults to 0 or 'unknown')
    user_features = {
        "upvote": data.get("upvote", 0),
        "downvote": data.get("downvote", 0),
        "emoticon_1": data.get("emoticon_1", 0),
        "emoticon_2": data.get("emoticon_2", 0),
        "emoticon_3": data.get("emoticon_3", 0),
        "if_1": data.get("if_1", 0),
        "if_2": data.get("if_2", 0),
        "race": data.get("race", "unknown"),
        "religion": data.get("religion", "unknown"),
        "gender": data.get("gender", "unknown"),
        "post_id": data.get("post_id", "72"), # default most common
        "disability": data.get("disability", False),
        "comment": comment
    }

    # Create DataFrame for single sample
    df = pd.DataFrame([user_features])
    
    # Process
    df = clean_data(df)
    df = engineer_features(df)
    
    # Transform
    X_w = word_vec.transform(df[TEXT_COL])
    X_c = char_vec.transform(df[TEXT_COL])
    
    struct_cols = ENGINEERED_NUM + RAW_NUM + BINARY
    X_s = csr_matrix(df[struct_cols].values.astype(np.float32))
    X_ohe = ohe.transform(df[CATEGORICAL])
    
    X_sample = sp_hstack([X_w, X_c, X_s, X_ohe]).tocsr()
    
    # Ensemble Prediction
    proba_sum = np.zeros((1, 4))
    for clf in clfs:
        proba_sum += clf.predict_proba(X_sample)
    
    avg_proba = proba_sum / len(clfs)
    
    # Apply optimized weights
    adjusted_proba = avg_proba * opt_weights[np.newaxis, :]
    pred_label = int(np.argmax(adjusted_proba, axis=1)[0])
    
    # Label mapping (assuming 0-3 matches dataset)
    labels = {
        0: {"label": "Neutral/Positive", "color": "#10b981", "icon": "😊"},
        1: {"label": "Toxic/Offensive", "color": "#ef4444", "icon": "😠"},
        2: {"label": "Constructive/Informative", "color": "#3b82f6", "icon": "💡"},
        3: {"label": "Spam/Link", "color": "#f59e0b", "icon": "🚫"}
    }
    
    result = labels.get(pred_label, {"label": "Unknown", "color": "#6b7280", "icon": "❓"})
    
    return jsonify({
        "label": result["label"],
        "label_id": pred_label,
        "color": result["color"],
        "icon": result["icon"],
        "probabilities": avg_proba.tolist()[0]
    })

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=7860)
