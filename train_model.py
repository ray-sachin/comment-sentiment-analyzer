"""
Comment Sentiment Analyzer — Model Training & Serialization Pipeline

Trains a 3-fold LightGBM ensemble with TF-IDF vectorization and
hand-crafted features, then serializes all components for production inference.
"""
import os, re, time, joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack as sp_hstack, csr_matrix
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, classification_report
import lightgbm as lgb

# ============================================================
# Configuration
# ============================================================
DATA_DIR = "./"
MODELS_DIR = "./models"
os.makedirs(MODELS_DIR, exist_ok=True)

TEXT_COL = "comment"

ENGINEERED_NUM = [
    "char_len", "word_count", "avg_word_len", "unique_word_ratio",
    "caps_ratio", "digit_ratio", "space_ratio", "punct_count", "exclam_count",
    "question_count", "ellipsis_count", "quote_count", "comma_count",
    "caps_word_count", "has_url", "sentence_count", "has_text", "newline_count",
    "words_per_sentence", "chars_per_word", "punct_per_word",
    "vote_total", "upvote_ratio", "vote_diff", "has_votes",
    "log_upvote", "log_downvote",
    "emoticon_total", "has_emoticon", "has_demo_info", "if_interact",
]

RAW_NUM = [
    "upvote", "downvote", "emoticon_1", "emoticon_2", "emoticon_3",
    "if_1", "if_2", "hour", "dayofweek", "month",
]

CATEGORICAL = ["post_id", "race", "religion", "gender", "if_1_cat", "if_2_cat"]
BINARY = ["disability"]


# ============================================================
# Feature Engineering
# ============================================================
def engineer_features(df):
    """Extract 30+ hand-crafted features from raw comment data."""
    c = df[TEXT_COL].fillna("")

    # Text length
    df["char_len"] = c.str.len()
    df["word_count"] = c.str.split().str.len().fillna(0).astype(int)
    df["avg_word_len"] = df["char_len"] / df["word_count"].clip(lower=1)

    # Lexical / stylistic
    df["unique_word_ratio"] = c.apply(
        lambda x: len(set(x.lower().split())) / max(len(x.lower().split()), 1))
    df["caps_ratio"] = c.apply(lambda x: sum(ch.isupper() for ch in x) / max(len(x), 1))
    df["digit_ratio"] = c.apply(lambda x: sum(ch.isdigit() for ch in x) / max(len(x), 1))
    df["space_ratio"] = c.apply(lambda x: sum(ch.isspace() for ch in x) / max(len(x), 1))
    df["punct_count"] = c.apply(lambda x: sum(ch in '.,;:!?-()[]{}"\'/\\' for ch in x))
    df["exclam_count"] = c.str.count('!')
    df["question_count"] = c.str.count(r'\?')
    df["ellipsis_count"] = c.str.count(r'\.\.\.')
    df["quote_count"] = c.str.count('"') + c.str.count("'")
    df["comma_count"] = c.str.count(',')
    df["caps_word_count"] = c.apply(
        lambda x: sum(1 for w in x.split() if w.isupper() and len(w) > 1))

    # Structural
    df["has_url"] = c.str.contains(r'http[s]?://|www\.', regex=True).astype(int)
    df["sentence_count"] = c.apply(
        lambda x: max(len(re.split(r'[.!?]+', x.strip())) - 1, 1))
    df["has_text"] = (df["char_len"] > 0).astype(int)
    df["newline_count"] = c.str.count('\n')
    df["words_per_sentence"] = df["word_count"] / df["sentence_count"].clip(lower=1)
    df["chars_per_word"] = df["char_len"] / df["word_count"].clip(lower=1)
    df["punct_per_word"] = df["punct_count"] / df["word_count"].clip(lower=1)

    # Vote features
    for col in ["upvote", "downvote"]:
        if col not in df.columns:
            df[col] = 0
    df["vote_total"] = df["upvote"] + df["downvote"]
    df["upvote_ratio"] = df["upvote"] / (df["vote_total"] + 1)
    df["vote_diff"] = df["upvote"] - df["downvote"]
    df["has_votes"] = (df["vote_total"] > 0).astype(int)
    df["log_upvote"] = np.log1p(df["upvote"])
    df["log_downvote"] = np.log1p(df["downvote"])

    # Emoticon features
    for col in ["emoticon_1", "emoticon_2", "emoticon_3"]:
        if col not in df.columns:
            df[col] = 0
    df["emoticon_total"] = df["emoticon_1"] + df["emoticon_2"] + df["emoticon_3"]
    df["has_emoticon"] = (df["emoticon_total"] > 0).astype(int)

    # Categorical codes
    df["if_1_cat"] = df["if_1"].fillna(0).astype(int).astype(str)
    df["if_2_cat"] = df["if_2"].fillna(0).astype(int).astype(str)
    df["has_demo_info"] = (df["if_1"].fillna(0) > 0).astype(int)
    df["if_interact"] = df["if_1"].fillna(0) * df["if_2"].fillna(0)

    # Date extras (if not already present)
    for col in ["hour", "dayofweek", "month"]:
        if col not in df.columns:
            df[col] = 0

    return df


def clean_data(df):
    """Standardize and clean raw input data."""
    df[TEXT_COL] = df[TEXT_COL].fillna("")

    if "created_date" in df.columns:
        df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
        df["hour"] = df["created_date"].dt.hour.fillna(0).astype(int)
        df["dayofweek"] = df["created_date"].dt.dayofweek.fillna(0).astype(int)
        df["month"] = df["created_date"].dt.month.fillna(0).astype(int)
        df.drop(columns=["created_date"], inplace=True)

    for col in ["race", "religion", "gender"]:
        if col in df.columns:
            df[col] = (df[col].fillna("unknown").astype(str)
                       .str.lower().str.strip()
                       .replace({"": "unknown", "nan": "unknown"}))

    if "disability" in df.columns:
        df["disability"] = (df["disability"].fillna("False").astype(str)
                            .str.strip().str.lower())
        df["disability"] = df["disability"].map(
            lambda x: 1 if x in ["true", "1", "1.0"] else 0)

    num_cols = ["upvote", "downvote", "emoticon_1", "emoticon_2",
                "emoticon_3", "if_1", "if_2"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "post_id" in df.columns:
        df["post_id"] = df["post_id"].astype(str)

    return df


# ============================================================
# Training Pipeline
# ============================================================
def train():
    t0 = time.time()
    print("=" * 60)
    print("COMMENT SENTIMENT ANALYZER — TRAINING PIPELINE")
    print("=" * 60)

    # Load data
    print("\n[1/6] Loading data...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    print(f"  Rows: {len(train_df):,}")

    # Clean and engineer features
    print("[2/6] Cleaning & engineering features...")
    train_df = clean_data(train_df)
    train_df = engineer_features(train_df)

    y = train_df["label"].astype(int).values
    num_classes = len(np.unique(y))
    print(f"  Classes: {num_classes}, Distribution: {np.bincount(y)}")

    # Build TF-IDF features
    print("[3/6] Building TF-IDF features...")
    word_vec = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), min_df=2, max_df=0.90,
        sublinear_tf=True, strip_accents='unicode', norm='l2')
    char_vec = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(3, 5), max_features=10000,
        min_df=2, sublinear_tf=True, norm='l2')

    X_w = word_vec.fit_transform(train_df[TEXT_COL])
    X_c = char_vec.fit_transform(train_df[TEXT_COL])

    struct_cols = ENGINEERED_NUM + RAW_NUM + BINARY
    X_s = csr_matrix(train_df[struct_cols].values.astype(np.float32))

    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
    X_ohe = ohe.fit_transform(train_df[CATEGORICAL])

    X_full = sp_hstack([X_w, X_c, X_s, X_ohe]).tocsr()
    print(f"  Feature matrix: {X_full.shape}")

    # Save preprocessors
    joblib.dump(word_vec, os.path.join(MODELS_DIR, "word_vec.joblib"))
    joblib.dump(char_vec, os.path.join(MODELS_DIR, "char_vec.joblib"))
    joblib.dump(ohe, os.path.join(MODELS_DIR, "ohe.joblib"))
    print("  Preprocessors saved.")

    # Train LightGBM ensemble
    print("[4/6] Training 3-fold LightGBM ensemble...")
    lgb_params = {
        'n_estimators': 800,
        'learning_rate': 0.10,
        'num_leaves': 31,
        'max_depth': 8,
        'min_child_samples': 50,
        'subsample': 0.8,
        'colsample_bytree': 0.3,
        'reg_alpha': 0.1,
        'reg_lambda': 0.5,
        'class_weight': "balanced",
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1,
    }

    n_splits = 3
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_proba = np.zeros((len(y), num_classes))
    clfs = []

    for i, (tr_idx, val_idx) in enumerate(skf.split(X_full, y)):
        ft = time.time()
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(
            X_full[tr_idx], y[tr_idx],
            eval_set=[(X_full[val_idx], y[val_idx])],
            callbacks=[lgb.early_stopping(40, verbose=False)]
        )
        clfs.append(clf)
        oof_proba[val_idx] = clf.predict_proba(X_full[val_idx])
        fold_f1 = f1_score(y[val_idx], np.argmax(oof_proba[val_idx], axis=1),
                           average='macro')
        print(f"  Fold {i+1}/{n_splits}: F1={fold_f1:.4f}, "
              f"best_iter={clf.best_iteration_}, time={time.time()-ft:.0f}s")

    joblib.dump(clfs, os.path.join(MODELS_DIR, "clfs.joblib"))

    oof_preds = np.argmax(oof_proba, axis=1)
    print(f"\n  OOF Accuracy: {accuracy_score(y, oof_preds):.4f}")
    print(f"  OOF F1-Macro: {f1_score(y, oof_preds, average='macro'):.4f}")
    print(classification_report(y, oof_preds, digits=4))

    # Threshold tuning
    print("[5/6] Optimizing classification thresholds...")

    def neg_f1(lw, proba, yt):
        w = np.exp(lw)
        return -f1_score(yt, np.argmax(proba * w[np.newaxis, :], axis=1),
                         average='macro')

    freq = np.bincount(y).astype(float) / len(y)
    x0_inv = np.log(1.0 / freq)
    x0_inv -= x0_inv.mean()

    best_f1, best_logw = -1.0, np.zeros(num_classes)
    starts = [np.zeros(num_classes), x0_inv, x0_inv * 0.5, x0_inv * 1.5]
    np.random.seed(42)
    for _ in range(3):
        starts.append(np.random.randn(num_classes) * 0.3 + x0_inv)

    for x0 in starts:
        res = minimize(neg_f1, x0, args=(oof_proba, y), method='Nelder-Mead',
                       options={'maxiter': 800, 'xatol': 0.02, 'fatol': 1e-5})
        if -res.fun > best_f1:
            best_f1 = -res.fun
            best_logw = res.x.copy()

    opt_weights = np.exp(best_logw)
    opt_weights /= opt_weights[0]
    joblib.dump(opt_weights, os.path.join(MODELS_DIR, "opt_weights.joblib"))

    tuned_preds = np.argmax(oof_proba * opt_weights[np.newaxis, :], axis=1)
    print(f"  Tuned F1-Macro: {f1_score(y, tuned_preds, average='macro'):.4f}")
    print(f"  Optimized weights: {opt_weights}")

    # Summary
    total_min = (time.time() - t0) / 60
    print(f"\n[6/6] Training complete in {total_min:.1f} minutes")
    print(f"  Models saved to: {MODELS_DIR}/")
    for f in os.listdir(MODELS_DIR):
        sz = os.path.getsize(os.path.join(MODELS_DIR, f)) / 1024 / 1024
        print(f"    {f}: {sz:.1f} MB")


if __name__ == "__main__":
    train()
