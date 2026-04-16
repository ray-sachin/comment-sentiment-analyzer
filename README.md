# 🧠 Comment Sentiment Analyzer

A real-time comment classification dashboard that uses a **LightGBM ensemble** with **TF-IDF vectorization** to categorize user-generated comments into sentiment classes. Built with Flask and deployed on Hugging Face Spaces.

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-3.x-black?style=flat-square&logo=flask)
![LightGBM](https://img.shields.io/badge/LightGBM-Ensemble-green?style=flat-square)
![Hugging Face](https://img.shields.io/badge/🤗_HuggingFace-Deployed-yellow?style=flat-square)

## ✨ Live Demo

**[Try it on Hugging Face Spaces →](https://huggingface.co/spaces/sachin-ray/sentimentai-dashboard)**

## 🔍 Overview

This project tackles the challenge of automatically classifying online comments into categories based on their content, tone, and metadata. The system processes text through a multi-stage pipeline:

1. **Feature Engineering** — Extracts 30+ hand-crafted features (lexical, structural, stylistic, and interaction-based)
2. **TF-IDF Vectorization** — Generates word-level (1-2 grams) and character-level (3-5 grams) representations
3. **Ensemble Classification** — A 3-fold LightGBM classifier with class-balanced weights
4. **Threshold Tuning** — Post-hoc probability calibration using Nelder-Mead optimization on F1-macro

### Model Performance

| Metric | Score |
|---|---|
| OOF Accuracy | **91.5%** |
| OOF F1-Macro | **0.8230** |
| Feature Dimensions | 30,254 |
| Training Folds | 3 (Stratified K-Fold) |

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────┐
│                   Frontend (HTML/CSS/JS)          │
│              Glassmorphism Dashboard UI           │
└──────────────────┬───────────────────────────────┘
                   │ POST /predict
┌──────────────────▼───────────────────────────────┐
│                Flask Backend (app.py)             │
│  ┌─────────────────────────────────────────────┐ │
│  │  Feature Engineering → TF-IDF → LightGBM    │ │
│  │  (3-fold ensemble + threshold tuning)       │ │
│  └─────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────┘
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Training

Place your `train.csv` in the project root and run:

```bash
python train_model.py
```

This generates serialized model files in the `models/` directory:
- `word_vec.joblib` — Word-level TF-IDF vectorizer
- `char_vec.joblib` — Character-level TF-IDF vectorizer
- `ohe.joblib` — One-Hot Encoder for categorical features
- `clfs.joblib` — 3-fold LightGBM classifier ensemble
- `opt_weights.joblib` — Optimized threshold weights

### Running Locally

```bash
python app.py
```

Navigate to `http://localhost:7860` in your browser.

### Docker

```bash
docker build -t sentiment-analyzer .
docker run -p 7860:7860 sentiment-analyzer
```

## 📂 Project Structure

```
├── app.py                 # Flask API server
├── train_model.py         # Training & serialization pipeline
├── Dockerfile             # Container configuration
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html         # Dashboard UI
├── static/
│   ├── style.css          # Glassmorphism styling
│   └── js/
│       └── main.js        # Frontend interaction logic
└── models/                # Serialized model artifacts (gitignored)
```

## 🔧 Feature Engineering

The pipeline extracts **42 features** across multiple categories:

| Category | Features | Examples |
|---|---|---|
| **Text Length** | 3 | `char_len`, `word_count`, `avg_word_len` |
| **Lexical** | 11 | `caps_ratio`, `punct_count`, `unique_word_ratio` |
| **Structural** | 7 | `sentence_count`, `has_url`, `newline_count` |
| **Vote-based** | 6 | `vote_total`, `upvote_ratio`, `log_upvote` |
| **Emoticon** | 2 | `emoticon_total`, `has_emoticon` |
| **Categorical** | 6 | `post_id`, `race`, `religion` (One-Hot) |
| **TF-IDF SVD** | ~30K | Word (20K) + Character (10K) n-grams |

## 🛠️ Tech Stack

- **ML**: LightGBM, Scikit-learn, SciPy
- **Backend**: Flask, Gunicorn
- **Frontend**: Vanilla HTML/CSS/JS
- **Deployment**: Docker, Hugging Face Spaces
- **Data Processing**: Pandas, NumPy

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
