"""
reproduce_results.py
====================
Test predictions and reproduce evaluation metrics using saved model artifacts.
No retraining needed — just load the saved models and go.

Usage:
    python reproduce_results.py                          # predict on sample addresses using best ML model
    python reproduce_results.py --model ml               # predict using best ML model
    python reproduce_results.py --model bilstm           # predict using BiLSTM
    python reproduce_results.py --model distilbert       # predict using DistilBERT
    python reproduce_results.py --evaluate               # evaluate on the full test set
    python reproduce_results.py --address "Flat 301, A-Wing, Sunshine CHS, Pune"   # predict a single address

Requirements:
    pip install numpy pandas scikit-learn joblib torch transformers xgboost
"""

import os
import re
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score

# ─── paths ────────────────────────────────────────────────────
MODELS_DIR = "saved_models"
DATASET_PATH = "task_dataset - dataset.csv"


# ─── preprocessing (same as training) ────────────────────────
def clean_address(text):
    """Clean a raw property address string — identical to training pipeline."""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = text.strip()
    if text.startswith('{') and 'status' in text.lower():
        return ""
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    text = text.lower()
    abbrevs = {
        r'\bsy\.?\s*no\.?': 'survey number',
        r'\bs\.?\s*no\.?': 'survey number',
        r'\bkh\.?\s*no\.?': 'khasra number',
        r'\bsr\.?\s*no\.?': 'survey number',
        r'\bopp\.?\b': 'opposite',
        r'\bnr\.?\b': 'near',
        r'\bvill\.?\b': 'village',
        r'\bdist\.?\b': 'district',
        r'\bteh\.?\b': 'tehsil',
        r'\bsq\.?\s*ft\.?': 'sqft',
        r'\bsq\.?\s*mt\.?': 'sqmt',
        r'\bsq\.?\s*yd\.?': 'sqyd',
    }
    for pattern, replacement in abbrevs.items():
        text = re.sub(pattern, replacement, text)
    text = re.sub(r'[^a-z0-9/\-\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text if len(text) >= 3 else ""


# ─── sample addresses for demo ───────────────────────────────
SAMPLE_ADDRESSES = [
    "Flat No 301, 3rd Floor, A-Wing, Sunshine CHS, Kothrud, Pune",
    "Plot No 88, Survey No 123/A, Green Layouts, Bangalore",
    "Sy. No. 99/2, Agricultural Land, Village Chakan, Taluka Khed, Dist Pune",
    "Shop No 7, Ground Floor, Phoenix Mall, MG Road, Mumbai",
    "Independent House, Plot 45, Sector 12, Dwarka, New Delhi",
    "Kh. No. 234, Village Karjat, Tehsil Karjat, Raigad",
    "Office No 501, 5th Floor, Trade Center, Baner Road, Pune",
    "Municipal Primary Health Center, Ward 3, Village Karjat",
]


# ─── model loaders ───────────────────────────────────────────
def load_ml_model():
    """Load the best traditional ML model (TF-IDF based)."""
    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
    model = joblib.load(os.path.join(MODELS_DIR, "best_ml_model.joblib"))
    return le, tfidf, model


def predict_ml(addresses, le, tfidf, model):
    """Predict categories for a list of addresses using the ML model."""
    cleaned = [clean_address(a) for a in addresses]
    preds = model.predict(tfidf.transform(cleaned))
    return le.inverse_transform(preds)


def load_bilstm_model():
    """Load the BiLSTM + Attention model."""
    import torch
    import torch.nn as nn

    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    vocab = joblib.load(os.path.join(MODELS_DIR, "bilstm_vocab.joblib"))

    class Attention(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.w = nn.Linear(dim, 1)
        def forward(self, x):
            weights = torch.softmax(self.w(x).squeeze(-1), dim=1)
            return torch.bmm(weights.unsqueeze(1), x).squeeze(1)

    class BiLSTMClassifier(nn.Module):
        def __init__(self, vocab_size, embed_dim, hidden_dim, n_classes):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True,
                                bidirectional=True, num_layers=2, dropout=0.3)
            self.attn = Attention(hidden_dim * 2)
            self.drop = nn.Dropout(0.4)
            self.fc = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
                nn.Dropout(0.3), nn.Linear(hidden_dim, n_classes))

        def forward(self, x):
            x = self.drop(self.emb(x))
            out, _ = self.lstm(x)
            out = self.attn(out)
            return self.fc(self.drop(out))

    model = BiLSTMClassifier(len(vocab), 128, 128, len(le.classes_))
    model.load_state_dict(torch.load(
        os.path.join(MODELS_DIR, "bilstm_best.pth"),
        map_location="cpu", weights_only=True
    ))
    model.eval()
    return le, vocab, model


def predict_bilstm(addresses, le, vocab, model, max_len=50):
    """Predict categories for a list of addresses using the BiLSTM model."""
    import torch

    results = []
    for addr in addresses:
        tokens = re.findall(r'\b\w+\b', clean_address(addr))
        ids = [vocab.get(w, 1) for w in tokens]
        ids = (ids + [0] * max_len)[:max_len]
        x = torch.tensor([ids])
        with torch.no_grad():
            pred = model(x).argmax(1).item()
        results.append(le.inverse_transform([pred])[0])
    return results


def load_distilbert_model():
    """Load the fine-tuned DistilBERT model."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    model_path = os.path.join(MODELS_DIR, "distilbert_best")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return le, tokenizer, model


def predict_distilbert(addresses, le, tokenizer, model):
    """Predict categories for a list of addresses using DistilBERT."""
    import torch

    results = []
    for addr in addresses:
        text = clean_address(addr)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            pred = model(**inputs).logits.argmax(1).item()
        results.append(le.inverse_transform([pred])[0])
    return results


# ─── evaluation ───────────────────────────────────────────────
def evaluate_on_test_set(model_type="ml"):
    """Reproduce exact evaluation metrics on the test set (same split as training)."""
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset not found at '{DATASET_PATH}'")
        print("Place 'task_dataset - dataset.csv' in the same directory as this script.")
        return

    # load and preprocess data
    df = pd.read_csv(DATASET_PATH)
    df['cleaned'] = df['property_address'].apply(clean_address)
    df = df[df['cleaned'].str.len() > 0].reset_index(drop=True)

    le = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    df['label'] = le.transform(df['categories'])

    # recreate the exact same train/test split (same seed = same split)
    _, X_test, _, y_test = train_test_split(
        df['cleaned'], df['label'],
        test_size=0.2, stratify=df['label'], random_state=42
    )
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    print(f"Test set size: {len(X_test)} samples\n")

    if model_type == "ml":
        _, tfidf, model = load_ml_model()
        preds = model.predict(tfidf.transform(X_test))
        print("=== Best ML Model — Test Set Evaluation ===\n")

    elif model_type == "bilstm":
        _, vocab, model = load_bilstm_model()
        preds = predict_bilstm(list(X_test), le, vocab, model)
        preds = le.transform(preds)
        print("=== BiLSTM + Attention — Test Set Evaluation ===\n")

    elif model_type == "distilbert":
        _, tokenizer, model = load_distilbert_model()
        preds = predict_distilbert(list(X_test), le, tokenizer, model)
        preds = le.transform(preds)
        print("=== DistilBERT — Test Set Evaluation ===\n")

    else:
        print(f"Unknown model type: {model_type}")
        return

    print(classification_report(y_test, preds, target_names=le.classes_))
    print(f"Macro F1:  {f1_score(y_test, preds, average='macro'):.4f}")
    print(f"Accuracy:  {accuracy_score(y_test, preds):.4f}")


# ─── main ─────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Test predictions and reproduce results using saved models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python reproduce_results.py                                    # demo with sample addresses
  python reproduce_results.py --model bilstm                     # use BiLSTM model
  python reproduce_results.py --model distilbert                 # use DistilBERT model
  python reproduce_results.py --address "Shop 5, MG Road, Mumbai"  # predict one address
  python reproduce_results.py --evaluate                         # full test set evaluation
  python reproduce_results.py --evaluate --model bilstm          # evaluate BiLSTM on test set
        """
    )
    parser.add_argument("--model", choices=["ml", "bilstm", "distilbert"], default="ml",
                        help="Which model to use (default: ml)")
    parser.add_argument("--address", type=str, default=None,
                        help="A single address to classify")
    parser.add_argument("--evaluate", action="store_true",
                        help="Evaluate on the full test set instead of sample predictions")

    args = parser.parse_args()

    # check that saved_models/ exists
    if not os.path.isdir(MODELS_DIR):
        print(f"ERROR: '{MODELS_DIR}/' folder not found.")
        print("Run the training notebook first, then download saved_models/ from Kaggle.")
        return

    # ── evaluate mode ──
    if args.evaluate:
        evaluate_on_test_set(args.model)
        return

    # ── prediction mode ──
    addresses = [args.address] if args.address else SAMPLE_ADDRESSES

    print(f"Using model: {args.model}\n")

    if args.model == "ml":
        le, tfidf, model = load_ml_model()
        predictions = predict_ml(addresses, le, tfidf, model)

    elif args.model == "bilstm":
        le, vocab, model = load_bilstm_model()
        predictions = predict_bilstm(addresses, le, vocab, model)

    elif args.model == "distilbert":
        le, tokenizer, model = load_distilbert_model()
        predictions = predict_distilbert(addresses, le, tokenizer, model)

    # print results
    print(f"{'Predicted Category':>20s}  |  Address")
    print("-" * 70)
    for addr, pred in zip(addresses, predictions):
        print(f"{pred:>20s}  |  {addr}")


if __name__ == "__main__":
    main()
