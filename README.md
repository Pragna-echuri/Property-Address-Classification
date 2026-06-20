# Property Address Classification

A text classification pipeline that categorizes Indian property addresses into five categories — built as part of an ML assignment.

## What This Does

Given a raw property address like `"Flat No 301, 3rd Floor, A-Wing, Sunshine CHS, Kothrud, Pune"`, the model predicts which category it belongs to:

- **flat** — apartments, flats in residential buildings/societies
- **houseorplot** — independent houses, plots, villas, bungalows
- **landparcel** — agricultural land, vacant land, survey number entries
- **commercial unit** — shops, offices, showrooms, warehouses
- **others** — ambiguous, incomplete, or broken entries

## How I Approached It

I tried three different approaches and compared them:

1. **Traditional ML** — TF-IDF features fed into 6 classifiers (Logistic Regression, SVM, Naive Bayes, Random Forest, Gradient Boosting, XGBoost). These work surprisingly well because property addresses have strong keyword signals.

2. **BiLSTM + Attention** — A bidirectional LSTM that reads the address from both directions, with an attention layer that learns to focus on the most important words.

3. **DistilBERT** — Fine-tuned a pre-trained transformer model. Since BERT already understands English, it only needs to learn our specific task.

See `approach.txt` for the detailed methodology.

## Files

```
property_address_classifier.ipynb   <- main notebook (run this on Kaggle)
approach.txt                        <- detailed write-up of the approach
README.md                           <- you're reading it
```

After running the notebook, it generates these in `saved_models/`:

```
label_encoder.joblib         # maps category names to/from numbers
tfidf_vectorizer.joblib      # fitted TF-IDF vectorizer
best_ml_model.joblib          # best traditional ML classifier
bilstm_vocab.joblib           # word-to-index mapping for the LSTM
bilstm_best.pth               # best BiLSTM weights
distilbert_best/              # fine-tuned DistilBERT model + tokenizer
model_comparison.csv          # scores for all 8 models
model_metadata.txt            # info about the winning model
*.png                         # confusion matrices, training curves, comparisons
```

## How to Run

1. Upload `task_dataset - dataset.csv` as a Kaggle dataset
2. Create a new Kaggle notebook and turn on **GPU** (Settings → Accelerator → GPU)
3. Upload `property_address_classifier.ipynb`
4. Run all cells — takes about 15 minutes on a Kaggle GPU
5. Download the `saved_models/` folder from the Output tab

The dataset path in the notebook is set to `/kaggle/input/task-dataset/task_dataset - dataset.csv` — update it if your Kaggle dataset has a different path.

## What's in the Notebook

The notebook walks through the full pipeline step by step:
- Loading and exploring the data (class distribution, sample addresses, data quality checks)
- Text preprocessing (handling JSON errors, newlines, abbreviations, special characters)
- Visualization of cleaning results and token length distributions
- Training 6 ML classifiers on TF-IDF features
- Training a BiLSTM with attention (with training curves and overfitting analysis)
- Fine-tuning DistilBERT (with training curves and overfitting analysis)
- Side-by-side comparison of all 8 models
- Saving all artifacts for reproducibility
- Inference demo on sample addresses
