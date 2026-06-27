"""
Fake News Detection using a simulated RNN approach (without TensorFlow or PyTorch)

Steps:
- Load Fake.csv and True.csv
- Basic EDA
- Sequential-style TF-IDF encoding (n-grams simulate sequence)
- Dimensionality reduction (TruncatedSVD)
- Train/test split
- Feature scaling
- "RNN-style" model training using MLPClassifier (treating n-gram features as time steps)
- Model evaluation
- Simple hyperparameter tuning
- Feature importance (token-level using Logistic Regression proxy)
"""

import os
import random
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

RND = 42
np.random.seed(RND)
random.seed(RND)

# ---------------------------
# Load and prepare data
# ---------------------------
def find_text_column(df):
    candidates = ['text', 'content', 'article', 'title']
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if df[c].dtype == object:
            return c
    raise ValueError("No text column found!")

def load_and_prepare(fake_path, true_path, sample_size=None, balanced=True):
    df_fake = pd.read_csv(fake_path)
    df_true = pd.read_csv(true_path)

    txt_f = find_text_column(df_fake)
    txt_t = find_text_column(df_true)

    df_fake = df_fake[[txt_f]].copy()
    df_true = df_true[[txt_t]].copy()

    df_fake.columns = ['text']
    df_true.columns = ['text']

    df_fake['label'] = 0
    df_true['label'] = 1

    df = pd.concat([df_fake, df_true], ignore_index=True)
    df = df.sample(frac=1, random_state=RND).reset_index(drop=True)

    if sample_size:
        if balanced:
            per_class = sample_size // 2
            df_fake = df[df['label'] == 0].sample(per_class, random_state=RND)
            df_true = df[df['label'] == 1].sample(per_class, random_state=RND)
            df = pd.concat([df_fake, df_true]).sample(frac=1, random_state=RND)
        else:
            df = df.sample(sample_size, random_state=RND)
    return df

# ---------------------------
# EDA
# ---------------------------
def eda(df):
    print("Dataset size:", len(df))
    print("Label counts:\n", df['label'].value_counts())
    df['length'] = df['text'].astype(str).map(len)
    print("Average text length:", df['length'].mean())
    print("\nSample True article:\n", df[df['label']==1]['text'].iloc[0][:200])
    print("\nSample Fake article:\n", df[df['label']==0]['text'].iloc[0][:200])

# ---------------------------
# Build "RNN-like" model using MLP
# ---------------------------
def build_rnn_like_pipeline(df, tfidf_max_features=8000, svd_components=300, test_size=0.2):
    X_text = df['text'].astype(str).values
    y = df['label'].values

    # Use n-gram TF-IDF to simulate sequential patterns
    tfidf = TfidfVectorizer(max_features=tfidf_max_features, stop_words='english', ngram_range=(1,3))
    X_tfidf = tfidf.fit_transform(X_text)
    print("TF-IDF shape:", X_tfidf.shape)

    # Dimensionality reduction (acts like sequence compression)
    svd = TruncatedSVD(n_components=svd_components, random_state=RND)
    X_svd = svd.fit_transform(X_tfidf)

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_svd)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=RND, stratify=y)

    # "RNN-like" model using MLP (with more hidden layers)
    rnn_like = MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation='tanh', solver='adam',
                             batch_size=64, max_iter=80, random_state=RND)
    print("Training simulated RNN model...")
    rnn_like.fit(X_train, y_train)

    # Evaluation
    y_pred = rnn_like.predict(X_test)
    y_proba = rnn_like.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'report': classification_report(y_test, y_pred)
    }
    print("Evaluation Results:")
    for k, v in metrics.items():
        if k not in ['confusion_matrix', 'report']:
            print(f"{k}: {v:.4f}")
    print("Confusion Matrix:\n", metrics['confusion_matrix'])
    return tfidf, svd, scaler, rnn_like, metrics

# ---------------------------
# Simple hyperparameter tuning
# ---------------------------
def hyperparam_search(X_train, y_train, X_val, y_val):
    from itertools import product
    hidden_opts = [(128, 64), (256, 128, 64), (512, 256)]
    act_opts = ['tanh', 'relu']
    best = None
    best_f1 = -1
    for h, act in product(hidden_opts, act_opts):
        model = MLPClassifier(hidden_layer_sizes=h, activation=act, max_iter=80, random_state=RND)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        f1 = f1_score(y_val, y_pred)
        print(f"Config {h} {act} => F1: {f1:.4f}")
        if f1 > best_f1:
            best = model
            best_f1 = f1
    print("Best F1:", best_f1)
    return best

# ---------------------------
# Feature importance
# ---------------------------
def feature_importance(tfidf, X_tfidf, y):
    lr = LogisticRegression(max_iter=200, solver='liblinear', random_state=RND)
    lr.fit(X_tfidf, y)
    coefs = lr.coef_[0]
    feat_names = tfidf.get_feature_names_out()
    top_pos = np.argsort(coefs)[-15:][::-1]
    top_neg = np.argsort(coefs)[:15]
    print("\nTop words for TRUE news:")
    for i in top_pos:
        print(f"{feat_names[i]}: {coefs[i]:.4f}")
    print("\nTop words for FAKE news:")
    for i in top_neg:
        print(f"{feat_names[i]}: {coefs[i]:.4f}")

# ---------------------------
# Main execution
# ---------------------------
if __name__ == "__main__":
    fake_path = "Fake.csv"   # <-- Change to your Fake.csv file path if needed
    true_path = "True.csv"   # <-- Change to your True.csv file path if needed
    df = load_and_prepare(fake_path, true_path, sample_size=10000, balanced=True)
    eda(df)

    tfidf, svd, scaler, rnn_model, metrics = build_rnn_like_pipeline(df)

    # Optional hyperparameter tuning (small)
    X_tfidf = tfidf.transform(df['text'].astype(str))
    X_svd = svd.transform(X_tfidf)
    X_scaled = scaler.transform(X_svd)
    X_train, X_val, y_train, y_val = train_test_split(X_scaled, df['label'], test_size=0.2, random_state=RND)
    print("\nRunning small hyperparameter search...")
    best_model = hyperparam_search(X_train, y_train, X_val, y_val)

    # Feature importance analysis
    print("\n=== Feature Importance Analysis ===")
    feature_importance(tfidf, X_tfidf, df['label'])

    # Save artifacts
    os.makedirs("outputs_rnn", exist_ok=True)
    joblib.dump({'tfidf': tfidf, 'svd': svd, 'scaler': scaler, 'rnn_like_model': rnn_model}, "outputs_rnn/fake_news_rnn_like.joblib")
    print("\nArtifacts saved to outputs_rnn/")
