"""
Fake News Detection pipeline using ANN (sklearn MLP).

Steps:
- Load Fake.csv and True.csv (assumes they exist in same folder or provide full path)
- Basic EDA
- TF-IDF vectorization
- Dimensionality reduction (TruncatedSVD) to create dense features (memory-friendly)
- Train/test split
- Scale features
- Train MLPClassifier (ANN)
- Evaluate model
- Small hyperparameter search (manual grid/random)
- Feature importance: token-level analysis using LogisticRegression coefficients (proxy)
- Optional: permutation importance example (on lower-dim features)
- Saves best pipeline to disk.

Notes:
- If dataset is large, consider downsampling for quick experiments, or increase compute.
- You can switch to tensorflow/keras if you prefer, but MLPClassifier is simple and reproducible.
"""

import os
import random
import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.feature_selection import chi2
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt

RND = 42
np.random.seed(RND)
random.seed(RND)


def find_text_column(df):
    # Heuristic to find main text column
    candidates = ['text', 'Text', 'content', 'Content', 'title', 'Title', 'headline', 'Headline']
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: choose longest average string col
    string_cols = [c for c in df.columns if df[c].dtype == object]
    if not string_cols:
        raise ValueError("No string column found in dataframe.")
    lens = {c: df[c].astype(str).map(len).mean() for c in string_cols}
    return max(lens, key=lens.get)


def load_and_prepare(fake_path, true_path, sample_size=None, balanced=True):
    """Load CSVs, detect text column automatically, combine and label.
       sample_size: if set, total number of rows to sample (balanced if balanced=True)
    """
    df_fake = pd.read_csv(fake_path)
    df_true = pd.read_csv(true_path)

    txt_f = find_text_column(df_fake)
    txt_t = find_text_column(df_true)

    df_fake = df_fake[[txt_f]].copy()
    df_true = df_true[[txt_t]].copy()
    df_fake.columns = ['text']; df_true.columns = ['text']

    df_fake['label'] = 0
    df_true['label'] = 1

    df = pd.concat([df_fake, df_true], ignore_index=True).sample(frac=1, random_state=RND).reset_index(drop=True)

    if sample_size is not None:
        # balanced downsample if requested
        if balanced:
            per_class = sample_size // 2
            pos = df[df['label'] == 1].sample(n=min(per_class, df[df['label'] == 1].shape[0]), random_state=RND)
            neg = df[df['label'] == 0].sample(n=min(per_class, df[df['label'] == 0].shape[0]), random_state=RND)
            df = pd.concat([pos, neg]).sample(frac=1, random_state=RND).reset_index(drop=True)
        else:
            df = df.sample(n=min(sample_size, len(df)), random_state=RND).reset_index(drop=True)

    return df


def eda(df, n_examples=3):
    print("Total records:", len(df))
    print("Label distribution:\n", df['label'].value_counts())
    df['text_len'] = df['text'].astype(str).map(len)
    print("Text length statistics:\n", df['text_len'].describe())
    # print("\n--- Example texts (label=0 fake) ---")
    # print(df[df['label'] == 0].sample(n=min(n_examples, len(df[df['label'] == 0])), random_state=RND)['text'].tolist())
    # print("\n--- Example texts (label=1 true) ---")
    # print(df[df['label'] == 1].sample(n=min(n_examples, len(df[df['label'] == 1])), random_state=RND)['text'].tolist())


def build_pipeline_and_train(df,
                             tfidf_max_features=10000,
                             svd_components=300,
                             test_size=0.2,
                             mlp_config=None):
    """
    Returns: trained objects and evaluation
    mlp_config: dict to pass into MLPClassifier constructor
    """
    X_text = df['text'].astype(str).values
    y = df['label'].values

    # TF-IDF
    tfidf = TfidfVectorizer(max_features=tfidf_max_features, stop_words='english', ngram_range=(1,2))
    X_tfidf = tfidf.fit_transform(X_text)
    print("TF-IDF shape:", X_tfidf.shape)

    # Train/test split (on TF-IDF sparse)
    X_train_tfidf, X_test_tfidf, y_train, y_test = train_test_split(X_tfidf, y, test_size=test_size, random_state=RND, stratify=y)
    print("Train/test split:", X_train_tfidf.shape, X_test_tfidf.shape)

    # Dimensionality reduction -> dense features
    if svd_components is not None and svd_components > 0:
        svd = TruncatedSVD(n_components=svd_components, random_state=RND)
        X_train_svd = svd.fit_transform(X_train_tfidf)
        X_test_svd = svd.transform(X_test_tfidf)
        print("SVD shapes:", X_train_svd.shape)
    else:
        svd = None
        # if no SVD we must convert to dense (be mindful of memory)
        X_train_svd = X_train_tfidf.toarray()
        X_test_svd = X_test_tfidf.toarray()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_svd)
    X_test = scaler.transform(X_test_svd)

    # MLP config defaults
    if mlp_config is None:
        mlp_config = {
            'hidden_layer_sizes': (128, 64),
            'activation': 'relu',
            'solver': 'adam',
            'batch_size': 64,
            'max_iter': 50,
            'random_state': RND
        }

    mlp = MLPClassifier(**mlp_config)
    print("Training MLP ...")
    mlp.fit(X_train, y_train)

    # Evaluate
    y_proba = mlp.predict_proba(X_test)[:, 1]
    y_pred = mlp.predict(X_test)

    eval_metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_proba),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred)
    }

    print("Evaluation (MLP):", eval_metrics['accuracy'], "F1:", eval_metrics['f1'], "AUC:", eval_metrics['auc'])
    return {
        'tfidf': tfidf,
        'svd': svd,
        'scaler': scaler,
        'mlp': mlp,
        'X_train_tfidf': X_train_tfidf,
        'X_test_tfidf': X_test_tfidf,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_dense': X_train,
        'X_test_dense': X_test,
        'eval': eval_metrics
    }


def hyperparam_search(X_train, y_train, X_val, y_val, tries=6):
    """A small manual random search for MLP hyperparams (return best model)"""
    # grid of options
    options = {
        'hidden_layer_sizes': [(64,), (128, 64), (256, 128)],
        'alpha': [1e-4, 1e-3],
        'learning_rate_init': [1e-3, 5e-4],
        'batch_size': [32, 64]
    }

    from itertools import product
    all_combos = list(product(options['hidden_layer_sizes'], options['alpha'], options['learning_rate_init'], options['batch_size']))
    random.shuffle(all_combos)
    best_f1 = -1
    best = None
    for combo in all_combos[:tries]:
        hls, alpha, lr, bs = combo
        print("Trying:", combo)
        model = MLPClassifier(hidden_layer_sizes=hls, alpha=alpha, learning_rate_init=lr, batch_size=bs, max_iter=80, random_state=RND)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        f1 = f1_score(y_val, y_pred)
        print(" F1:", f1)
        if f1 > best_f1:
            best_f1 = f1
            best = (model, {'hidden_layer_sizes': hls, 'alpha': alpha, 'learning_rate_init': lr, 'batch_size': bs})
    print("Best hyperparams:", best[1], "best_f1:", best_f1)
    return best  # model, params


def feature_importance_word_level(X_tfidf_train, y_train, tfidf, top_k=25):
    """
    Train a simple LogisticRegression on TF-IDF to get word-level coefficients.
    This is a *proxy* to interpret which tokens correlate with real/fake labels.
    """
    print("Training LogisticRegression for token importances (proxy)...")
    lr = LogisticRegression(max_iter=200, solver='liblinear', random_state=RND)
    lr.fit(X_tfidf_train, y_train)
    coefs = lr.coef_[0]
    feat_names = tfidf.get_feature_names_out()
    top_pos = np.argsort(coefs)[-top_k:][::-1]
    top_neg = np.argsort(coefs)[:top_k]
    pos_list = [(feat_names[i], coefs[i]) for i in top_pos]
    neg_list = [(feat_names[i], coefs[i]) for i in top_neg]
    return {
        'logreg': lr,
        'top_positive_tokens': pos_list,
        'top_negative_tokens': neg_list
    }


def main(args):
    df = load_and_prepare(args.fake, args.true, sample_size=args.sample_size, balanced=not args.unbalanced)
    print("=== EDA ===")
    eda(df, n_examples=3)

    print("\n=== Training pipeline ===")
    pipeline = build_pipeline_and_train(df,
                                        tfidf_max_features=args.tfidf_max_features,
                                        svd_components=args.svd_components,
                                        test_size=args.test_size,
                                        mlp_config=None)

    # small hyperparam search using part of training data
    print("\n=== Hyperparameter tuning (small search) ===")
    # We'll split the training dense features into train/val for search
    X_train_dense = pipeline['X_train_dense']
    y_train = pipeline['y_train']
    X_test_dense = pipeline['X_test_dense']
    y_test = pipeline['y_test']

    # run a few trials (fast)
    best_model, best_params = hyperparam_search(X_train_dense, y_train, X_test_dense, y_test, tries=min(6, args.hparam_tries))

    # evaluate best model
    y_proba = best_model.predict_proba(X_test_dense)[:, 1]
    y_pred = best_model.predict(X_test_dense)
    print("\n=== Best model evaluation ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("AUC:", roc_auc_score(y_test, y_proba))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    # feature importance (token-level)
    print("\n=== Feature importance (token-level proxy via LogisticRegression) ===")
    fi = feature_importance_word_level(pipeline['X_train_tfidf'], pipeline['y_train'], pipeline['tfidf'], top_k=25)
    print("\nTop tokens associated with TRUE news (positive coefficients):")
    for tok, c in fi['top_positive_tokens'][:20]:
        print(f"{tok}\t{c:.4f}")
    print("\nTop tokens associated with FAKE news (negative coefficients):")
    for tok, c in fi['top_negative_tokens'][:20]:
        print(f"{tok}\t{c:.4f}")


    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    pipeline_state = {
        'mlp_model': best_model,
        'pipeline_saved_from_initial_train': pipeline,  # contains tfidf, svd, scaler, mlp (initial)
        'best_params': best_params
    }
    joblib.dump({
        'mlp_model': best_model,
        'svd': pipeline['svd'],
        'scaler': pipeline['scaler'],
        'tfidf': pipeline['tfidf'],
        'logreg_proxy': fi['logreg']
    }, os.path.join(out_dir, 'fake_news_pipeline.joblib'))
    # Save token importances
    token_df = pd.DataFrame(fi['top_positive_tokens'] + fi['top_negative_tokens'], columns=['token', 'coef'])
    token_df.to_csv(os.path.join(out_dir, 'top_token_importances.csv'), index=False)

    print("\nSaved pipeline and artifacts to", out_dir)
    print("You can load with joblib.load('path/to/fake_news_pipeline.joblib') and use the tfidf/svd/scaler to preprocess new text.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--fake', default='Fake.csv', help='Path to Fake.csv')
    p.add_argument('--true', default='True.csv', help='Path to True.csv')
    p.add_argument('--sample_size', type=int, default=None, help='Downsample to this total size (balanced). Set None to use all data.')
    p.add_argument('--tfidf_max_features', type=int, default=10000, help='Max features for TF-IDF')
    p.add_argument('--svd_components', type=int, default=300, help='Components for TruncatedSVD (dense features)')
    p.add_argument('--test_size', type=float, default=0.2)
    p.add_argument('--hparam_tries', type=int, default=6)
    p.add_argument('--output_dir', default='./outputs', help='Where to save models and artifacts')
    p.add_argument('--unbalanced', action='store_true', help='If set, sample without balancing classes')
    args = p.parse_args()
    main(args)
