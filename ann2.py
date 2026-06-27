

import os
import random
import argparse
import joblib
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report, roc_curve)
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
RND = 42
np.random.seed(RND)
random.seed(RND)


def find_text_column(df):
    """Intelligently find the main text column in the dataframe."""
    candidates = ['text', 'Text', 'content', 'Content', 'article', 'Article',
                  'title', 'Title', 'headline', 'Headline', 'body', 'Body']
    
    for c in candidates:
        if c in df.columns:
            return c
    
    # Fallback: choose column with longest average string length
    string_cols = [c for c in df.columns if df[c].dtype == object]
    if not string_cols:
        raise ValueError("No text column found in dataframe.")
    
    lens = {c: df[c].astype(str).str.len().mean() for c in string_cols}
    return max(lens, key=lens.get)


def clean_text(text):
    """Basic text cleaning."""
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text


def load_and_prepare(fake_path, true_path, sample_size=None, balanced=True):
    """Load CSVs, detect text column automatically, combine and label."""
    
    # Check if files exist
    if not os.path.exists(fake_path):
        raise FileNotFoundError(f"Fake news file not found: {fake_path}")
    if not os.path.exists(true_path):
        raise FileNotFoundError(f"True news file not found: {true_path}")
    
    print(f"Loading data from:\n  - {fake_path}\n  - {true_path}")
    
    df_fake = pd.read_csv(fake_path)
    df_true = pd.read_csv(true_path)
    
    print(f"Initial sizes: Fake={len(df_fake)}, True={len(df_true)}")
    
    # Find text columns
    txt_f = find_text_column(df_fake)
    txt_t = find_text_column(df_true)
    print(f"Using text columns: Fake='{txt_f}', True='{txt_t}'")
    
    # Extract and rename
    df_fake = df_fake[[txt_f]].copy()
    df_true = df_true[[txt_t]].copy()
    df_fake.columns = ['text']
    df_true.columns = ['text']
    
    # Clean text
    df_fake['text'] = df_fake['text'].apply(clean_text)
    df_true['text'] = df_true['text'].apply(clean_text)
    
    # Remove empty texts
    df_fake = df_fake[df_fake['text'].str.len() > 10]
    df_true = df_true[df_true['text'].str.len() > 10]
    
    # Add labels
    df_fake['label'] = 0
    df_true['label'] = 1
    
    # Combine and shuffle
    df = pd.concat([df_fake, df_true], ignore_index=True)
    df = df.sample(frac=1, random_state=RND).reset_index(drop=True)
    
    # Sampling
    if sample_size is not None and sample_size < len(df):
        if balanced:
            per_class = sample_size // 2
            pos = df[df['label'] == 1].sample(
                n=min(per_class, (df['label'] == 1).sum()), 
                random_state=RND
            )
            neg = df[df['label'] == 0].sample(
                n=min(per_class, (df['label'] == 0).sum()), 
                random_state=RND
            )
            df = pd.concat([pos, neg]).sample(frac=1, random_state=RND).reset_index(drop=True)
            print(f"Sampled {len(df)} balanced records")
        else:
            df = df.sample(n=sample_size, random_state=RND).reset_index(drop=True)
            print(f"Sampled {len(df)} records")
    
    return df


def eda(df, output_dir='./outputs', save_plots=True):
    """Enhanced exploratory data analysis with visualizations."""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    print(f"\nTotal records: {len(df)}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts())
    print(f"\nClass balance: {df['label'].value_counts(normalize=True)}")
    
    df['text_len'] = df['text'].str.len()
    df['word_count'] = df['text'].str.split().str.len()
    
    print(f"\nText length statistics:")
    print(df.groupby('label')['text_len'].describe())
    
    print(f"\nWord count statistics:")
    print(df.groupby('label')['word_count'].describe())
    
    if save_plots:
        os.makedirs(output_dir, exist_ok=True)
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Text length distribution
        axes[0, 0].hist([df[df['label']==0]['text_len'], 
                         df[df['label']==1]['text_len']], 
                        label=['Fake', 'True'], bins=50, alpha=0.7)
        axes[0, 0].set_xlabel('Text Length (characters)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Text Length Distribution')
        axes[0, 0].legend()
        
        # Word count distribution
        axes[0, 1].hist([df[df['label']==0]['word_count'], 
                         df[df['label']==1]['word_count']], 
                        label=['Fake', 'True'], bins=50, alpha=0.7)
        axes[0, 1].set_xlabel('Word Count')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Word Count Distribution')
        axes[0, 1].legend()
        
        # Class distribution
        df['label'].value_counts().plot(kind='bar', ax=axes[1, 0], color=['coral', 'skyblue'])
        axes[1, 0].set_xlabel('Label (0=Fake, 1=True)')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Class Distribution')
        axes[1, 0].set_xticklabels(['Fake', 'True'], rotation=0)
        
        # Box plot for text lengths
        df.boxplot(column='text_len', by='label', ax=axes[1, 1])
        axes[1, 1].set_xlabel('Label (0=Fake, 1=True)')
        axes[1, 1].set_ylabel('Text Length')
        axes[1, 1].set_title('Text Length by Class')
        plt.suptitle('')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'eda_plots.png'), dpi=300, bbox_inches='tight')
        print(f"\nEDA plots saved to {output_dir}/eda_plots.png")
        plt.close()


def build_pipeline_and_train(df, tfidf_max_features=10000, svd_components=300,
                             test_size=0.2, mlp_config=None):
    """Build and train the complete pipeline."""
    
    #print("\n" + "="*60)
    print("BUILDING AND TRAINING PIPELINE")
    #print("="*60)
    
    X_text = df['text'].values
    y = df['label'].values
    
    # TF-IDF vectorization
    print("\nCreating TF-IDF features...")
    tfidf = TfidfVectorizer(
        max_features=tfidf_max_features,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    X_tfidf = tfidf.fit_transform(X_text)
    print(f"TF-IDF shape: {X_tfidf.shape}")
    print(f"Sparsity: {(1 - X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1])):.4f}")
    
    # Train/test split
    X_train_tfidf, X_test_tfidf, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=test_size, random_state=RND, stratify=y
    )
    print(f"\nTrain/test split: {X_train_tfidf.shape} / {X_test_tfidf.shape}")
    
    # Dimensionality reduction
    if svd_components and svd_components > 0:
        print(f"\nApplying TruncatedSVD (n_components={svd_components})...")
        svd = TruncatedSVD(n_components=svd_components, random_state=RND)
        X_train_svd = svd.fit_transform(X_train_tfidf)
        X_test_svd = svd.transform(X_test_tfidf)
        print(f"Explained variance ratio: {svd.explained_variance_ratio_.sum():.4f}")
    else:
        print("\nSkipping SVD, converting to dense...")
        svd = None
        X_train_svd = X_train_tfidf.toarray()
        X_test_svd = X_test_tfidf.toarray()
    
    # Feature scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_svd)
    X_test = scaler.transform(X_test_svd)
    
    # MLP configuration
    if mlp_config is None:
        mlp_config = {
            'hidden_layer_sizes': (128, 64),
            'activation': 'relu',
            'solver': 'adam',
            'batch_size': 64,
            'max_iter': 100,
            'early_stopping': True,
            'validation_fraction': 0.1,
            'n_iter_no_change': 10,
            'random_state': RND,
            'verbose': True
        }
    
    print(f"\nTraining MLPClassifier with config:")
    for k, v in mlp_config.items():
        print(f"  {k}: {v}")
    
    mlp = MLPClassifier(**mlp_config)
    mlp.fit(X_train, y_train)
    
    # Evaluation
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    y_train_pred = mlp.predict(X_train)
    y_train_proba = mlp.predict_proba(X_train)[:, 1]
    y_test_pred = mlp.predict(X_test)
    y_test_proba = mlp.predict_proba(X_test)[:, 1]
    
    train_metrics = {
        'accuracy': accuracy_score(y_train, y_train_pred),
        'precision': precision_score(y_train, y_train_pred),
        'recall': recall_score(y_train, y_train_pred),
        'f1': f1_score(y_train, y_train_pred),
        'auc': roc_auc_score(y_train, y_train_proba)
    }
    
    test_metrics = {
        'accuracy': accuracy_score(y_test, y_test_pred),
        'precision': precision_score(y_test, y_test_pred),
        'recall': recall_score(y_test, y_test_pred),
        'f1': f1_score(y_test, y_test_pred),
        'auc': roc_auc_score(y_test, y_test_proba),
        'confusion_matrix': confusion_matrix(y_test, y_test_pred),
        'classification_report': classification_report(y_test, y_test_pred)
    }
    
    print("\nTraining Set Performance:")
    for k, v in train_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nTest Set Performance:")
    for k, v in test_metrics.items():
        if k not in ['confusion_matrix', 'classification_report']:
            print(f"  {k}: {v:.4f}")
    
    print("\nConfusion Matrix (Test):")
    print(test_metrics['confusion_matrix'])
    
    print("\nClassification Report (Test):")
    print(test_metrics['classification_report'])
    
    return {
        'tfidf': tfidf,
        'svd': svd,
        'scaler': scaler,
        'mlp': mlp,
        'X_train_tfidf': X_train_tfidf,
        'X_test_tfidf': X_test_tfidf,
        'y_train': y_train,
        'y_test': y_test,
        'X_train': X_train,
        'X_test': X_test,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'y_test_proba': y_test_proba
    }


def hyperparam_search(X_train, y_train, X_val, y_val, n_trials=8):
    """Enhanced hyperparameter search with better options."""
    
    print("\n" + "="*60)
    print("HYPERPARAMETER SEARCH")
    print("="*60)
    
    options = {
        'hidden_layer_sizes': [(64,), (128, 64), (256, 128), (128, 64, 32)],
        'alpha': [1e-4, 1e-3, 1e-2],
        'learning_rate_init': [1e-3, 5e-4, 1e-4],
        'batch_size': [32, 64, 128]
    }
    
    from itertools import product
    all_combos = list(product(
        options['hidden_layer_sizes'],
        options['alpha'],
        options['learning_rate_init'],
        options['batch_size']
    ))
    
    random.shuffle(all_combos)
    
    best_f1 = -1
    best_model = None
    best_params = None
    
    print(f"\nTrying {min(n_trials, len(all_combos))} configurations...\n")
    
    for i, (hls, alpha, lr, bs) in enumerate(all_combos[:n_trials], 1):
        config = {
            'hidden_layer_sizes': hls,
            'alpha': alpha,
            'learning_rate_init': lr,
            'batch_size': bs
        }
        
        print(f"Trial {i}/{min(n_trials, len(all_combos))}: {config}")
        
        model = MLPClassifier(
            hidden_layer_sizes=hls,
            alpha=alpha,
            learning_rate_init=lr,
            batch_size=bs,
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=RND,
            verbose=False
        )
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        
        print(f"  → Accuracy: {acc:.4f}, F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_params = config
            print(f"  ✓ New best F1: {best_f1:.4f}")
        print()
    
    print("="*60)
    print(f"Best hyperparameters (F1={best_f1:.4f}):")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print("="*60)
    
    return best_model, best_params


def feature_importance_analysis(X_tfidf_train, y_train, tfidf, top_k=30):
    """Analyze feature importance using Logistic Regression."""
    
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    print("\nTraining Logistic Regression for token importance...")
    lr = LogisticRegression(max_iter=300, solver='liblinear', random_state=RND, C=1.0)
    lr.fit(X_tfidf_train, y_train)
    
    coefs = lr.coef_[0]
    feat_names = tfidf.get_feature_names_out()
    
    top_pos_idx = np.argsort(coefs)[-top_k:][::-1]
    top_neg_idx = np.argsort(coefs)[:top_k]
    
    pos_list = [(feat_names[i], coefs[i]) for i in top_pos_idx]
    neg_list = [(feat_names[i], coefs[i]) for i in top_neg_idx]
    
    print(f"\nTop {min(20, top_k)} tokens for TRUE news (positive coefficients):")
    for token, coef in pos_list[:20]:
        print(f"  {token:30s} {coef:+.4f}")
    
    print(f"\nTop {min(20, top_k)} tokens for FAKE news (negative coefficients):")
    for token, coef in neg_list[:20]:
        print(f"  {token:30s} {coef:+.4f}")
    
    return {
        'logreg': lr,
        'top_positive_tokens': pos_list,
        'top_negative_tokens': neg_list
    }


def plot_results(pipeline, output_dir):
    """Create visualization plots for model results."""
    
    print("\nGenerating result visualizations...")
    
    # ROC Curve
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(pipeline['y_test'], pipeline['y_test_proba'])
    roc_auc = auc(fpr, tpr)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # ROC Curve
    axes[0].plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0].set_xlim([0.0, 1.0])
    axes[0].set_ylim([0.0, 1.05])
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve')
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)
    
    # Confusion Matrix
    cm = pipeline['test_metrics']['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=['Fake', 'True'], yticklabels=['Fake', 'True'])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    axes[1].set_title('Confusion Matrix')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_results.png'), dpi=300, bbox_inches='tight')
    print(f"Results plots saved to {output_dir}/model_results.png")
    plt.close()


def save_pipeline(pipeline, best_model, best_params, fi_results, output_dir):
    """Save all pipeline components and results."""
    
    print("\n" + "="*60)
    print("SAVING PIPELINE")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save main pipeline
    pipeline_dict = {
        'mlp_model': best_model,
        'tfidf': pipeline['tfidf'],
        'svd': pipeline['svd'],
        'scaler': pipeline['scaler'],
        'logreg_proxy': fi_results['logreg'],
        'best_params': best_params,
        'test_metrics': pipeline['test_metrics'],
        'timestamp': datetime.now().isoformat()
    }
    
    joblib.dump(pipeline_dict, os.path.join(output_dir, 'fake_news_pipeline.joblib'))
    print(f"✓ Pipeline saved: {output_dir}/fake_news_pipeline.joblib")
    
    # Save token importances
    tokens_df = pd.DataFrame(
        fi_results['top_positive_tokens'] + fi_results['top_negative_tokens'],
        columns=['token', 'coefficient']
    )
    tokens_df.to_csv(os.path.join(output_dir, 'token_importances.csv'), index=False)
    print(f"✓ Token importances saved: {output_dir}/token_importances.csv")
    
    # Save metrics
    metrics_df = pd.DataFrame([pipeline['test_metrics']])
    metrics_df = metrics_df.drop(columns=['confusion_matrix', 'classification_report'])
    metrics_df.to_csv(os.path.join(output_dir, 'test_metrics.csv'), index=False)
    print(f"✓ Test metrics saved: {output_dir}/test_metrics.csv")
    
    # Save summary report
    with open(os.path.join(output_dir, 'model_summary.txt'), 'w') as f:
        f.write("="*60 + "\n")
        f.write("FAKE NEWS DETECTION MODEL - SUMMARY REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("Best Hyperparameters:\n")
        for k, v in best_params.items():
            f.write(f"  {k}: {v}\n")
        
        f.write("\nTest Set Performance:\n")
        for k, v in pipeline['test_metrics'].items():
            if k not in ['confusion_matrix', 'classification_report']:
                f.write(f"  {k}: {v:.4f}\n")
        
        f.write("\n" + pipeline['test_metrics']['classification_report'])
    
    print(f"✓ Summary report saved: {output_dir}/model_summary.txt")
    print("\n" + "="*60)


def main(args):
    """Main execution function."""
    
    print("\n" + "="*60)
    print("FAKE NEWS DETECTION - ANN PIPELINE")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load data
    df = load_and_prepare(
        args.fake, 
        args.true, 
        sample_size=args.sample_size,
        balanced=not args.unbalanced
    )
    
    # EDA
    eda(df, output_dir=args.output_dir, save_plots=True)
    
    # Build and train initial pipeline
    pipeline = build_pipeline_and_train(
        df,
        tfidf_max_features=args.tfidf_max_features,
        svd_components=args.svd_components,
        test_size=args.test_size
    )
    
    # Hyperparameter search
    if args.hparam_search:
        best_model, best_params = hyperparam_search(
            pipeline['X_train'],
            pipeline['y_train'],
            pipeline['X_test'],
            pipeline['y_test'],
            n_trials=args.hparam_trials
        )
        
        # Evaluate best model
        y_pred = best_model.predict(pipeline['X_test'])
        y_proba = best_model.predict_proba(pipeline['X_test'])[:, 1]
        
        print("\n" + "="*60)
        print("BEST MODEL - FINAL EVALUATION")
        print("="*60)
        print(f"Accuracy:  {accuracy_score(pipeline['y_test'], y_pred):.4f}")
        print(f"Precision: {precision_score(pipeline['y_test'], y_pred):.4f}")
        print(f"Recall:    {recall_score(pipeline['y_test'], y_pred):.4f}")
        print(f"F1 Score:  {f1_score(pipeline['y_test'], y_pred):.4f}")
        print(f"ROC AUC:   {roc_auc_score(pipeline['y_test'], y_proba):.4f}")
        
        pipeline['test_metrics'].update({
            'accuracy': accuracy_score(pipeline['y_test'], y_pred),
            'precision': precision_score(pipeline['y_test'], y_pred),
            'recall': recall_score(pipeline['y_test'], y_pred),
            'f1': f1_score(pipeline['y_test'], y_pred),
            'auc': roc_auc_score(pipeline['y_test'], y_proba),
            'confusion_matrix': confusion_matrix(pipeline['y_test'], y_pred)
        })
        pipeline['y_test_proba'] = y_proba
    else:
        best_model = pipeline['mlp']
        best_params = {
            'hidden_layer_sizes': (128, 64),
            'alpha': 0.0001,
            'learning_rate_init': 0.001,
            'batch_size': 64
        }
    
    # Feature importance analysis
    fi_results = feature_importance_analysis(
        pipeline['X_train_tfidf'],
        pipeline['y_train'],
        pipeline['tfidf'],
        top_k=30
    )
    
    # Plot results
    plot_results(pipeline, args.output_dir)
    
    # Save everything
    save_pipeline(pipeline, best_model, best_params, fi_results, args.output_dir)
    
    print(f"\n✓ Pipeline completed successfully!")
    print(f"✓ All outputs saved to: {args.output_dir}")
    #print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Fake News Detection using ANN (MLPClassifier)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--fake', default='Fake.csv',
                       help='Path to Fake.csv file')
    parser.add_argument('--true', default='True.csv',
                       help='Path to True.csv file')
    parser.add_argument('--sample_size', type=int, default=None,
                       help='Downsample to this total size (balanced)')
    parser.add_argument('--tfidf_max_features', type=int, default=10000,
                       help='Maximum features for TF-IDF vectorizer')
    parser.add_argument('--svd_components', type=int, default=300,
                       help='Number of components for TruncatedSVD')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Test set proportion')
    parser.add_argument('--hparam_search', action='store_true',
                       help='Perform hyperparameter search')
    parser.add_argument('--hparam_trials', type=int, default=8,
                       help='Number of hyperparameter trials')
    parser.add_argument('--output_dir', default='./outputs',
                       help='Directory to save outputs')
    parser.add_argument('--unbalanced', action='store_true',
                       help='Do not balance classes when sampling')
    
    args = parser.parse_args()
    main(args)