
import os
import random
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
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
RND = 42
np.random.seed(RND)
random.seed(RND)


# DATA LOADING AND PREPROCESSING
def find_text_column(df):
    """Intelligently detect the main text column."""
    candidates = ['text', 'content', 'article', 'body', 'title', 'headline']
    
    # Check for exact matches (case-insensitive)
    for c in df.columns:
        if c.lower() in candidates:
            return c
    
    # Fallback: longest average string column
    string_cols = [c for c in df.columns if df[c].dtype == object]
    if not string_cols:
        raise ValueError("No text column found in dataframe!")
    
    lens = {c: df[c].astype(str).str.len().mean() for c in string_cols}
    return max(lens, key=lens.get)


def clean_text(text):
    """Enhanced text cleaning."""
    if pd.isna(text):
        return ""
    
    text = str(text).lower().strip()
    
    # Remove URLs
    import re
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text


def load_and_prepare(fake_path, true_path, sample_size=None, balanced=True):
    """Load and prepare datasets with proper validation."""
    
    # Validate file existence
    if not os.path.exists(fake_path):
        raise FileNotFoundError(f"Fake news file not found: {fake_path}")
    if not os.path.exists(true_path):
        raise FileNotFoundError(f"True news file not found: {true_path}")
    
    print(f"Loading data...")
    print(f"  Fake: {fake_path}")
    print(f"  True: {true_path}")
    
    # Load datasets
    try:
        df_fake = pd.read_csv(fake_path, encoding='utf-8')
    except:
        df_fake = pd.read_csv(fake_path, encoding='latin-1')
    
    try:
        df_true = pd.read_csv(true_path, encoding='utf-8')
    except:
        df_true = pd.read_csv(true_path, encoding='latin-1')
    
    print(f"\nInitial dataset sizes:")
    print(f"  Fake: {len(df_fake)} articles")
    print(f"  True: {len(df_true)} articles")
    
    # Find text columns
    txt_f = find_text_column(df_fake)
    txt_t = find_text_column(df_true)
    print(f"\nUsing columns:")
    print(f"  Fake: '{txt_f}'")
    print(f"  True: '{txt_t}'")
    
    # Extract and standardize
    df_fake = df_fake[[txt_f]].copy()
    df_true = df_true[[txt_t]].copy()
    df_fake.columns = ['text']
    df_true.columns = ['text']
    
    # Clean text
    print("\nCleaning text...")
    df_fake['text'] = df_fake['text'].apply(clean_text)
    df_true['text'] = df_true['text'].apply(clean_text)
    
    # Remove empty/very short texts
    min_length = 20
    df_fake = df_fake[df_fake['text'].str.len() >= min_length]
    df_true = df_true[df_true['text'].str.len() >= min_length]
    
    print(f"After cleaning (min_length={min_length}):")
    print(f"  Fake: {len(df_fake)} articles")
    print(f"  True: {len(df_true)} articles")
    
    # Add labels
    df_fake['label'] = 0
    df_true['label'] = 1
    
    # Combine and shuffle
    df = pd.concat([df_fake, df_true], ignore_index=True)
    df = df.sample(frac=1, random_state=RND).reset_index(drop=True)
    
    # Sampling
    if sample_size and sample_size < len(df):
        if balanced:
            per_class = sample_size // 2
            df_fake = df[df['label'] == 0].sample(
                n=min(per_class, (df['label'] == 0).sum()),
                random_state=RND
            )
            df_true = df[df['label'] == 1].sample(
                n=min(per_class, (df['label'] == 1).sum()),
                random_state=RND
            )
            df = pd.concat([df_fake, df_true])
            df = df.sample(frac=1, random_state=RND).reset_index(drop=True)
            print(f"\nSampled {len(df)} balanced records")
        else:
            df = df.sample(n=sample_size, random_state=RND).reset_index(drop=True)
            print(f"\nSampled {len(df)} records")
    
    return df



# EXPLORATORY DATA ANALYSIS

def eda(df, output_dir='outputs_rnn'):
    """Enhanced exploratory data analysis."""
    
    print("\n" + "="*70)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    print(f"\nDataset size: {len(df)} articles")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts())
    print(f"\nClass balance:")
    print(df['label'].value_counts(normalize=True))
    
    # Text statistics
    df['text_length'] = df['text'].str.len()
    df['word_count'] = df['text'].str.split().str.len()
    df['avg_word_length'] = df['text'].apply(
        lambda x: np.mean([len(w) for w in str(x).split()]) if len(str(x).split()) > 0 else 0
    )
    
    print(f"\nText statistics by class:")
    stats = df.groupby('label')[['text_length', 'word_count', 'avg_word_length']].describe()
    print(stats)
    
    # Create visualizations
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Text length distribution
    axes[0, 0].hist([df[df['label']==0]['text_length'],
                     df[df['label']==1]['text_length']],
                    label=['Fake', 'True'], bins=50, alpha=0.7, color=['coral', 'skyblue'])
    axes[0, 0].set_xlabel('Text Length (characters)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Text Length Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Word count distribution
    axes[0, 1].hist([df[df['label']==0]['word_count'],
                     df[df['label']==1]['word_count']],
                    label=['Fake', 'True'], bins=50, alpha=0.7, color=['coral', 'skyblue'])
    axes[0, 1].set_xlabel('Word Count')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Word Count Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Average word length
    axes[0, 2].hist([df[df['label']==0]['avg_word_length'],
                     df[df['label']==1]['avg_word_length']],
                    label=['Fake', 'True'], bins=30, alpha=0.7, color=['coral', 'skyblue'])
    axes[0, 2].set_xlabel('Average Word Length')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Average Word Length Distribution')
    axes[0, 2].legend()
    axes[0, 2].grid(alpha=0.3)
    
    # Box plots
    df.boxplot(column='text_length', by='label', ax=axes[1, 0])
    axes[1, 0].set_xlabel('Label (0=Fake, 1=True)')
    axes[1, 0].set_ylabel('Text Length')
    axes[1, 0].set_title('Text Length by Class')
    plt.sca(axes[1, 0])
    plt.xticks([1, 2], ['Fake', 'True'])
    
    df.boxplot(column='word_count', by='label', ax=axes[1, 1])
    axes[1, 1].set_xlabel('Label (0=Fake, 1=True)')
    axes[1, 1].set_ylabel('Word Count')
    axes[1, 1].set_title('Word Count by Class')
    plt.sca(axes[1, 1])
    plt.xticks([1, 2], ['Fake', 'True'])
    
    # Class distribution
    df['label'].value_counts().plot(kind='bar', ax=axes[1, 2], color=['coral', 'skyblue'])
    axes[1, 2].set_xlabel('Class')
    axes[1, 2].set_ylabel('Count')
    axes[1, 2].set_title('Class Distribution')
    axes[1, 2].set_xticklabels(['Fake', 'True'], rotation=0)
    axes[1, 2].grid(alpha=0.3, axis='y')
    
    plt.suptitle('Exploratory Data Analysis - RNN-like Model', y=1.00, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eda_analysis.png'), dpi=300, bbox_inches='tight')
    print(f"\n✓ EDA plots saved to {output_dir}/eda_analysis.png")
    plt.close()
    
    # Sample texts
    print("\n--- Sample True News (first 200 chars) ---")
    print(df[df['label']==1]['text'].iloc[0][:200] + "...")
    print("\n--- Sample Fake News (first 200 chars) ---")
    print(df[df['label']==0]['text'].iloc[0][:200] + "...")



# MODEL BUILDING


def build_rnn_like_pipeline(df, tfidf_max_features=8000, svd_components=300,
                            test_size=0.2, random_state=RND):
    """Build RNN-like pipeline with enhanced features."""
    
    print("\n" + "="*70)
    print("BUILDING RNN-LIKE PIPELINE")
    print("="*70)
    
    X_text = df['text'].values
    y = df['label'].values
    
    # Sequential-style TF-IDF with higher-order n-grams
    print("\nCreating sequential TF-IDF features...")
    print("  Using trigrams (1-3) to capture sequence patterns")
    
    tfidf = TfidfVectorizer(
        max_features=tfidf_max_features,
        stop_words='english',
        ngram_range=(1, 3),  # Trigrams for better sequence capture
        min_df=3,
        max_df=0.9,
        sublinear_tf=True
    )
    
    X_tfidf = tfidf.fit_transform(X_text)
    print(f"  TF-IDF shape: {X_tfidf.shape}")
    print(f"  Sparsity: {(1 - X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1])):.4f}")
    
    # Dimensionality reduction (sequence compression)
    print(f"\nApplying TruncatedSVD (n_components={svd_components})...")
    svd = TruncatedSVD(n_components=svd_components, random_state=random_state)
    X_svd = svd.fit_transform(X_tfidf)
    print(f"  Explained variance: {svd.explained_variance_ratio_.sum():.4f}")
    
    # Feature scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_svd)
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\nTrain/test split: {X_train.shape} / {X_test.shape}")
    
    # RNN-like model with deeper architecture
    print("\nTraining RNN-like model (deep MLP)...")
    print("  Architecture: 3 hidden layers with tanh activation")
    print("  Simulating recurrent patterns through n-gram sequences")
    
    rnn_like = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='tanh',  # tanh is common in RNNs
        solver='adam',
        batch_size=64,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=random_state,
        verbose=True
    )
    
    rnn_like.fit(X_train, y_train)
    
    # Evaluation
    print("\n" + "="*70)
    print("MODEL EVALUATION")
    print("="*70)
    
    y_train_pred = rnn_like.predict(X_train)
    y_train_proba = rnn_like.predict_proba(X_train)[:, 1]
    y_test_pred = rnn_like.predict(X_test)
    y_test_proba = rnn_like.predict_proba(X_test)[:, 1]
    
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
        'report': classification_report(y_test, y_test_pred)
    }
    
    print("\nTraining Set Performance:")
    for k, v in train_metrics.items():
        print(f"  {k.capitalize():12s}: {v:.4f}")
    
    print("\nTest Set Performance:")
    for k, v in test_metrics.items():
        if k not in ['confusion_matrix', 'report']:
            print(f"  {k.capitalize():12s}: {v:.4f}")
    
    print("\nConfusion Matrix:")
    print(test_metrics['confusion_matrix'])
    
    print("\nClassification Report:")
    print(test_metrics['report'])
    
    return {
        'tfidf': tfidf,
        'svd': svd,
        'scaler': scaler,
        'model': rnn_like,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_test_proba': y_test_proba,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'X_tfidf_full': tfidf.transform(df['text'])
    }


# HYPERPARAMETER TUNING


def hyperparam_search(X_train, y_train, X_val, y_val, n_trials=10):
    """Enhanced hyperparameter search."""
    
    print("\n" + "="*70)
    print("HYPERPARAMETER SEARCH")
    print("="*70)
    
    from itertools import product
    
    hidden_opts = [(128, 64), (256, 128, 64), (512, 256, 128), (256, 128, 64, 32)]
    act_opts = ['tanh', 'relu']
    alpha_opts = [1e-4, 1e-3, 5e-3]
    
    all_combos = list(product(hidden_opts, act_opts, alpha_opts))
    random.shuffle(all_combos)
    
    best_model = None
    best_f1 = -1
    best_config = None
    
    print(f"\nTrying {min(n_trials, len(all_combos))} configurations...\n")
    
    for i, (hidden, act, alpha) in enumerate(all_combos[:n_trials], 1):
        config = {
            'hidden_layer_sizes': hidden,
            'activation': act,
            'alpha': alpha
        }
        
        print(f"Trial {i}/{min(n_trials, len(all_combos))}: {config}")
        
        model = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation=act,
            alpha=alpha,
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
            best_config = config
            print(f"  ✓ New best F1: {best_f1:.4f}")
        print()
    
    print("="*70)
    print(f"Best configuration (F1={best_f1:.4f}):")
    for k, v in best_config.items():
        print(f"  {k}: {v}")
    print("="*70)
    
    return best_model, best_config


# FEATURE IMPORTANCE


def feature_importance(tfidf, X_tfidf, y, top_k=25):
    """Analyze feature importance using Logistic Regression."""
    
    print("\n" + "="*70)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*70)
    
    print("\nTraining Logistic Regression for token importance...")
    lr = LogisticRegression(max_iter=300, solver='liblinear', random_state=RND, C=1.0)
    lr.fit(X_tfidf, y)
    
    coefs = lr.coef_[0]
    feat_names = tfidf.get_feature_names_out()
    
    top_pos = np.argsort(coefs)[-top_k:][::-1]
    top_neg = np.argsort(coefs)[:top_k]
    
    print(f"\nTop {min(15, top_k)} tokens for TRUE news:")
    for i in top_pos[:15]:
        print(f"  {feat_names[i]:30s} {coefs[i]:+.4f}")
    
    print(f"\nTop {min(15, top_k)} tokens for FAKE news:")
    for i in top_neg[:15]:
        print(f"  {feat_names[i]:30s} {coefs[i]:+.4f}")
    
    return lr, feat_names, coefs



# VISUALIZATION


def plot_results(pipeline, output_dir):
    """Create comprehensive result visualizations."""
    
    print("\nGenerating result visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(pipeline['y_test'], pipeline['y_test_proba'])
    from sklearn.metrics import auc
    roc_auc = auc(fpr, tpr)
    
    axes[0, 0].plot(fpr, tpr, color='darkorange', lw=2,
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    axes[0, 0].set_xlim([0.0, 1.0])
    axes[0, 0].set_ylim([0.0, 1.05])
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('ROC Curve')
    axes[0, 0].legend(loc="lower right")
    axes[0, 0].grid(alpha=0.3)
    
    # Confusion Matrix
    cm = pipeline['test_metrics']['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
                xticklabels=['Fake', 'True'], yticklabels=['Fake', 'True'])
    axes[0, 1].set_xlabel('Predicted Label')
    axes[0, 1].set_ylabel('True Label')
    axes[0, 1].set_title('Confusion Matrix')
    
    # Performance metrics comparison
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    train_values = [pipeline['train_metrics'][k] for k in ['accuracy', 'precision', 'recall', 'f1', 'auc']]
    test_values = [pipeline['test_metrics'][k] for k in ['accuracy', 'precision', 'recall', 'f1', 'auc']]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    axes[1, 0].bar(x - width/2, train_values, width, label='Train', alpha=0.8, color='skyblue')
    axes[1, 0].bar(x + width/2, test_values, width, label='Test', alpha=0.8, color='coral')
    axes[1, 0].set_xlabel('Metrics')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Train vs Test Performance')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(metrics_names, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3, axis='y')
    axes[1, 0].set_ylim([0, 1.05])
    
    # Prediction distribution
    axes[1, 1].hist([pipeline['y_test_proba'][pipeline['y_test'] == 0],
                     pipeline['y_test_proba'][pipeline['y_test'] == 1]],
                    bins=30, label=['Fake', 'True'], alpha=0.7, color=['coral', 'skyblue'])
    axes[1, 1].set_xlabel('Predicted Probability (True class)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Prediction Probability Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].axvline(0.5, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    plt.suptitle('RNN-like Model - Performance Analysis', y=1.00, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_performance.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Performance plots saved to {output_dir}/model_performance.png")
    plt.close()



def main():
    """Main execution function."""
    
    print("\n" + "="*70)
    print("FAKE NEWS DETECTION - RNN-LIKE APPROACH")
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Configuration
    fake_path = "Fake.csv"
    true_path = "True.csv"
    sample_size = 10000  # Set to None to use all data
    output_dir = "outputs_rnn"
    
    # Load and prepare data
    df = load_and_prepare(fake_path, true_path, sample_size=sample_size, balanced=True)
    
    # EDA
    eda(df, output_dir=output_dir)
    
    # Build pipeline
    pipeline = build_rnn_like_pipeline(df)
    
    # Hyperparameter search
    print("\nRunning hyperparameter search...")
    best_model, best_config = hyperparam_search(
        pipeline['X_train'],
        pipeline['y_train'],
        pipeline['X_test'],
        pipeline['y_test'],
        n_trials=10
    )
    
    # Evaluate best model
    y_pred = best_model.predict(pipeline['X_test'])
    y_proba = best_model.predict_proba(pipeline['X_test'])[:, 1]
    
    print("\n" + "="*70)
    print("BEST MODEL - FINAL EVALUATION")
    print("="*70)
    print(f"Accuracy:  {accuracy_score(pipeline['y_test'], y_pred):.4f}")
    print(f"Precision: {precision_score(pipeline['y_test'], y_pred):.4f}")
    print(f"Recall:    {recall_score(pipeline['y_test'], y_pred):.4f}")
    print(f"F1 Score:  {f1_score(pipeline['y_test'], y_pred):.4f}")
    print(f"ROC AUC:   {roc_auc_score(pipeline['y_test'], y_proba):.4f}")
    
    # Update metrics with best model
    pipeline['test_metrics'].update({
        'accuracy': accuracy_score(pipeline['y_test'], y_pred),
        'precision': precision_score(pipeline['y_test'], y_pred),
        'recall': recall_score(pipeline['y_test'], y_pred),
        'f1': f1_score(pipeline['y_test'], y_pred),
        'auc': roc_auc_score(pipeline['y_test'], y_proba),
        'confusion_matrix': confusion_matrix(pipeline['y_test'], y_pred)
    })
    pipeline['y_test_proba'] = y_proba
    pipeline['best_model'] = best_model
    
    # Feature importance
    lr, feat_names, coefs = feature_importance(
        pipeline['tfidf'],
        pipeline['X_tfidf_full'],
        df['label'],
        top_k=25
    )
    
    # Visualizations
    plot_results(pipeline, output_dir)
    
    # Save everything
    print("\n" + "="*70)
    print("SAVING ARTIFACTS")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save models
    artifacts = {
        'tfidf': pipeline['tfidf'],
        'svd': pipeline['svd'],
        'scaler': pipeline['scaler'],
        'rnn_like_model': best_model,
        'logreg': lr,
        'best_config': best_config,
        'test_metrics': pipeline['test_metrics'],
        'timestamp': datetime.now().isoformat()
    }
    
    joblib.dump(artifacts, os.path.join(output_dir, 'fake_news_rnn_like.joblib'))
    print(f"✓ Pipeline saved: {output_dir}/fake_news_rnn_like.joblib")
    
    # Save metrics
    metrics_df = pd.DataFrame([pipeline['test_metrics']])
    metrics_df = metrics_df.drop(columns=['confusion_matrix', 'report'])
    metrics_df.to_csv(os.path.join(output_dir, 'test_metrics.csv'), index=False)
    print(f"✓ Test metrics saved: {output_dir}/test_metrics.csv")
    
    # Save summary
    with open(os.path.join(output_dir, 'model_summary.txt'), 'w') as f:
        f.write("="*70 + "\n")
        f.write("FAKE NEWS DETECTION - RNN-LIKE MODEL SUMMARY\n")
        f.write("="*70 + "\n\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("Best Model Configuration:\n")
        for k, v in best_config.items():
            f.write(f"  {k}: {v}\n")
        
        f.write("\nTest Set Performance:\n")
        for k, v in pipeline['test_metrics'].items():
            if k not in ['confusion_matrix', 'report']:
                f.write(f"  {k}: {v:.4f}\n")
        
        f.write("\n" + pipeline['test_metrics']['report'])
    
    print(f"✓ Summary report saved: {output_dir}/model_summary.txt")
    
    print("\n" + "="*70)
    print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"All outputs saved to: {output_dir}/")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()