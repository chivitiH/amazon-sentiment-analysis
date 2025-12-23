"""Train sentiment analysis model"""
import pandas as pd
import numpy as np
import yaml
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def load_config():
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def load_processed_data(filepath):
    """Load preprocessed data"""
    print(f"📥 Loading processed data...")
    df = pd.read_csv(filepath)
    print(f"✅ Loaded {len(df):,} reviews")
    return df

def create_features(X_train, X_test, max_features=5000):
    """Create TF-IDF features"""
    print(f"\n🔢 Creating TF-IDF features (max_features={max_features})...")
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),  # unigrams + bigrams
        min_df=2,
        max_df=0.95
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"✅ Feature shape: {X_train_tfidf.shape}")
    
    return X_train_tfidf, X_test_tfidf, vectorizer

def train_model(X_train, y_train):
    """Train logistic regression model"""
    print("\n🤖 Training Logistic Regression...")
    
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    print("✅ Training complete!")
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    print("\n📊 Evaluating model...")
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\n🎯 Accuracy: {acc*100:.2f}%")
    
    print("\n📈 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    return y_pred

def plot_confusion_matrix(y_test, y_pred, output_dir):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    output_path = Path(output_dir) / 'confusion_matrix.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Confusion matrix saved: {output_path}")

def save_model(model, vectorizer, output_dir):
    """Save trained model and vectorizer"""
    model_path = Path(output_dir) / 'sentiment_model.joblib'
    vectorizer_path = Path(output_dir) / 'tfidf_vectorizer.joblib'
    
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    
    print(f"\n💾 Model saved: {model_path}")
    print(f"💾 Vectorizer saved: {vectorizer_path}")

def main():
    print("="*50)
    print("🚀 TRAINING SENTIMENT ANALYSIS MODEL")
    print("="*50)
    
    # Load config
    config = load_config()
    
    # Load data
    data_path = Path(config['data']['processed']) / 'processed_reviews.csv'
    df = load_processed_data(data_path)
    
    # Split data
    X = df['text_clean']
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config['model']['test_size'],
        random_state=config['model']['random_state'],
        stratify=y
    )
    
    print(f"\n✂️  Train: {len(X_train):,} | Test: {len(X_test):,}")
    
    # Create features
    X_train_tfidf, X_test_tfidf, vectorizer = create_features(
        X_train, X_test, 
        max_features=config['model']['max_features']
    )
    
    # Train
    model = train_model(X_train_tfidf, y_train)
    
    # Evaluate
    y_pred = evaluate_model(model, X_test_tfidf, y_test)
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, config['paths']['reports'])
    
    # Save
    save_model(model, vectorizer, config['paths']['models'])
    
    print("\n✅ TRAINING COMPLETE!")
    print("="*50)

if __name__ == "__main__":
    main()
