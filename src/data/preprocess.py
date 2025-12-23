"""Preprocess Amazon reviews data"""
import pandas as pd
import numpy as np
import yaml
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from utils.text_processing import TextCleaner

def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def load_raw_data(filepath):
    """Load raw reviews data"""
    print(f"📥 Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"✅ Loaded {len(df):,} reviews")
    return df

def create_binary_labels(df, min_positive=4, max_negative=2):
    """Convert 5-star ratings to binary sentiment"""
    df = df.copy()
    
    # Positive: >= 4 stars
    df_positive = df[df['Score'] >= min_positive].copy()
    df_positive['sentiment'] = 1
    
    # Negative: <= 2 stars
    df_negative = df[df['Score'] <= max_negative].copy()
    df_negative['sentiment'] = 0
    
    # Combine and shuffle
    df_binary = pd.concat([df_positive, df_negative], ignore_index=True)
    df_binary = df_binary.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\n📊 Distribution:")
    print(f"   Positive: {len(df_positive):,} ({len(df_positive)/len(df_binary)*100:.1f}%)")
    print(f"   Negative: {len(df_negative):,} ({len(df_negative)/len(df_binary)*100:.1f}%)")
    
    return df_binary

def clean_data(df):
    """Clean and preprocess text"""
    print("\n🧹 Cleaning text...")
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['Text'], keep='first')
    
    # Remove empty texts
    df = df[df['Text'].notna() & (df['Text'].str.strip() != '')]
    
    # Clean text
    cleaner = TextCleaner(remove_stopwords=True, lemmatize=True)
    df['text_clean'] = cleaner.clean_texts(df['Text'].values)
    
    # Remove too short texts (< 3 words)
    df['word_count'] = df['text_clean'].str.split().str.len()
    df = df[df['word_count'] >= 3]
    
    print(f"✅ Cleaned data: {len(df):,} reviews")
    
    return df

def save_processed_data(df, output_dir):
    """Save processed data"""
    output_path = Path(output_dir) / 'processed_reviews.csv'
    df.to_csv(output_path, index=False)
    print(f"\n💾 Saved to: {output_path}")
    
    # Save basic stats
    stats = {
        'total_reviews': len(df),
        'positive': int((df['sentiment'] == 1).sum()),
        'negative': int((df['sentiment'] == 0).sum()),
        'avg_word_count': float(df['word_count'].mean()),
        'max_word_count': int(df['word_count'].max())
    }
    
    stats_path = Path(output_dir) / 'data_stats.yaml'
    with open(stats_path, 'w') as f:
        yaml.dump(stats, f)
    print(f"📊 Stats saved to: {stats_path}")

def main():
    """Main preprocessing pipeline"""
    print("="*50)
    print("🚀 AMAZON REVIEWS - PREPROCESSING")
    print("="*50)
    
    # Load config
    config = load_config()
    
    # Load data
    df = load_raw_data(config['data']['raw'])
    
    # Create binary labels
    df = create_binary_labels(
        df,
        min_positive=config['model']['min_score_positive'],
        max_negative=config['model']['max_score_negative']
    )
    
    # Clean data
    df = clean_data(df)
    
    # Save
    save_processed_data(df, config['data']['processed'])
    
    print("\n✅ PREPROCESSING COMPLETE!")
    print("="*50)

if __name__ == "__main__":
    main()
