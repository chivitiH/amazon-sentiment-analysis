"""Make predictions with trained model"""
import joblib
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from utils.text_processing import TextCleaner

class SentimentPredictor:
    def __init__(self, model_path='models/sentiment_model.joblib',
                 vectorizer_path='models/tfidf_vectorizer.joblib'):
        """Load trained model and vectorizer"""
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.cleaner = TextCleaner(remove_stopwords=True, lemmatize=True)
    
    def predict(self, text):
        """Predict sentiment for a single text"""
        # Clean text
        text_clean = self.cleaner.clean_text(text)
        
        # Vectorize
        text_vec = self.vectorizer.transform([text_clean])
        
        # Predict
        prediction = self.model.predict(text_vec)[0]
        probability = self.model.predict_proba(text_vec)[0]
        
        sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"
        confidence = probability[prediction] * 100
        
        return {
            'text': text,
            'sentiment': sentiment,
            'confidence': confidence,
            'label': int(prediction)
        }
    
    def predict_batch(self, texts):
        """Predict sentiment for multiple texts"""
        return [self.predict(text) for text in texts]

def main():
    """Test predictions"""
    predictor = SentimentPredictor()
    
    # Test examples
    test_texts = [
        "This product is amazing! Best purchase ever!",
        "Terrible quality. Complete waste of money.",
        "It's okay, nothing special.",
        "Absolutely love it! Highly recommend!",
        "Worst product I've ever bought. Do not buy!"
    ]
    
    print("🔮 TESTING PREDICTIONS")
    print("="*60)
    
    for text in test_texts:
        result = predictor.predict(text)
        print(f"\n📝 Text: {result['text']}")
        print(f"🎯 Sentiment: {result['sentiment']}")
        print(f"📊 Confidence: {result['confidence']:.2f}%")

if __name__ == "__main__":
    main()
