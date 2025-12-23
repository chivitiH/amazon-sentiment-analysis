"""Streamlit app for sentiment analysis"""
import streamlit as st
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from models.predict import SentimentPredictor

# Page config
st.set_page_config(
    page_title="Amazon Sentiment Analysis",
    page_icon="🛒",
    layout="centered"
)

# Load model (cache for performance)
@st.cache_resource
def load_model():
    return SentimentPredictor()

def main():
    st.title("🛒 Amazon Review Sentiment Analysis")
    st.markdown("### Analyze the sentiment of product reviews")
    st.markdown("---")
    
    # Load predictor
    predictor = load_model()
    
    # Input
    review_text = st.text_area(
        "📝 Enter a product review:",
        placeholder="Example: This coffee is amazing! Best I've ever tasted.",
        height=150
    )
    
    # Predict button
    if st.button("🔮 Analyze Sentiment", type="primary", use_container_width=True):
        if review_text.strip():
            with st.spinner("Analyzing..."):
                result = predictor.predict(review_text)
            
            # Display result
            st.markdown("---")
            st.subheader("📊 Results:")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Sentiment", result['sentiment'])
            
            with col2:
                st.metric("Confidence", f"{result['confidence']:.1f}%")
            
            # Visual feedback
            if result['label'] == 1:
                st.success("✅ Positive review detected!")
            else:
                st.error("❌ Negative review detected!")
            
            # Confidence bar
            st.progress(result['confidence'] / 100)
            
        else:
            st.warning("⚠️ Please enter some text to analyze.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Model Info:**
    - Algorithm: Logistic Regression with TF-IDF
    - Accuracy: 92.71%
    - Training data: 364k Amazon food reviews
    """)

if __name__ == "__main__":
    main()
