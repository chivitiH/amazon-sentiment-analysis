# 🛒 Amazon Fine Food Reviews - Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-92.71%25-success)

NLP project classifying Amazon food reviews as positive or negative using machine learning.

---

## 🎯 Project Overview

**Business Problem:** Help businesses automatically analyze customer feedback at scale to understand sentiment trends and improve products.

**Solution:** Binary sentiment classifier using TF-IDF features and Logistic Regression, achieving **92.71% accuracy** on 364k reviews.

---

## 📊 Dataset

- **Source:** [Kaggle - Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
- **Size:** 568k reviews → 364k after cleaning
- **Distribution:** 84% Positive / 16% Negative
- **Features:** Review text, scores (1-5 stars), timestamps

---

## 🛠️ Tech Stack

**NLP & ML:**
- `scikit-learn` - TF-IDF vectorization, Logistic Regression
- `NLTK` - Text preprocessing, tokenization, lemmatization
- `pandas` / `numpy` - Data manipulation

**Visualization:**
- `matplotlib` / `seaborn` - Performance plots

**Deployment:**
- `Streamlit` - Interactive web application
- `joblib` - Model serialization

---

## 🚀 Installation & Usage

### 1. Clone & Setup
```bash
git clone <your-repo>
cd amazon-sentiment-analysis
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Data
Download [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and place `Reviews.csv` in `data/raw/`

### 3. Run Pipeline
```bash
# Preprocess data
python src/data/preprocess.py

# Train model
python src/models/train.py

# Test predictions
python src/models/predict.py
```

### 4. Launch Web App
```bash
streamlit run src/api/app.py
```
Visit http://localhost:8501

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | **92.71%** |
| **Positive Precision** | 94% |
| **Negative Precision** | 84% |
| **F1-Score (weighted)** | 0.92 |

### Confusion Matrix
![Confusion Matrix](outputs/reports/confusion_matrix.png)

**Key Insights:**
- Excellent performance on positive reviews (98% recall)
- Good performance on negative reviews (66% recall - class imbalance)
- Model confidently predicts clear sentiments (>99% confidence)

---

## 🧪 Example Predictions
```python
from src.models.predict import SentimentPredictor

predictor = SentimentPredictor()

# Positive example
predictor.predict("This coffee is amazing! Best I've ever had!")
# → Sentiment: Positive 😊 | Confidence: 99.98%

# Negative example  
predictor.predict("Terrible quality. Complete waste of money.")
# → Sentiment: Negative 😞 | Confidence: 99.98%
```

---

## 📁 Project Structure
```
amazon-sentiment-analysis/
├── data/
│   ├── raw/              # Original dataset
│   └── processed/        # Cleaned data
├── models/               # Trained models (.joblib)
├── outputs/
│   ├── logs/
│   └── reports/          # Confusion matrix, metrics
├── src/
│   ├── data/
│   │   ├── preprocess.py    # Data cleaning pipeline
│   │   └── download_data.py
│   ├── models/
│   │   ├── train.py         # Model training
│   │   ├── predict.py       # Inference
│   │   └── evaluate.py
│   ├── api/
│   │   └── app.py           # Streamlit application
│   └── utils/
│       ├── text_processing.py   # NLP utilities
│       └── visualization.py
├── tests/                # Unit tests
├── config.yaml           # Configuration
├── requirements.txt
└── README.md
```

---

## 🔬 Methodology

### 1. Data Preprocessing
- Binary labels: Score ≥4 = Positive, Score ≤2 = Negative
- Text cleaning: lowercase, remove special chars, URLs, HTML
- Stopword removal & lemmatization (NLTK)
- Removed duplicates & short reviews (<3 words)

### 2. Feature Engineering
- **TF-IDF Vectorization** (5000 features)
- N-grams: unigrams + bigrams
- Min document frequency: 2
- Max document frequency: 95%

### 3. Model Selection
- Baseline: Logistic Regression
- Hyperparameters: max_iter=1000, class_weight balanced
- Train/Test split: 80/20, stratified

### 4. Evaluation
- Cross-validation on training set
- Metrics: Accuracy, Precision, Recall, F1-Score
- Confusion matrix visualization

---

## 🎓 Key Learnings

**Technical:**
- Handling imbalanced datasets (84/16 split)
- TF-IDF effectively captures sentiment keywords
- Logistic Regression performs excellently on text data (92.7% accuracy)
- Text preprocessing critical for performance

**Business:**
- Automated sentiment analysis enables real-time feedback monitoring
- Can scale to millions of reviews vs manual reading
- High precision on positive reviews (94%) helps identify satisfied customers

---

## 🚧 Future Improvements

- [ ] Add LSTM/BERT for improved context understanding
- [ ] Multi-class classification (1-5 stars)
- [ ] REST API with FastAPI
- [ ] Docker containerization
- [ ] Deploy to cloud (Hugging Face Spaces)
- [ ] A/B testing framework

---

- Dataset: [Kaggle - Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
- Inspiration: Real-world e-commerce sentiment analysis needs
