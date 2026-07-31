# Amazon Alexa Review Sentiment Analysis

An end-to-end Natural Language Processing (NLP) pipeline and interactive Streamlit web dashboard for sentiment classification of Amazon Alexa product reviews. The project cleans raw customer feedback, vectorizes text using TF-IDF, trains and evaluates classification models, and provides real-time inference via a production-grade UI.

<p align="center">
  <img src="assets/app_preview.png" width="820" alt="Streamlit Sentiment Analysis Dashboard Interface">
</p>

---

## Key Features

- **End-to-End NLP Architecture**: Complete workflow covering exploratory data analysis, data pre-processing, text cleaning, feature extraction, model comparison, evaluation, and web deployment.
- **Model Benchmarking**: Evaluates and compares Logistic Regression and Multinomial Naive Bayes using unigram and bigram TF-IDF features.
- **Unified Text Preprocessing**: Ensures zero train-test inference drift by sharing the exact `clean_text()` pipeline (`text_clean.py`) across model training and live dashboard predictions.
- **Interactive Streamlit Dashboard**: Includes dataset overview statistics, class distribution charts, word clouds, confusion matrices, and a live sentiment prediction tool with confidence scoring.

---

## Streamlit Application & Analytics Preview

| Dashboard Interface | Model Comparison Analytics |
|---|---|
| ![Streamlit Interface](assets/app_preview.png) | ![Model Comparison](assets/model_comparison.png) |

| Class Distribution & Ratings | Vocabulary Word Clouds |
|---|---|
| ![Class Distribution](assets/class_distribution.png) | ![Word Clouds](assets/wordclouds.png) |

| Confusion Matrices |
|---|
| ![Confusion Matrices](assets/confusion_matrices.png) |

---

## Model Evaluation Results

Empirical results obtained from training and evaluating supervised classifiers on the Amazon Alexa dataset (80/20 train/test split):

| Model Name | Accuracy | Precision | Recall | F1-Score | Status |
|---|---|---|---|---|---|
| **Multinomial Naive Bayes** | **92.22%** | **92.83%** | **92.22%** | **88.78%** | Selected for Production |
| **Logistic Regression** | 92.22% | 91.50% | 92.22% | 88.65% | Benchmarked |

*Note: Multinomial Naive Bayes was selected as the production model due to its higher precision and F1-score performance on unbalanced text classification.*

---

## Directory Structure

```
.
├── app.py                          # Main Streamlit web application
├── text_clean.py                   # Shared text cleaning & pre-processing module
├── requirements.txt                # Python package dependencies
├── README.md                       # Project documentation
├── .vscode/                        # IDE workspace configuration
│   └── settings.json
├── data/                           # Dataset directory
│   └── amazon_alexa_reviews.csv    # Source Amazon Alexa customer reviews
├── model/                          # Persisted model artifacts
│   ├── sentiment_model.pkl         # Trained classification model
│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
│   └── model_info.json             # Model metadata & evaluation metrics
├── assets/                         # Visualizations used in documentation & dashboard
│   ├── app_preview.png             # Streamlit dashboard interface preview
│   ├── class_distribution.png
│   ├── wordclouds.png
│   ├── confusion_matrices.png
│   └── model_comparison.png
├── notebooks/                      # Jupyter notebook analysis
│   └── week5_nlp.ipynb             # Model development & training notebook
└── venv/                           # Isolated Python virtual environment
```

---

## Dataset Overview

The dataset contains customer reviews and ratings for Amazon Alexa products.

- **Source**: Amazon Review Sentiment Analysis Dataset
- **Primary Schema**:
  - `rating`: 1–5 star rating provided by reviewer
  - `date`: Review timestamp
  - `variation`: Specific product model / color variation
  - `verified_reviews`: Raw customer review text
  - `feedback`: Binary target variable (`1` = positive, `0` = negative)

The preprocessing module maps `feedback` to explicit `positive` and `negative` text labels for model training and UI display.

---

## Model Training & Execution Pipeline

The core training workflow is contained in `notebooks/week5_nlp.ipynb`:

1. **Exploratory Data Analysis**: Inspects class balance, rating distributions, and text length metrics.
2. **Text Normalization**: Strips HTML tags, URLs, punctuation, numbers, and converts text to lowercase while filtering out standard English stop-words.
3. **Feature Extraction**: Constructs a TF-IDF matrix using 5,000 max features, sublinear TF scaling, and unigrams/bigrams `(1, 2)`.
4. **Data Splitting**: Stratified 80/20 train/test split to preserve class ratios.
5. **Supervised Learning**: Trains Logistic Regression and Multinomial Naive Bayes models.
6. **Evaluation & Serialization**: Computes Accuracy, Precision, Recall, and F1-score; generates confusion matrices; and saves the highest-performing model to `model/`.

---

## Streamlit Dashboard Architecture

The dashboard (`app.py`) provides an interactive interface broken down into three main sections:

- **Home**: Project summary, high-level dataset metrics, and workflow diagram.
- **Data Overview**: Displays class balance figures, interactive sample tables, vocabulary word clouds, and comparative confusion matrices.
- **Sentiment Predictor**: Allows users to test arbitrary text inputs in real-time, displaying predicted sentiment (`POSITIVE` / `NEGATIVE`) along with confidence percentage scores.

---

## Quickstart Guide

### 1. Environment Setup

Clone the repository and set up a Python virtual environment:

```bash
# Clone repository
git clone <your-repo-url>
cd <repo-folder>

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Model Training (Optional)

To re-run the notebook and regenerate trained models and visual assets:

```bash
# Run using Jupyter
jupyter nbconvert --to notebook --execute notebooks/week5_nlp.ipynb
```

### 3. Launch Dashboard

Start the Streamlit application:

```bash
streamlit run app.py
```

Access the dashboard at `http://localhost:8501`.

---

## Technical Specifications

- **Language**: Python 3.10+
- **Core Libraries**: pandas, numpy, scikit-learn, joblib
- **Visualization**: matplotlib, seaborn
- **Web Application**: Streamlit
- **Environment**: Virtual Environment (`venv`)

---

## Author

**Sadi Hasnat Khan**  
GitHub: [HasnatKhan010](https://github.com/HasnatKhan010) | LinkedIn: [hasnat-khan](https://linkedin.com/in/hasnat-khan-8706222b4)

---

## License

Created for educational purposes as part of the AI Application Development coursework.
