# TruthLens - Fake News Detector

A machine learning web app that detects whether a news article is real or fake.

## Demo
Run locally and open `http://127.0.0.1:5000` in your browser.

## How it works
1. User pastes a news article
2. Text is cleaned and vectorized using TF-IDF
3. Passive Aggressive Classifier predicts Real or Fake
4. Confidence score is displayed

## Model Performance
- Accuracy: 99.65%
- Trained on 44,898 news articles
- Dataset: Fake and Real News Dataset (Kaggle)

## Tech Stack
- Python
- Flask
- scikit-learn
- NLTK
- HTML / CSS

## Setup
```bash
pip install -r requirements.txt
python app.py
```

## Project Structure
fake-news-detector/

├── app.py
├── templates/index.html
├── static/style.css
└── requirements.txt


## Note
Model files (`model.pkl`, `vectorizer.pkl`) are not included in this repo due to size. Train the model using the Jupyter notebook in the `notebook/` folder.
