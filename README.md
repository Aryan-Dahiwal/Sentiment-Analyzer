# Sentiment Analyzer

A machine learning model that classifies movie reviews as positive or negative.

## How it works
Uses Naive Bayes classification — the same probability theory behind spam filters.
Given a movie review it has never seen before, it predicts whether the sentiment is positive or negative.

## Tech Stack
- Language: Python
- Libraries: scikit-learn, pandas
- Algorithm: Multinomial Naive Bayes
- Dataset: IMDB 50k Movie Reviews (Kaggle)

## Concepts Used
- Bayes Theorem (Probablity and Statistics)
- Bag of Words / CountVectorizer — converting text to numbers
- Train/test split — 80% training, 20% testing

## How to Run
pip install pandas scikit-learn
python sentiment.py

## What I will be Learning
- How Naive Bayes works mathematically, not just as a black box
- How to clean and preprocess real-world text data
- How machine learning models are trained and evaluated