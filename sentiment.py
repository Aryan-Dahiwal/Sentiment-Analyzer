import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
import re

# load up the dataset — 50k movie reviews, each labeled positive or negative
print("Loading dataset...")
df = pd.read_csv("IMDB Dataset.csv")
print(f"Dataset loaded. Total reviews: {len(df)}")

# clean each review — remove HTML junk, special characters, make everything lowercase
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)       # strip HTML tags like <br />
    text = re.sub(r'[^a-zA-Z\s]', '', text) # keep only letters and spaces
    text = text.lower()                      # "Good" and "good" should be the same word
    return text

print("\nCleaning reviews...")
df['review'] = df['review'].apply(clean_text)  # run clean_text on all 50k reviews
print("Done cleaning.")

# X is what we feed in (reviews), y is what we want to predict (positive/negative)
print("\nSplitting data...")
X = df['review']
y = df['sentiment']

# give 80% to train the model, keep 20% hidden to test how well it learned
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training reviews: {len(X_train)}")
print(f"Testing reviews: {len(X_test)}")

# turn words into numbers — model can't read words, only numbers
# stop_words='english' ignores useless words like "the", "is", "and"
# max_features=10000 means only track the 10000 most common words
print("\nConverting text to numbers...")
vectorizer = CountVectorizer(stop_words='english', max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)  # learn vocab from training data + convert
X_test_vec = vectorizer.transform(X_test)         # convert test data using same vocab
print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")


# Train the Naive Bayes model

print("\nTraining model...")
model = MultinomialNB()
model.fit(X_train_vec, y_train)
print("Model trained successfully.")


# Evaluate the model

print("\nEvaluating model...")
predictions = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Compare against a bigram model — does looking at word PAIRS (not just single words)
# fix cases like "didnt disappoint" being misread as negative?

print("\n--- Comparing unigram vs unigram+bigram model ---")
print("\nConverting text to numbers (with bigrams)...")
vectorizer_bigram = CountVectorizer(stop_words='english', max_features=30000, ngram_range=(1, 2))
X_train_vec_bigram = vectorizer_bigram.fit_transform(X_train)
X_test_vec_bigram = vectorizer_bigram.transform(X_test)
print(f"Vocabulary size (with bigrams): {len(vectorizer_bigram.vocabulary_)}")

print("\nTraining bigram model...")
model_bigram = MultinomialNB()
model_bigram.fit(X_train_vec_bigram, y_train)

predictions_bigram = model_bigram.predict(X_test_vec_bigram)
accuracy_bigram = accuracy_score(y_test, predictions_bigram)

print(f"\nUnigram-only accuracy:      {accuracy:.2%}")
print(f"Unigram+bigram accuracy:    {accuracy_bigram:.2%}")
print(f"Difference:                 {(accuracy_bigram - accuracy)*100:+.2f} percentage points")

print("\nClassification Report (unigram+bigram):")
print(classification_report(y_test, predictions_bigram))


# Save model + vectorizer so we don't have to retrain every time

print("\nSaving model and vectorizer...")
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("Saved: sentiment_model.pkl, vectorizer.pkl")


# Predict sentiment on a single piece of raw text

def predict_sentiment(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    confidence = max(probs)
    return prediction, confidence

# quick manual test
print("\nQuick test:")
sample = "This movie was absolutely fantastic, I loved every minute of it."
pred, conf = predict_sentiment(sample)
print(f"  Review: {sample}")
print(f"  Prediction: {pred} (confidence: {conf:.2%})")


# Inspect misclassified reviews to understand failure patterns

print("\nMisclassified examples (first 10):")
X_test_reset = X_test.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)
wrong_mask = predictions != y_test_reset.values
wrong_indices = [i for i, w in enumerate(wrong_mask) if w][:10]

for i in wrong_indices:
    print(f"\n  Actual: {y_test_reset[i]} | Predicted: {predictions[i]}")
    print(f"  Review (first 150 chars): {X_test_reset[i][:150]}")