import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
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

print("\nConverting text to numbers...")
vectorizer = CountVectorizer(stop_words='english', max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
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