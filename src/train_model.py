import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit


BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "customer_support_final.csv"
MODEL_DIR = BASE_DIR / "models"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from text_preprocessing import clean_text


df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["text", "category"]).copy()
df["cleaned_text"] = df["text"].apply(clean_text)
df = df.dropna(subset=["cleaned_text"])
df = df[df["cleaned_text"].str.strip() != ""]

df = df.drop_duplicates(subset=["cleaned_text", "category"])

conflicts = df.groupby("cleaned_text")["category"].nunique()
if (conflicts > 1).any():
    raise ValueError("The dataset contains messages assigned to multiple categories.")

X = df["cleaned_text"]
y = df["category"]
groups = df["cleaned_text"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(classification_report(y_test, y_pred))

MODEL_DIR.mkdir(parents=True, exist_ok=True)

with (MODEL_DIR / "tfidf_vectorizer.pkl").open("wb") as file:
    pickle.dump(tfidf, file)

with (MODEL_DIR / "logistic_regression_model.pkl").open("wb") as file:
    pickle.dump(model, file)

threshold_path = MODEL_DIR / "unknown_intent_threshold.pkl"
threshold = 0.35
if threshold_path.exists():
    with threshold_path.open("rb") as file:
        threshold = float(pickle.load(file))

bundle = {
    "vectorizer": tfidf,
    "model": model,
    "unknown_threshold": threshold,
}
with (MODEL_DIR / "classifier_bundle.pkl").open("wb") as file:
    pickle.dump(bundle, file)

print("Saved TF-IDF vectorizer and Logistic Regression model with pickle.")
