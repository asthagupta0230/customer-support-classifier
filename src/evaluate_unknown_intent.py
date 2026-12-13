import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "customer_support_final.csv"
UNKNOWN_PATH = BASE_DIR / "data" / "processed" / "unknown_intent_samples.csv"
MODEL_DIR = BASE_DIR / "models"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from text_preprocessing import clean_text


df = pd.read_csv(DATA_PATH)
unknown_df = pd.read_csv(UNKNOWN_PATH)

df = df.dropna(subset=["text", "category"]).copy()
df["cleaned_text"] = df["text"].apply(clean_text)
df = df[df["cleaned_text"].str.strip() != ""]
df = df.drop_duplicates(subset=["cleaned_text", "category"])

X = df["cleaned_text"]
y = df["category"]
groups = df["cleaned_text"]

known_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)
train_val_idx, test_idx = next(known_split.split(X, y, groups=groups))

X_train_val = X.iloc[train_val_idx]
y_train_val = y.iloc[train_val_idx]
groups_train_val = groups.iloc[train_val_idx]

validation_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.1875,
    random_state=42,
)
train_idx, val_idx = next(
    validation_split.split(
        X_train_val,
        y_train_val,
        groups=groups_train_val,
    )
)

X_train = X_train_val.iloc[train_idx]
y_train = y_train_val.iloc[train_idx]
X_val = X_train_val.iloc[val_idx]
y_val = y_train_val.iloc[val_idx]
X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

unknown_texts = unknown_df["text"].dropna().apply(clean_text)
unknown_texts = unknown_texts[unknown_texts.str.strip() != ""]
unknown_val, unknown_test = train_test_split(
    unknown_texts,
    test_size=0.30,
    random_state=42,
)

tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)
unknown_val_tfidf = tfidf.transform(unknown_val)
unknown_test_tfidf = tfidf.transform(unknown_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

known_val_max = model.predict_proba(X_val_tfidf).max(axis=1)
unknown_val_max = model.predict_proba(unknown_val_tfidf).max(axis=1)

best_threshold = 0.35
best_score = -1.0
for threshold in np.arange(0.10, 0.96, 0.01):
    known_acceptance = (known_val_max >= threshold).mean()
    unknown_rejection = (unknown_val_max < threshold).mean()
    balanced_score = (known_acceptance + unknown_rejection) / 2
    if balanced_score > best_score:
        best_score = float(balanced_score)
        best_threshold = float(threshold)

known_test_max = model.predict_proba(X_test_tfidf).max(axis=1)
unknown_test_max = model.predict_proba(unknown_test_tfidf).max(axis=1)
known_acceptance = float((known_test_max >= best_threshold).mean())
unknown_rejection = float((unknown_test_max < best_threshold).mean())
test_balanced_accuracy = (known_acceptance + unknown_rejection) / 2

accepted = known_test_max >= best_threshold
accepted_accuracy = None
if accepted.any():
    predictions = model.predict(X_test_tfidf)
    accepted_accuracy = float(
        np.mean(predictions[accepted] == y_test.to_numpy()[accepted])
    )

MODEL_DIR.mkdir(parents=True, exist_ok=True)

with (MODEL_DIR / "tfidf_vectorizer.pkl").open("wb") as file:
    pickle.dump(tfidf, file)
with (MODEL_DIR / "logistic_regression_model.pkl").open("wb") as file:
    pickle.dump(model, file)
with (MODEL_DIR / "unknown_intent_threshold.pkl").open("wb") as file:
    pickle.dump(best_threshold, file)
with (MODEL_DIR / "classifier_bundle.pkl").open("wb") as file:
    pickle.dump(
        {
            "vectorizer": tfidf,
            "model": model,
            "unknown_threshold": best_threshold,
        },
        file,
    )

print(f"Selected threshold: {best_threshold:.2f}")
print(f"Validation balanced accuracy: {best_score * 100:.2f}%")
print(f"Known intent acceptance: {known_acceptance * 100:.2f}%")
print(f"Unknown intent rejection: {unknown_rejection * 100:.2f}%")
print(f"Test balanced accuracy: {test_balanced_accuracy * 100:.2f}%")
if accepted_accuracy is not None:
    print(f"Accepted known-message accuracy: {accepted_accuracy * 100:.2f}%")
