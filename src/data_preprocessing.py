import pandas as pd

# 1. Load original dataset
file_path = "data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

df = pd.read_csv(file_path)

# 2. Select required columns
df = df[["instruction", "category"]]

# 3. Rename columns
df.columns = ["text", "category"]

# 4. Convert text into lowercase
df["text"] = df["text"].str.lower()

# 5. Remove extra spaces
df["text"] = df["text"].str.strip()

# 6. Remove empty records
df = df.dropna(subset=["text", "category"])

# 7. Remove duplicate records
df = df.drop_duplicates()

# 8. Save processed dataset
output_path = "data/processed/customer_support_cleaned.csv"

df.to_csv(output_path, index=False)

# 9. Display results
print("Preprocessing completed!")

print("\nProcessed Dataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nCategory Distribution:")
print(df["category"].value_counts())

# Text length analysis

# Count words in each customer message
df["word_count"] = df["text"].apply(
    lambda x: len(x.split())
)

# Average message length
print("\nAverage Word Count:")
print(df["word_count"].mean())

# Minimum message length
print("\nMinimum Word Count:")
print(df["word_count"].min())

# Maximum message length
print("\nMaximum Word Count:")
print(df["word_count"].max())

# Shortest customer messages
print("\nShortest Messages:")
print(df.nsmallest(5, "word_count")["text"])

# Longest customer messages
print("\nLongest Messages:")
print(df.nlargest(5, "word_count")["text"])


# Check messages containing placeholders
print("\nMessages containing placeholders:")

placeholder_data = df[
    df["text"].str.contains(r"\{\{.*?\}\}", regex=True)
]

print(placeholder_data["text"].head(10))

# Count messages containing placeholders
print("\nTotal messages with placeholders:")
print(len(placeholder_data))


# Check messages containing special characters
print("\nMessages containing special characters:")

special_chars = df[
    df["text"].str.contains(r"[^a-zA-Z0-9\s]", regex=True)
]

print(special_chars["text"].head(10))

# Count special character records
print("\nTotal records with special characters:")
print(len(special_chars))


# Display shortest messages
print("\nMessages with only one word:")

print(
    df[df["text"].str.split().str.len() == 1]["text"].head(15)
)

# Count messages containing placeholders
placeholder_count = df["text"].str.contains(
    r"\{\{.*?\}\}",
    regex=True
).sum()

print("\nPlaceholder Records:", placeholder_count)


# Display placeholder examples
print("\nPlaceholder Examples:")

print(
    df[df["text"].str.contains(
        r"\{\{.*?\}\}",
        regex=True
    )]["text"].head(10).to_string(index=False)
)


# Display special character examples
print("\nSpecial Character Examples:")

print(
    special_chars["text"].head(15).to_string(index=False)
)

import re

# Count placeholder records
placeholder_count = df["text"].str.contains(
    r"\{\{.*?\}\}",
    regex=True
).sum()

# Remove placeholders temporarily for inspection
text_without_placeholders = df["text"].str.replace(
    r"\{\{.*?\}\}",
    "",
    regex=True
)

# Count remaining punctuation records
punctuation_count = text_without_placeholders.str.contains(
    r"[^a-zA-Z0-9\s]",
    regex=True
).sum()

print("\nPlaceholder Records:", placeholder_count)

print("\nRecords with punctuation (excluding placeholders):",
      punctuation_count)

import nltk

from nltk.tokenize import wordpunct_tokenize

# Sample customer message
text = "I need help with my payment!"

# Convert text into tokens
tokens = wordpunct_tokenize(text.lower())

print("Original Text:")
print(text)

print("\nTokens:")
print(tokens)

from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize

# Load English stopwords
stop_words = set(stopwords.words("english"))

# Preserve important negative words
important_words = {"not", "no", "nor", "never"}

stop_words = stop_words - important_words

# Sample customer message
text = "I do not want to cancel my payment!"

# Tokenization
tokens = wordpunct_tokenize(text.lower())

# Stopword removal
filtered_tokens = [
    word for word in tokens
    if word not in stop_words
]

print("Original Tokens:")
print(tokens)

print("\nAfter Stopword Removal:")
print(filtered_tokens)


import re

text = "I need help cancelling order {{order number}}!"

# Convert to lowercase
text = text.lower()

# Remove punctuation but preserve placeholder text
text = re.sub(r"[^\w\s{}]", "", text)

# Remove extra spaces
text = re.sub(r"\s+", " ", text).strip()

print("Cleaned Text:")
print(text)

import re
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize

# Load English stopwords
stop_words = set(stopwords.words("english"))

# Preserve negative words
important_words = {"not", "no", "nor", "never"}

stop_words = stop_words - important_words



import re
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize

stop_words = set(stopwords.words("english"))

# Preserve negative words
stop_words -= {"not", "no", "nor", "never"}


def clean_text(text):

    text = text.lower()

    # Extract placeholders
    placeholders = re.findall(r"\{\{.*?\}\}", text)

    # Replace placeholders with temporary markers
    for i, placeholder in enumerate(placeholders):
        text = text.replace(
            placeholder,
            f"placeholdermarker{i}end",
            1
        )

    # Tokenize
    tokens = wordpunct_tokenize(text)

    # Remove stopwords and punctuation
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
        and re.fullmatch(r"[a-z0-9]+", word)
    ]

    cleaned_text = " ".join(filtered_tokens)

    # Restore placeholders
    for i, placeholder in enumerate(placeholders):
        cleaned_text = cleaned_text.replace(
            f"placeholdermarker{i}end",
            placeholder
        )

    return cleaned_text


sample = "I do not want to cancel my order {{order number}}!"

print("Original Text:", sample)
print("Cleaned Text:", clean_text(sample))

# Load cleaned dataset
df = pd.read_csv("data/processed/customer_support_cleaned.csv")

# Apply text preprocessing
df["cleaned_text"] = df["text"].apply(clean_text)

# Display original and cleaned text
print("\nOriginal vs Cleaned Text:")

print(df[["text", "cleaned_text"]].head(10))

# Save final dataset
df.to_csv(
    "data/processed/customer_support_final.csv",
    index=False
)

print("\nFinal dataset saved successfully!")

print("Dataset Shape:", df.shape)



print(df.head())

print("\nColumn Names:")
print(df.columns)

print("\nDataset Shape:")
print(df.shape)