from sklearn.feature_extraction.text import TfidfVectorizer

# Sample customer messages
documents = [
    "payment failed during transaction",
    "payment successful",
    "order cancelled by customer",
    "customer wants payment refund"
]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert text into numerical features
tfidf_matrix = vectorizer.fit_transform(documents)

# Display vocabulary
print("Vocabulary:")
print(vectorizer.get_feature_names_out())

# Display TF-IDF matrix
print("\nTF-IDF Matrix:")
print(tfidf_matrix.toarray())

# Display matrix shape
print("\nMatrix Shape:")
print(tfidf_matrix.shape)