import pickle
from pathlib import Path

from text_preprocessing import clean_text


# ==========================================
# 1. DEFINE MODEL PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "logistic_regression_model.pkl"

VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"


# ==========================================
# 2. LOAD TRAINED MODEL AND VECTORIZER
# ==========================================

def load_model():

    try:

        with open(VECTORIZER_PATH, "rb") as file:
            tfidf = pickle.load(file)

        with open(MODEL_PATH, "rb") as file:
            model = pickle.load(file)

        print("\nModel loaded successfully!")
        print("TF-IDF Vectorizer loaded successfully!")

        return tfidf, model

    except FileNotFoundError as error:

        print(f"\nFile not found: {error}")
        raise

    except Exception as error:

        print(f"\nError loading model: {error}")
        raise


# ==========================================
# 3. PREDICTION FUNCTION
# ==========================================

def predict_category(message, tfidf, model, unknown_threshold=None):

    # Validate original message
    if not message or not message.strip():

        print("Please enter a valid message.")
        return None

    # Apply text preprocessing
    cleaned_message = clean_text(message)

    # Validate cleaned message
    if not cleaned_message or not cleaned_message.strip():

        print("Message is empty after preprocessing.")
        return None

    print("\nCleaned Message:", cleaned_message)

    # Convert cleaned text into TF-IDF features
    message_tfidf = tfidf.transform([cleaned_message])

    # Get prediction probabilities
    probabilities = model.predict_proba(message_tfidf)[0]

    # Get category names
    categories = model.classes_

    # Find top 3 predictions
    top_indices = probabilities.argsort()[::-1][:3]

    # Display top predictions
    print("\nTop 3 Predictions")
    print("-------------------------")

    for index in top_indices:

        category = categories[index]

        confidence = probabilities[index] * 100

        print(f"{category}: {confidence:.2f}%")

    # Get best prediction
    best_index = top_indices[0]

    predicted_category = categories[best_index]

    confidence_score = probabilities[best_index] * 100

    if unknown_threshold is not None and confidence_score / 100.0 < unknown_threshold:
        return "UNKNOWN", confidence_score

    return predicted_category, confidence_score


# ==========================================
# 4. INTERACTIVE PREDICTION
# ==========================================

def interactive_prediction(tfidf, model):

    print("\n==========================================")
    print("     CUSTOMER SUPPORT TICKET CLASSIFIER")
    print("==========================================")

    print("\nEnter your customer message.")

    print("Type 'exit' to stop.")

    while True:

        try:

            message = input("\nEnter message: ")

        except (EOFError, KeyboardInterrupt):

            print("\n\nProgram terminated.")
            break

        # Exit condition
        if message.strip().lower() == "exit":

            print("\nThank you for using the classifier!")
            break

        # Generate prediction
        result = predict_category(message, tfidf, model)

        if result is None:
            continue

        category, confidence = result

        # Display final result
        print("\n========== PREDICTION RESULT ==========")

        print("Customer Message:", message)

        print("Predicted Category:", category)

        print(f"Confidence Score: {confidence:.2f}%")

        print("======================================")


# ==========================================
# 5. TEST PREDEFINED CUSTOMER MESSAGES
# ==========================================

def test_predictions(tfidf, model):

    test_messages = [

        "I want to create a new account",

        "I want to cancel my order",

        "I want to speak with customer support",

        "What delivery methods are available?",

        "I want to file a complaint",

        "Please send me my invoice",

        "What payment methods do you accept?",

        "I need a refund",

        "I want to update my shipping address",

        "Where is my package?",

        "I want to unsubscribe from your newsletter"

    ]

    print("\n==========================================")
    print("       TESTING CUSTOMER INTENTS")
    print("==========================================")

    for message in test_messages:

        print("\nOriginal Message:", message)

        result = predict_category(message, tfidf, model)

        if result is None:
            continue

        category, confidence = result

        print("\nPredicted Category:", category)

        print(f"Confidence Score: {confidence:.2f}%")

        print("------------------------------------------")


# ==========================================
# 6. MAIN FUNCTION
# ==========================================

def main():

    # Load saved model and vectorizer
    tfidf, model = load_model()

    # Test predefined messages first
    test_predictions(tfidf, model)

    # Start interactive prediction
    interactive_prediction(tfidf, model)


# ==========================================
# 7. PROGRAM EXECUTION
# ==========================================

if __name__ == "__main__":

    main()