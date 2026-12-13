import pickle
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
MODEL_DIR = BASE_DIR / "models"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from text_preprocessing import clean_text


st.set_page_config(
    page_title="Customer support classifier",
    page_icon=":material/support_agent:",
    layout="wide",
)


@st.cache_resource
def load_classifier():
    bundle_path = MODEL_DIR / "classifier_bundle.pkl"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"
    model_path = MODEL_DIR / "logistic_regression_model.pkl"
    threshold_path = MODEL_DIR / "unknown_intent_threshold.pkl"

    if bundle_path.exists():
        with bundle_path.open("rb") as file:
            return pickle.load(file)

    with vectorizer_path.open("rb") as file:
        vectorizer = pickle.load(file)
    with model_path.open("rb") as file:
        model = pickle.load(file)

    threshold = 0.35
    if threshold_path.exists():
        with threshold_path.open("rb") as file:
            threshold = float(pickle.load(file))

    return {
        "vectorizer": vectorizer,
        "model": model,
        "unknown_threshold": threshold,
    }


def predict(message, classifier):
    cleaned_message = clean_text(message)
    if not cleaned_message:
        return None, 0.0, cleaned_message, {}

    vectorizer = classifier["vectorizer"]
    model = classifier["model"]
    features = vectorizer.transform([cleaned_message])
    probabilities = model.predict_proba(features)[0]
    categories = model.classes_
    top_indices = probabilities.argsort()[::-1][:3]

    top_predictions = {
        str(categories[index]): float(probabilities[index])
        for index in top_indices
    }
    best_index = top_indices[0]
    confidence = float(probabilities[best_index])
    threshold = float(classifier["unknown_threshold"])
    predicted_category = (
        "UNKNOWN"
        if confidence < threshold
        else str(categories[best_index])
    )
    return predicted_category, confidence, cleaned_message, top_predictions


st.title("Customer support classifier")
st.caption("Classify a customer message or identify an out-of-domain request.")

classifier = load_classifier()

with st.container(border=True):
    message = st.text_area(
        "Customer message",
        placeholder="Example: I want to cancel my order",
        height=120,
        key="customer_message",
    )
    classify_button = st.button(
        "Classify message",
        icon=":material/send:",
        type="primary",
        key="classify_button",
    )

if classify_button:
    if not message or not message.strip():
        st.error("Enter a customer message before classifying.")
    else:
        category, confidence, cleaned_message, top_predictions = predict(
            message,
            classifier,
        )

        if category is None:
            st.error("The message is empty after text preprocessing.")
        elif category == "UNKNOWN":
            st.warning("Unknown intent", icon=":material/help:")
        else:
            st.success(category, icon=":material/check_circle:")

        if category is not None:
            left, right = st.columns([1, 2])
            with left:
                st.metric(
                    "Confidence",
                    f"{confidence * 100:.1f}%",
                    border=True,
                )
            with right:
                st.subheader("Top predictions")
                prediction_df = pd.DataFrame(
                    [
                        {
                            "Category": name,
                            "Confidence": f"{score * 100:.1f}%",
                        }
                        for name, score in top_predictions.items()
                    ]
                )
                st.dataframe(
                    prediction_df,
                    hide_index=True,
                    alt="Top three predicted customer-support categories",
                )

            with st.expander("Preprocessed text"):
                st.code(cleaned_message or "(empty)")
