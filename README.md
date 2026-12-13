# Customer Support Classifier

A Streamlit application that uses TF-IDF and Logistic Regression to classify customer-support messages and reject out-of-domain requests as `UNKNOWN`.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train and evaluate

Run preprocessing first when the raw dataset changes:

```powershell
python src\data_preprocessing.py
python src\train_model.py
python src\evaluate_unknown_intent.py
```

The training and evaluation scripts save the Pickle artifacts under `models/`.

## Run the Streamlit app

```powershell
streamlit run streamlit_app.py
```

Open the URL displayed by Streamlit, enter a customer message, and select **Classify message**.
