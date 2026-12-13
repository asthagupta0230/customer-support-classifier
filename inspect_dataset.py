import pandas as pd

# Dataset file path
file_path = "data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

# Load dataset
df = pd.read_csv(file_path)

# Display first 5 rows
print("\nFirst 5 rows:")
print(df.head())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())


# Total unique categories
print("\nTotal Categories:")
print(df["category"].nunique())

# Category distribution
print("\nCategory Distribution:")
print(df["category"].value_counts())

# Total unique intents
print("\nTotal Intents:")
print(df["intent"].nunique())

# Intent distribution
print("\nTop 15 Intents:")
print(df["intent"].value_counts().head(15))

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())


import matplotlib.pyplot as plt
import seaborn as sns

# Count records in each category
category_counts = df["category"].value_counts()

# Create bar chart
plt.figure(figsize=(12, 6))

sns.barplot(
    x=category_counts.index,
    y=category_counts.values
)

plt.title("Customer Support Category Distribution")
plt.xlabel("Categories")
plt.ylabel("Number of Records")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()