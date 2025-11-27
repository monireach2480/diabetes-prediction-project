import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load the dataset
df = pd.read_csv('../data/diabetes_data.csv')



# Display basic information
print("Dataset Shape:", df.shape)
print("\nFirst few rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nStatistical Summary:")
print(df.describe())

# Check for duplicates
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# Remove duplicates if any
df = df.drop_duplicates()

# Check unique values in categorical columns
print("\nUnique values in 'gender':", df['gender'].unique())
print("Unique values in 'smoking_history':", df['smoking_history'].unique())
print("Unique values in 'diabetes':", df['diabetes'].unique())

# Check class distribution
print("\nDiabetes Distribution:")
print(df['diabetes'].value_counts())
print("\nDiabetes Distribution (%):")
print(df['diabetes'].value_counts(normalize=True) * 100)