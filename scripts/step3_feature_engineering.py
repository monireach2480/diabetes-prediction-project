import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned data
df = pd.read_csv('diabetes_data_clean.csv')

# Create a copy for processing
df_processed = df.copy()

# 1. ENCODE CATEGORICAL VARIABLES
print("=" * 60)
print("ENCODING CATEGORICAL VARIABLES")
print("=" * 60)

# Encode 'gender' (Binary: Female=0, Male=1)
le_gender = LabelEncoder()
df_processed['gender'] = le_gender.fit_transform(df_processed['gender'])
print("\nGender encoding:")
print(dict(zip(le_gender.classes_, le_gender.transform(le_gender.classes_))))

# Encode 'smoking_history' (Ordinal encoding based on risk level)
smoking_mapping = {
    'never': 0,
    'No Info': 1,
    'former': 2,
    'not current': 3,
    'ever': 4,
    'current': 5
}
df_processed['smoking_history'] = df_processed['smoking_history'].map(smoking_mapping)
print("\nSmoking history encoding:")
print(smoking_mapping)

# Check for any unmapped values
if df_processed['smoking_history'].isnull().any():
    print("\nWarning: Some smoking_history values couldn't be mapped!")
    print(df[df_processed['smoking_history'].isnull()]['smoking_history'].unique())

# 2. CORRELATION ANALYSIS
print("\n" + "=" * 60)
print("CORRELATION ANALYSIS")
print("=" * 60)

# Calculate correlation with target variable
correlation = df_processed.corr()['diabetes'].sort_values(ascending=False)
print("\nCorrelation with diabetes:")
print(correlation)

# Visualize correlation matrix
plt.figure(figsize=(12, 10))
sns.heatmap(df_processed.corr(), annot=True, cmap='coolwarm', center=0, 
            fmt='.2f', square=True, linewidths=1)
plt.title('Correlation Matrix', fontsize=16, pad=20)
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. FEATURE SELECTION
print("\n" + "=" * 60)
print("FEATURE SELECTION")
print("=" * 60)

# All features seem relevant based on domain knowledge
# Keep all features for now
features = ['gender', 'age', 'hypertension', 'heart_disease', 
            'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level']
target = 'diabetes'

X = df_processed[features]
y = df_processed[target]

print(f"\nSelected Features: {features}")
print(f"Target Variable: {target}")
print(f"\nFeature Matrix Shape: {X.shape}")
print(f"Target Vector Shape: {y.shape}")

# 4. FEATURE SCALING
print("\n" + "=" * 60)
print("FEATURE SCALING")
print("=" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

print("\nFeatures scaled using StandardScaler")
print("\nScaled features statistics:")
print(X_scaled_df.describe())

# Save processed data
df_final = X_scaled_df.copy()
df_final['diabetes'] = y.values
df_final.to_csv('diabetes_data_processed.csv', index=False)
print("\n✓ Processed data saved to 'diabetes_data_processed.csv'")

# Save the scaler for later use in prediction
import pickle
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved to 'scaler.pkl'")

# Save label encoders
with open('label_encoders.pkl', 'wb') as f:
    pickle.dump({
        'gender': le_gender,
        'smoking_mapping': smoking_mapping
    }, f)
print("✓ Label encoders saved to 'label_encoders.pkl'")

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE!")
print("=" * 60)