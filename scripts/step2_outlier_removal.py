import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Assuming df is already loaded
# Identify numerical columns
numerical_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']

# Function to detect outliers using IQR method
def detect_outliers_iqr(data, columns):
    outlier_indices = []
    for col in columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = data[(data[col] < lower_bound) | (data[col] > upper_bound)].index
        outlier_indices.extend(outliers)
        print(f"\n{col}:")
        print(f"  Q1: {Q1}, Q3: {Q3}, IQR: {IQR}")
        print(f"  Lower Bound: {lower_bound}, Upper Bound: {upper_bound}")
        print(f"  Number of outliers: {len(outliers)}")
    
    return list(set(outlier_indices))

# Visualize outliers before removal
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Boxplots Before Outlier Removal', fontsize=16)

for idx, col in enumerate(numerical_cols):
    row = idx // 2
    col_idx = idx % 2
    axes[row, col_idx].boxplot(df[col].dropna())
    axes[row, col_idx].set_title(col)
    axes[row, col_idx].set_ylabel('Value')

plt.tight_layout()
plt.savefig('outliers_before.png', dpi=300, bbox_inches='tight')
plt.show()

# Detect outliers
print("Detecting outliers using IQR method...")
outlier_indices = detect_outliers_iqr(df, numerical_cols)
print(f"\nTotal rows with outliers: {len(outlier_indices)}")
print(f"Dataset size before removal: {len(df)}")

# Remove outliers
df_clean = df.drop(outlier_indices)
print(f"Dataset size after removal: {len(df_clean)}")
print(f"Rows removed: {len(df) - len(df_clean)}")

# Visualize after removal
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Boxplots After Outlier Removal', fontsize=16)

for idx, col in enumerate(numerical_cols):
    row = idx // 2
    col_idx = idx % 2
    axes[row, col_idx].boxplot(df_clean[col].dropna())
    axes[row, col_idx].set_title(col)
    axes[row, col_idx].set_ylabel('Value')

plt.tight_layout()
plt.savefig('outliers_after.png', dpi=300, bbox_inches='tight')
plt.show()

# Save cleaned data
df_clean.to_csv('diabetes_data_clean.csv', index=False)
print("\nCleaned data saved to 'diabetes_data_clean.csv'")