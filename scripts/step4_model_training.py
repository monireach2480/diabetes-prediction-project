import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load processed data
df = pd.read_csv('diabetes_data_processed.csv')

# Separate features and target
X = df.drop('diabetes', axis=1)
y = df['diabetes']

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("=" * 80)
print("DATASET SPLIT")
print("=" * 80)
print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")
print(f"\nClass distribution in training set:")
print(y_train.value_counts())
print(f"\nClass distribution in test set:")
print(y_test.value_counts())

# Define models to compare
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Support Vector Machine': SVC(kernel='rbf', random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB()
}

# Train and evaluate each model
results = []

print("\n" + "=" * 80)
print("TRAINING AND EVALUATING MODELS")
print("=" * 80)

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='binary')
    recall = recall_score(y_test, y_pred, average='binary')
    f1 = f1_score(y_test, y_pred, average='binary')
    
    # Store results
    results.append({
        'Model': name,
        'Accuracy': round(accuracy, 4),
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'F1-Score': round(f1, 4)
    })
    
    print(f"✓ {name} - Accuracy: {accuracy:.4f}, F1-Score: {f1:.4f}")

# Create results DataFrame
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('F1-Score', ascending=False).reset_index(drop=True)

print("\n" + "=" * 80)
print("MODEL COMPARISON TABLE (TASK 1)")
print("=" * 80)
print(results_df.to_string(index=False))

# Save results to CSV
results_df.to_csv('model_comparison_results.csv', index=False)
print("\n✓ Results saved to 'model_comparison_results.csv'")

# Display as formatted table
print("\n" + "=" * 80)
print("FORMATTED TABLE FOR SCREENSHOT")
print("=" * 80)
print(results_df.to_markdown(index=False))

# Select the best model (highest F1-score)
best_model_name = results_df.iloc[0]['Model']
best_model = models[best_model_name]

print("\n" + "=" * 80)
print(f"BEST MODEL: {best_model_name}")
print("=" * 80)
print(f"Accuracy: {results_df.iloc[0]['Accuracy']}")
print(f"Precision: {results_df.iloc[0]['Precision']}")
print(f"Recall: {results_df.iloc[0]['Recall']}")
print(f"F1-Score: {results_df.iloc[0]['F1-Score']}")

# Retrain best model on full data for deployment
print(f"\nRetraining {best_model_name} on full dataset for deployment...")
best_model.fit(X, y)

# Save the best model
with open('diabetes_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("✓ Best model saved to 'diabetes_model.pkl'")

# Display confusion matrix for best model
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
print("\nConfusion Matrix for Best Model:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=['No Diabetes', 'Diabetes']))

# Feature importance (if applicable)
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    print("\nFeature Importance:")
    print(feature_importance.to_string(index=False))

print("\n" + "=" * 80)
print("MODEL TRAINING COMPLETE!")
print("=" * 80)