# ===============================
# Deadlock Detection - Random Forest Training
# ===============================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Load the dataset
# -------------------------------
data = pd.read_csv("deadlock_detection_dataset_improved.csv")

# Separate features (X) and target (y)
X = data.drop("Deadlock", axis=1)
y = data["Deadlock"]

# -------------------------------
# Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Random Forest Classifier
# -------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# -------------------------------
# Evaluation
# -------------------------------
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {acc * 100:.2f}%\n")

print("🔍 Classification Report:")
print(classification_report(y_test, y_pred))

print("📊 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# -------------------------------
# Plot Confusion Matrix
# -------------------------------
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -------------------------------
# Feature Importance
# -------------------------------
importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False)[:10]

plt.figure(figsize=(8, 5))
sns.barplot(x=top_features, y=top_features.index, palette="coolwarm")
plt.title("Top 10 Important Features")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

print("\n🌟 Top 10 Features Influencing Deadlock Detection:")
print(top_features)


import pickle

# 'model' is your trained Random Forest
with open("deadlock_rf_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as 'deadlock_rf_model.pkl'")
