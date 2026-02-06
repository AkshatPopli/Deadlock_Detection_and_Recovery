# ===============================
# Deadlock Detection - Model Testing
# ===============================

import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Load the trained Random Forest model
# -------------------------------
with open("deadlock_rf_model.pkl", "rb") as f:
    model = pickle.load(f)

print("✅ Model loaded successfully!")

# -------------------------------
# Load the dataset (to get test set)
# -------------------------------
data = pd.read_csv("deadlock_detection_dataset_improved.csv")

# Separate features and target
X = data.drop("Deadlock", axis=1)
y = data["Deadlock"]

# Split train/test same as before
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Evaluate on Test Set
# -------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Test Set Accuracy: {acc*100:.2f}%\n")
print("🔍 Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -------------------------------
# Predict on New System States
# -------------------------------
# Example new state
new_state = {
    "Alloc_P1_R1": 0, "Alloc_P1_R2": 0, "Alloc_P1_R3": 1, "Alloc_P1_R4": 0, "Alloc_P1_R5": 0,
    "Alloc_P2_R1": 0, "Alloc_P2_R2": 1, "Alloc_P2_R3": 0, "Alloc_P2_R4": 0, "Alloc_P2_R5": 1,
    "Alloc_P3_R1": 1, "Alloc_P3_R2": 0, "Alloc_P3_R3": 0, "Alloc_P3_R4": 1, "Alloc_P3_R5": 0,
    "Alloc_P4_R1": 0, "Alloc_P4_R2": 0, "Alloc_P4_R3": 1, "Alloc_P4_R4": 0, "Alloc_P4_R5": 0,
    "Alloc_P5_R1": 0, "Alloc_P5_R2": 1, "Alloc_P5_R3": 0, "Alloc_P5_R4": 0, "Alloc_P5_R5": 1,
    
    "Req_P1_R1": 0, "Req_P1_R2": 1, "Req_P1_R3": 0, "Req_P1_R4": 1, "Req_P1_R5": 0,
    "Req_P2_R1": 1, "Req_P2_R2": 0, "Req_P2_R3": 1, "Req_P2_R4": 0, "Req_P2_R5": 0,
    "Req_P3_R1": 0, "Req_P3_R2": 1, "Req_P3_R3": 1, "Req_P3_R4": 0, "Req_P3_R5": 0,
    "Req_P4_R1": 0, "Req_P4_R2": 0, "Req_P4_R3": 0, "Req_P4_R4": 1, "Req_P4_R5": 0,
    "Req_P5_R1": 1, "Req_P5_R2": 0, "Req_P5_R3": 0, "Req_P5_R4": 0, "Req_P5_R5": 1,
    
    "Avail_R1": 2, "Avail_R2": 2, "Avail_R3": 2, "Avail_R4": 2, "Avail_R5": 2


}

new_df = pd.DataFrame([new_state])

new_pred = model.predict(new_df)
print("\n🆕 Prediction for New State:", "Deadlock" if new_pred[0]==1 else "Safe")


