
# PROJECT 2: DATA CLASSIFICATION USING AI
# DecodeLabs - Artificial Intelligence


# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
    ConfusionMatrixDisplay
)

# Step 2: Load the Iris Dataset


iris = load_iris()

X = iris.data
y = iris.target

# Create a DataFrame for better understanding
df = pd.DataFrame(
    X,
    columns=iris.feature_names
)

df["target"] = y

print("=" * 60)
print("DATA CLASSIFICATION USING AI")
print("=" * 60)

print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nDataset Information:")
print("Number of Samples:", X.shape[0])
print("Number of Features:", X.shape[1])
print("Number of Classes:", len(iris.target_names))
print("Classes:", iris.target_names)


# Step 3: Split Dataset into Training and Testing Sets
# 80% Training / 20% Testing


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    shuffle=True,
    stratify=y
)

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)

print("Training Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])



# Step 4: Feature Scaling
# StandardScaler: Mean = 0, Variance = 1


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed successfully.")



# Step 5: Create K-Nearest Neighbors Model
# K = 5


model = KNeighborsClassifier(n_neighbors=5)

print("\nKNN Model Created")
print("Number of Neighbors (K): 5")


# Step 6: Train the Model

model.fit(X_train_scaled, y_train)

print("Model training completed successfully.")


# Step 7: Make Predictions

predictions = model.predict(X_test_scaled)

print("Prediction completed successfully.")



# Step 8: Calculate Accuracy

accuracy = accuracy_score(y_test, predictions)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy: {accuracy:.4f}")
print(f"Accuracy Percentage: {accuracy * 100:.2f}%")


# Step 9: Calculate F1 Score


f1 = f1_score(
    y_test,
    predictions,
    average="weighted"
)

print(f"Weighted F1 Score: {f1:.4f}")


# Step 10: Classification Report

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    )
)


# Step 11: Confusion Matrix


cm = confusion_matrix(
    y_test,
    predictions
)

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)


# Step 12: Display Confusion Matrix


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

display.plot()

plt.title("KNN Confusion Matrix - Iris Dataset")
plt.tight_layout()
plt.show()



# PROJECT COMPLETED

print("\n" + "=" * 60)
print("PROJECT 2 COMPLETED SUCCESSFULLY!")
print("=" * 60)