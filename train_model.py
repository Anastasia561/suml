from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Step 1 - Load dataset
iris = load_iris()
X = iris.data
y = iris.target

print(f"Number of samples: {X.shape[0]}")
print(f"Number of features: {X.shape[1]}")
print(f"Feature names: {iris.feature_names}")
print(f"Target/Class names: {iris.target_names}\n")

# Step 2 - Split train/test dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Step 3 - Model training
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Step 4 - Predictions
y_pred = model.predict(X_test)
print("Actual values (y_test):    ", y_test[:5])
print("Predicted values (y_pred): ", y_pred[:5])

# Step 5 - Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Step 6 - Save trained model
joblib.dump(model, "model.joblib")
print("Model successfully saved")

# Step 7 - Load and reuse the model
loaded_model = joblib.load("model.joblib")
loaded_y_pred = loaded_model.predict(X_test)

loaded_accuracy = accuracy_score(y_test, loaded_y_pred)
print(f"Loaded Model Accuracy: {loaded_accuracy:.4f}")
