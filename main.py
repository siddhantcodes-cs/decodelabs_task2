"""Project 2: Data Classification Using AI - Iris + KNN."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score

def train_and_evaluate():
    iris = load_iris()
    X, y = iris.data, iris.target

    print("=" * 62)
    print("       PROJECT 2: DATA CLASSIFICATION USING AI")
    print("=" * 62)
    print("\nDATASET INFORMATION")
    print(f"Dataset: Iris | Samples: {len(X)} | Features: {X.shape[1]}")
    print(f"Classes: {', '.join(iris.target_names)}")
    print("Features: sepal length, sepal width, petal length, petal width")
    print("\nFirst five records:")
    for row, label in zip(X[:5], y[:5]):
        print(f"{row} -> {iris.target_names[label]}")

    # 80% training data and 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print("\nDATA SPLIT")
    print(f"Training records: {len(X_train)} (80%)")
    print(f"Testing records : {len(X_test)} (20%)")

    # Scale features. Fit on training data only.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train KNN classifier with k=5
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nMODEL PERFORMANCE")
    print(f"Accuracy  : {accuracy_score(y_test, predictions) * 100:.2f}%")
    print(f"Precision : {precision_score(y_test, predictions, average='weighted'):.3f}")
    print(f"Recall    : {recall_score(y_test, predictions, average='weighted'):.3f}")
    print(f"F1-score  : {f1_score(y_test, predictions, average='weighted'):.3f}")
    print("\nCONFUSION MATRIX (rows=actual, columns=predicted)")
    print(confusion_matrix(y_test, predictions))
    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions, target_names=iris.target_names))
    return iris, scaler, model

def predict_new_flower(iris, scaler, model):
    print("\nTRY A NEW FLOWER PREDICTION")
    print("Enter sepal length, sepal width, petal length, petal width (cm).")
    print("Example: 5.1, 3.5, 1.4, 0.2")
    raw = input("Measurements (or press Enter to skip): ").strip()
    if not raw:
        print("Prediction skipped.")
        return
    try:
        values = [float(v.strip()) for v in raw.split(",")]
        if len(values) != 4:
            print("Please enter exactly four numbers.")
            return
        scaled = scaler.transform([values])
        result = model.predict(scaled)[0]
        print("Predicted flower:", iris.target_names[result].title())
        print("Class confidence estimates:")
        for name, probability in zip(iris.target_names, model.predict_proba(scaled)[0]):
            print(f"  {name.title():12s}: {probability * 100:.1f}%")
    except ValueError:
        print("Invalid input. Enter four numbers separated by commas.")

if __name__ == "__main__":
    iris_data, fitted_scaler, trained_model = train_and_evaluate()
    predict_new_flower(iris_data, fitted_scaler, trained_model)
    print("\nProject completed successfully.")
