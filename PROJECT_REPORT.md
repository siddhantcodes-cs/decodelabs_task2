# PROJECT REPORT
## Project 2: Data Classification Using AI

**Dataset:** Iris  
**Learning type:** Supervised learning  
**Algorithm:** K-Nearest Neighbors (KNN)

## 1. Aim
To build a basic classification model using a small dataset and use it to predict the class of a flower.

## 2. Introduction
Classification is a supervised-learning task. A model learns from examples that already have labels and then predicts labels for new data. This project uses the Iris dataset, which contains 150 flower samples from three classes: Setosa, Versicolor and Virginica.

## 3. Dataset features
Each sample has four measurements:
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

## 4. Objectives
- Load and understand a dataset.
- Split data into training and testing sets.
- Scale the numerical features.
- Apply a classification algorithm.
- Evaluate the trained model.

## 5. Tools
Python, scikit-learn and Visual Studio Code.

## 6. Methodology
**Step 1 — Load data:** Load the Iris dataset from scikit-learn. It contains 150 samples, four input features and three classes.

**Step 2 — Split data:** Use 80% of the data for training and 20% for testing. Stratified splitting keeps class proportions similar.

**Step 3 — Feature scaling:** StandardScaler puts the measurements on a comparable scale. It is fitted only on training data and then applied to testing data.

**Step 4 — Train model:** KNN with k=5 is trained. It checks the five nearest training examples and predicts the class receiving the majority vote.

**Step 5 — Evaluate:** Test predictions are measured with accuracy, precision, recall, F1-score, confusion matrix and a classification report.

## 7. Evaluation terms
- **Accuracy:** percentage of predictions that are correct.
- **Precision:** how many predictions for a class were correct.
- **Recall:** how many actual examples of a class were correctly found.
- **F1-score:** combined measure of precision and recall.
- **Confusion matrix:** table comparing actual classes with predicted classes.

## 8. Output
The program displays dataset information, training/testing counts, evaluation scores, confusion matrix and classification report. It also allows optional prediction for a new flower. Exact scores are generated when the program runs.

## 9. Conclusion
This project demonstrates the basic supervised-learning pipeline: loading data, understanding features, splitting data, scaling, training a KNN model and evaluating its predictions.

## 10. Future scope
- Compare KNN with Decision Tree and Support Vector Machine.
- Try different values of k.
- Add graphs for the dataset and confusion matrix.
- Test with more real-world flower measurements.
