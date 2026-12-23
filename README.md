# Project 2: Data Classification Using AI

This project builds a supervised machine-learning classifier using the Iris dataset.

## What it does
1. Loads the Iris dataset (150 samples, 3 flower classes, 4 features).
2. Displays basic dataset information.
3. Splits the data into 80% training and 20% testing sets.
4. Scales features using `StandardScaler`.
5. Trains a K-Nearest Neighbors (KNN) classifier with `k=5`.
6. Evaluates the model using accuracy, precision, recall, F1-score, confusion matrix and classification report.
7. Optionally predicts a new flower from four measurements.

## Run in VS Code on Windows
1. Extract this ZIP file.
2. Open the `AI_Data_Classification_Project` folder in VS Code.
3. Select **Terminal → New Terminal**.
4. Install the required package:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Run:

   ```powershell
   python main.py
   ```

6. At the prompt, enter four comma-separated measurements, for example `5.1, 3.5, 1.4, 0.2`, or press Enter to skip.

## Run tests
```powershell
python -m unittest test_project.py
```

## Files
- `main.py` — main classification program
- `requirements.txt` — required Python library
- `test_project.py` — automated tests
- `PROJECT_REPORT.md` — project report

The Iris dataset is built into scikit-learn, so no separate CSV file is needed.
