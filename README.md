# Stroke Prediction

A machine learning project that predicts the likelihood of stroke from patient demographic and health records using scikit-learn pipelines and tree-based models.

## Project Structure

- `healthcare-dataset-stroke-data.csv` — Dataset with 5,110 records and 12 columns.
- `stroke_prediction_model.ipynb` — Jupyter notebook covering data exploration, preprocessing, model training, evaluation, and model export.
- `stroke_prediction_model.joblib` — Trained `LogisticRegression` scikit-learn `Pipeline` saved with `joblib`.

## Dataset & Features

- **Target:** `stroke` (`0` = no stroke, `1` = stroke)
- **Dropped:** `id`
- **Numerical features:** `age`, `avg_glucose_level`, `bmi`, `hypertension`, `heart_disease`
- **Categorical features:** `gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`

## Preprocessing Pipeline

Data is split with an 80/20 stratified train-test split (`random_state=42`). Preprocessing is handled by a `ColumnTransformer`:

- **Numerical pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder()`

## Model Comparison

Four models were trained and evaluated on the stratified test split:

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`class_weight="balanced"`) | 0.7456 | 0.1379 | **0.8000** | **0.2353** |
| **Decision Tree** (`class_weight="balanced"`) | 0.9286 | 0.1515 | 0.1000 | 0.1205 |
| **Random Forest** (`n_estimators=200`, `class_weight="balanced"`) | 0.9501 | 0.0000 | 0.0000 | 0.0000 |
| **XGBoost** (`n_estimators=100`, `max_depth=3`, `learning_rate=0.1`) | 0.9511 | 0.0000 | 0.0000 | 0.0000 |

Because the dataset is imbalanced and identifying positive stroke cases (high recall) is critical, the **Logistic Regression** pipeline was selected and exported to `stroke_prediction_model.joblib`.

## Usage

Load the saved pipeline with `joblib` to run predictions on new patient data matching the training feature columns:

```python
import joblib
import pandas as pd

model = joblib.load("stroke_prediction_model.joblib")

sample = pd.DataFrame([{
    "gender": "Male",
    "age": 67,
    "hypertension": 0,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.69,
    "bmi": 36.6,
    "smoking_status": "formerly smoked"
}])

prediction = model.predict(sample)
print("Stroke prediction:", prediction[0])
```
