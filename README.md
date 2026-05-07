# House Price Prediction using the Ames Housing Dataset

This is a complete end-to-end regression machine learning project that predicts house sale prices using the Ames Housing Dataset from Kaggle.

The project is structured like a real-world data science portfolio project, with separate modules for data loading, exploratory data analysis, preprocessing, feature engineering, model training, tuning, evaluation, feature importance, and final Kaggle submission generation.

## Project Goal

Predict `SalePrice`, the final sale price of a house, using features such as:

- Square footage
- Number of rooms
- Neighborhood
- Year built
- Garage size
- Bathrooms
- Overall quality
- Lot area
- Basement area
- Porch area

Because `SalePrice` is a continuous numeric value, this is a regression problem.

## Project Structure

```text
house-price-prediction-ames/
|-- README.md
|-- requirements.txt
|-- run_project.py
|-- submission.csv                  # Created after running the project
|-- data/
|   |-- raw/
|   |   |-- README.md
|   |   |-- train.csv               # Add from Kaggle
|   |   |-- test.csv                # Add from Kaggle
|   |-- processed/
|       |-- cleaned_train.csv       # Created after running the project
|-- models/
|   |-- best_house_price_model.joblib
|-- notebooks/
|   |-- 01_house_price_prediction.ipynb
|   |-- 01_house_price_prediction.py
|-- outputs/
|   |-- model_comparison.csv
|   |-- feature_importance.csv
|   |-- model_metadata.json
|   |-- missing_values_report.csv
|   |-- figures/
|       |-- saleprice_distribution.png
|       |-- correlation_heatmap.png
|       |-- feature_relationships.png
|       |-- outlier_detection.png
|       |-- missing_values.png
|       |-- model_comparison.png
|       |-- feature_importance.png
|-- src/
|   |-- config.py
|   |-- utils.py
|   |-- features.py
|   |-- preprocessing.py
|   |-- eda.py
|   |-- modeling.py
|   |-- predict.py
```

## Dataset Setup

This project expects the official Kaggle files:

- `train.csv`
- `test.csv`

Download the data from:

[Kaggle House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)

Then place the files here:

```text
data/raw/train.csv
data/raw/test.csv
```

The project does not fabricate sample data. If the files are missing, the scripts will stop and explain where to put the Kaggle files.

## Installation

From the project folder, create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## How to Run

Run the complete workflow:

```powershell
python run_project.py
```

This command will:

- Load `train.csv` and `test.csv`
- Print basic data understanding
- Generate EDA charts
- Engineer new features
- Preprocess numerical and categorical columns
- Train multiple regression models
- Tune an advanced model
- Compare model performance
- Save the best trained pipeline
- Generate `submission.csv`

For a faster first run, skip hyperparameter tuning:

```powershell
python run_project.py --no-tune
```

To skip EDA chart generation:

```powershell
python run_project.py --skip-eda
```

## Notebook Workflow

The folder includes both:

- `notebooks/01_house_price_prediction.ipynb` for Jupyter Notebook and Google Colab
- `notebooks/01_house_price_prediction.py` for VS Code notebook-style cells

It walks through:

1. Loading the data
2. Understanding rows, columns, missing values, and feature types
3. EDA visualizations
4. Feature engineering
5. Model training and comparison
6. Hyperparameter tuning
7. Feature importance
8. Final `submission.csv` generation

## Machine Learning Workflow

### 1. Data Understanding

The project loads the Kaggle files with pandas, prints the dataset shape, lists columns, identifies numerical and categorical features, checks missing values, and explains the target variable `SalePrice`.

### 2. Exploratory Data Analysis

The EDA module saves visualizations for:

- SalePrice distribution
- Log-transformed SalePrice distribution
- Missing value analysis
- Correlation heatmap
- Important feature relationships
- Outlier detection

### 3. Data Preprocessing

The preprocessing pipeline handles:

- Missing numerical values with median imputation
- Missing categorical values with most-frequent imputation
- Numerical scaling with `StandardScaler`
- Categorical encoding with `OneHotEncoder`
- Extreme outlier removal for the known Ames `GrLivArea` pattern

### 4. Feature Engineering

The project creates practical features such as:

- `TotalSF`: basement plus first and second floor square footage
- `TotalBathrooms`: full and half bathrooms combined
- `HouseAge`: years between sale year and build year
- `YearsSinceRemodel`: years between sale year and remodel year
- `GarageAge`: age of garage at the time of sale
- `HasGarage`, `HasBasement`, `HasPool`, `HasFireplace`
- `TotalPorchSF`

These features help the model learn from combined housing characteristics that buyers often value.

### 5. Model Building

The project trains and compares:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

The target is log-transformed inside a `TransformedTargetRegressor`, then predictions are automatically converted back to the original sale price scale.

### 6. Evaluation Metrics

Models are evaluated using:

- RMSE
- MAE
- R2 Score

The results are saved to:

```text
outputs/model_comparison.csv
outputs/figures/model_comparison.png
```

### 7. Hyperparameter Tuning

The project uses `RandomizedSearchCV` to tune an advanced model:

- XGBoost if installed
- Gradient Boosting as a fallback

### 8. Feature Importance

The best final model is used to extract the most important features. Results are saved to:

```text
outputs/feature_importance.csv
outputs/figures/feature_importance.png
```

### 9. Final Prediction

The final model predicts prices for `test.csv` and saves:

```text
submission.csv
```

The submission format is:

```text
Id,SalePrice
```

## Main Outputs

After a successful run, you should see:

- `models/best_house_price_model.joblib`
- `submission.csv`
- `outputs/model_comparison.csv`
- `outputs/feature_importance.csv`
- `outputs/model_metadata.json`
- EDA and model charts in `outputs/figures/`

## Future Improvements

- Add cross-validation results for every model, not only the tuned model
- Try more advanced feature engineering for neighborhood quality and house condition
- Use target encoding carefully for high-cardinality categorical variables
- Compare LightGBM and CatBoost
- Build a small Streamlit dashboard for interactive predictions
- Add automated tests for preprocessing and feature engineering
- Track experiments with MLflow

## Professional Conclusion

This project demonstrates a complete machine learning workflow for a real housing price regression problem. It covers data understanding, visualization, preprocessing, feature engineering, multiple model comparison, hyperparameter tuning, feature importance, saved model pipelines, and Kaggle submission generation.

The final structure is suitable for a beginner-friendly portfolio project because it is easy to run, clearly commented, and organized like a professional data science repository.
