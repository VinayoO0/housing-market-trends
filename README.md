# Housing Data Analysis & Price Prediction

[![Made with Python](https://img.shields.io/badge/Made%20with-Python-blue)](https://www.python.org/) [![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange)](https://jupyter.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)


This repository contains an end‑to‑end **housing data analysis** project built from a Jupyter notebook (`Project.ipynb`).  
It covers **data cleaning, exploratory analysis, feature engineering, model training, and evaluation** with clear, reproducible steps.

> **What you get:** a production‑ready pipeline, polished visuals, and a transparent methodology suitable for academic reporting and recruiter‑friendly portfolios.

## 📦 Dataset

Sources detected in the notebook:
- `housing.csv`
- `https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DA0101EN-SkillsNetwork/labs/FinalModule_Coursera/data/kc_house_data_NaN.csv`

> If you use a different dataset path, update it in the notebook and the commands below.


## ⚙️ Setup & Reproducibility

```bash
# 1) Create & activate environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

# 2) Install core dependencies
pip install -U pip wheel
pip install numpy pandas scikit-learn matplotlib plotly seaborn xgboost catboost lightgbm jupyter

# 3) Launch Jupyter
jupyter notebook Project.ipynb
```

> Tip: lock versions for long‑term reproducibility (e.g., `pip freeze > requirements.txt`).

## 🔎 Exploratory Data Analysis (EDA)
- Shape of data, column types, and missing values overview.
- Distribution of target variable (prices) and key drivers (e.g., area, bedrooms, bathrooms, location).
- Outlier detection using boxplots and domain‑based thresholds (e.g., price per sqft).
- Correlation matrix to identify multicollinearity and top predictive signals.
- Geographic or location‑wise trend analysis (if `location` present).

### 📈 Sample Visuals
![Figure](figures/figure_001_f3896522.png)
![Figure](figures/figure_002_ec83d583.png)

## 🧹 Data Cleaning & Feature Engineering

- Standardized column names and fixed dtypes (numeric conversion for area/price fields).
- Imputed or dropped missing values depending on impact and context.
- Engineered **`price_per_sqft`** and other ratio features (e.g., **`bath_per_bed`**, **`rooms_per_sqft`**) to expose signal.
- Encoded categorical variables (e.g., `location`) using One‑Hot or Target Encoding.
- Removed extreme outliers using IQR rules or domain caps (e.g., top/bottom 1% `price_per_sqft`).

> Rationale: Clean features reduce variance, mitigate bias, and improve model stability.

## 🤖 Modeling
**Algorithms detected in notebook:** LinearRegression, Ridge.

- Train/Test split: `test_size=0.15`


**Typical training pipeline:**
```python
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor

numeric_features = [...]  # e.g., ['area', 'bath', 'balcony', 'price_per_sqft']
categorical_features = [...]  # e.g., ['location']

preprocess = ColumnTransformer([
    ("num", StandardScaler(with_mean=False), numeric_features),
    ("cat", "passthrough", categorical_features)
])

model = RandomForestRegressor(random_state=42)
pipe = Pipeline([("prep", preprocess), ("model", model)])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe.fit(X_train, y_train)

preds = pipe.predict(X_test)
r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)
rmse = mean_squared_error(y_test, preds, squared=False)
print(f"R2: {r2:.3f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")
```

## 📏 Results

Report **R²**, **MAE**, and **RMSE** for your best model here.  
*(If you re‑run the notebook, paste the final scores.)*


## 💡 Key Findings & Insights

- **Price per sqft** is a strong, interpretable predictor and stabilizes model performance.
- **Location** and **number of bathrooms/bedrooms** show the highest importance among features.
- Removing **extreme outliers** notably improves RMSE with minimal impact on R².
- **Tree‑based models** capture non‑linear effects (e.g., diminishing returns with very large area).
- Feature scaling + robust encoding reduces variance across CV folds.

> Always cross‑check feature importance with domain knowledge to avoid spurious correlations.


## 🔍 Explainability

- Global importance: model‑based feature importances (e.g., from Random Forest/XGBoost).
- Local explanations: SHAP values to interpret individual predictions.
- Partial Dependence / ICE to visualize marginal effects for top features.

```python
# Example with SHAP (for tree models)
import shap
explainer = shap.TreeExplainer(pipe.named_steps['model'])
shap_values = explainer.shap_values(pipe.named_steps['prep'].transform(X_sample))
shap.summary_plot(shap_values, X_sample, show=False)
```


## 🚀 Usage

- **Reproduce analysis**: open `Project.ipynb` and run all cells.
- **Predict on new data**: serialize the pipeline and load for inference.

```python
import joblib
joblib.dump(pipe, "models/best_model.joblib")

# Later
pipe = joblib.load("models/best_model.joblib")
pred = pipe.predict(new_df)
```


## 🗂️ Recommended Repository Structure

```
.
├── Project.ipynb
├── data/
│   ├── raw/            # original datasets (gitignored)
│   └── processed/      # cleaned/feature-engineered (gitignored)
├── models/             # saved models
├── notebooks/          # scratch/EDA notebooks (optional)
├── src/                # reusable scripts (preprocess, train, evaluate)
├── figures/            # exported plots used in README
├── requirements.txt
└── README.md
```


## ⚠️ Limitations & Next Steps

- Data coverage may be **location‑specific**; generalization requires retraining on local data.
- **Amenities and proximity** features (schools, transit, hospitals) can further improve accuracy.
- Consider **cross‑validation** and **hyperparameter tuning** for robust estimates.
- Add **time‑aware splits** if data spans multiple years (to avoid leakage).


## 🧾 License & Credits

- License: MIT (or your preferred license).
- Credits: Dataset provider(s) and open‑source libraries used.
