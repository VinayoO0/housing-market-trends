# Housing Data Analysis & Price Prediction

[![Made with Python](https://img.shields.io/badge/Made%20with-Python-blue)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository contains an end-to-end **housing data analysis** project built from a Jupyter notebook (`Project.ipynb`).  
It covers **data cleaning, exploratory analysis, feature engineering, model training, and evaluation** with clear, reproducible steps.

> **What you get:** a production-ready pipeline, polished visuals, and a transparent methodology suitable for academic reporting and recruiter-friendly portfolios.

---

## 📦 Dataset

Sources detected in the notebook:
- `housing.csv`
- `https://cf-courses-data.s3.us.cloud-object-storage.appdomain....lsNetwork/labs/FinalModule_Coursera/data/kc_house_data_NaN.csv`

> If you use a different dataset path, update it in the notebook and the commands below.

---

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
pip install numpy pandas scikit-learn matplotlib plotly seaborn xgboost catboost lightgbm jupyter shap joblib

# 3) Launch Jupyter
jupyter notebook Project.ipynb
