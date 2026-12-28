# 🌱 AgriLanka – Vegetable Price Prediction

A machine learning application developed to estimate wholesale vegetable prices in Sri Lanka using historical market data.

## 🚀 Live Application
[Open AgriLanka](https://agrilanka-ffitsaeajfvgsawvba6kxd.streamlit.app)

## 🧠 Machine Learning Model
- **Main Algorithm:** CatBoost Regression with Ordered Boosting
- **Baseline:** Decision Tree Regressor
- **Test R²:** 90.55%
- **MAE:** LKR 23.68/kg
- **RMSE:** LKR 35.27/kg

## 📊 Dataset
The project uses historical wholesale vegetable price records from the Keppetipola market, Sri Lanka, covering 2024–2026.

- 6,815 original records
- 16 vegetable categories
- Target variable: Cleaned wholesale price (LKR/kg)
- Observed records used for modelling: 6,112

**Data reference:** [Hector Kobbekaduwa Agrarian Research and Training Institute (HARTI)](https://www.harti.gov.lk/mobitel-price.php) provides Sri Lankan agricultural market price information. The project's CSV is included in `data/raw/`.

## ✨ Features
- Vegetable price estimation
- Historical price trend visualisation
- Recent historical price records
- Model information and evaluation metrics
- Interactive web-based interface

## 🛠️ Technologies
Python · Pandas · NumPy · Scikit-learn · CatBoost · Plotly · Streamlit

## 💻 Run Locally

```bash
git clone https://github.com/malshiprabodha/AgriLanka.git
cd AgriLanka

pip install -r requirements.txt
streamlit run app/app.py
```

## 📁 Project Structure

```text
AgriLanka/
├── app/
├── assets/
├── data/raw/
├── models/
├── notebooks/
├── results/
├── requirements.txt
└── README.md
```

## 📌 Note
Predictions are machine learning estimates based on historical observations and should not be considered guaranteed future market prices.
