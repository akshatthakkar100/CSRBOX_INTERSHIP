# Bengaluru House Price Predictor (Streamlit)

Interactive Streamlit web application for predicting Bengaluru residential property prices trained on your uploaded CSV dataset (13,320 raw rows).

## Project Structure

```text
house-price-predictor/
├── data/bengaluru_house_prices.csv   # Original uploaded dataset
├── src/preprocessing.py              # Cleaning, unit conversion, outlier filtering
├── train_model.py                    # Model comparison, CV evaluation, artifact export
├── artifacts/                        # Saved model, metadata, cleaned data, diagnostics
├── app.py                            # Streamlit UI
└── requirements.txt
```

## Setup & Run

```powershell
# From C:\Users\G15-DELL\.gemini\antigravity\scratch\house-price-predictor
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\streamlit.exe run app.py
```

## Features

- **Price Estimator**: Searchable neighborhood dropdown, property specs, quick presets, valuation in ₹ Lakhs/Crores, empirical 70% range, neighborhood rate comparison, interactive area sensitivity curve, and comparable listings.
- **Market Explorer**: Interactive filters and Plotly charts for top locations by median ₹/sqft, price distribution, area vs. price scatter, and area-type rate comparisons.
- **Model & Pipeline**: Leaderboard comparing Ridge, Random Forest, Extra Trees, and HistGradientBoosting (log-target regression), holdout diagnostics, and data-cleaning funnel.
- **Batch Predict**: Upload a CSV (raw or clean schema), download a sample template, and export predictions with ranges.
