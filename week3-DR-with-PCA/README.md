# Steel Industry Energy Consumption — PCA & FastAPI Dashboard
**Internship:** AI/ML Internship — Week 3 | ITSimplera Solutions  
**Author:** Hasnat Khan  
**Mentored by:** Rayyan Khan  
**Dataset:** [UCI Steel Industry Energy Consumption (ID 851)](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption)

---

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=matplotlib&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-%23F37626.svg?style=for-the-badge&logo=jupyter&logoColor=white)

---


## Overview
This repository contains the Week 3 deliverables of the AI/ML internship at ITSimplera Solutions. Building on the Week 2 baseline modeling, the task covers:
1. **Part 1 — PCA Study (`notebooks/week3_pca.ipynb`):** A dimensionality-reduction analysis checking how a PCA-scaled feature space affects Random Forest regression performance.
2. **Part 2 — FastAPI App (`main.py`):** An industrial-themed "foundry control room" dashboard featuring live charts (via server-side matplotlib rendering) and a real-time energy prediction form.

---

## Project Deliverables

| Deliverable | File | Description |
|---|---|---|
| **Part 1 — PCA Study** | [week3_pca.ipynb](file:///d:/steel_project_final/steel_project/notebooks/week3_pca.ipynb) | Dimensionality reduction, Scree plotting, cumulative variance curve, and model retraining on PCA components. |
| **Part 2 — FastAPI Dashboard** | [main.py](file:///d:/steel_project_final/steel_project/main.py) | Technical dashboard that serves instant model predictions and dynamic data visualizations. |
| **Data Pipeline** | [pipeline.py](file:///d:/steel_project_final/steel_project/pipeline.py) | Single source of truth for feature engineering, one-hot encoding, and input validation. |

---

## Results & Performance

### 1. Week 2 Baseline Regressor Benchmark (5-Fold CV)
Four regression models were benchmarked by 5-fold cross-validation RMSE:

| Model | 5-fold CV RMSE (kWh) |
|---|---|
| Linear Regression | 4.605 |
| **Ridge (L2)** | 4.605 |
| Lasso (L1) | 4.612 |
| **Random Forest (Winner)** | **1.257** |

### 2. PCA Retraining Comparison (Random Forest)
Retraining the winning Random Forest model across different numbers of Principal Components yielded the following trade-offs:

| Version | Features | RMSE (kWh) | MAE (kWh) | R² | RMSE vs. original |
|---|---|---|---|---|---|
| **Original (Baseline)** | 20 | **1.213** | **0.455** | **0.9987** | baseline |
| **PCA-11 (95% Variance)** | 11 | 3.285 | 1.700 | 0.9905 | +171% |
| **PCA-3** | 3 | 5.630 | 2.712 | 0.9721 | +364% |

* **Key Takeaway:** RMSE more than triples when dropping down to 3 components, whereas R² remains artificially high due to how it compares models to the mean. 11 components (95% variance) is the most defensible cutoff for production tasks.

---

## Output Visualizations

### 1. Model Evaluation & PCA Variance
| Model CV Showdown | PCA Variance Explained |
| :---: | :---: |
| ![Model Showdown](docs/screenshots/model_showdown.png) | ![PCA Variance](docs/screenshots/pca_variance.png) |

### 2. Exploratory Data Analysis (EDA)
These figures showcase the seasonal, hourly, and sensor-based relationships in the energy consumption data:

#### Feature Correlation Heatmap
![Correlation Heatmap](docs/screenshots/correlation_heatmap.png)

#### Hourly and Load Type Distributions
| Energy Load by Hour | Usage by Load Type |
| :---: | :---: |
| ![Energy Load by Hour](docs/screenshots/energy_by_hour.png) | ![Usage by Load Type](docs/screenshots/energy_by_loadtype.png) |

#### Weekly and Monthly Load Patterns
| Average Load by Day of Week | Monthly Load Trend |
| :---: | :---: |
| ![Average Load by Day](docs/screenshots/energy_by_weekday.png) | ![Monthly Load Trend](docs/screenshots/energy_by_month.png) |

#### CO₂ Emissions vs. Energy Usage
![CO2 vs Usage](docs/screenshots/co2_vs_usage.png)

---

## Dataset Description
* **Source:** UCI Machine Learning Repository — Steel Industry Energy Consumption
* **Coverage:** Full year 2018, 15-minute intervals (~35,040 records)
* **Target variable:** `Usage_kWh` (active energy consumption)

| Column Name | Description |
|---|---|
| **Usage_kWh** | Active energy consumption (prediction target) |
| **Lagging_Current_Reactive.Power_kVarh** | Reactive power from lagging currents |
| **Leading_Current_Reactive_Power_kVarh** | Reactive power from leading currents |
| **CO2(tCO2)** | CO₂ emitted (ppm) |
| **Lagging_Current_Power_Factor** | Power factor % — lagging |
| **Leading_Current_Power_Factor** | Power factor % — leading |
| **NSM** | Seconds from midnight |
| **WeekStatus** | Weekday / Weekend |
| **Day_of_week** | Sunday – Saturday |
| **Load_Type** | Light_Load / Medium_Load / Maximum_Load |

---

## How to Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI Server
```bash
uvicorn main:app --reload
```
Open your browser and navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000).

### 3. Run the PCA Notebook
To execute and refresh notebook outputs in place:
```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace week3_pca.ipynb
```
