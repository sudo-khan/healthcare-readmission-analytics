# Healthcare 30-Day Readmission, Survival & Capacity Analytics

[![CI](https://github.com/sudo-khan/healthcare-readmission-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/sudo-khan/healthcare-readmission-analytics/actions/workflows/ci.yml)

## Problem Statement
Hospital systems face dual operational and financial pressure: avoidable 30-day inpatient readmissions trigger CMS Hospital Readmissions Reduction Program (HRRP) financial penalties, while extended Lengths of Stay (LOS) and chronic bed overcrowding (>90% occupancy) create Emergency Department (ED) boarding bottlenecks.

This end-to-end clinical analytics pipeline models **14,000 inpatient admissions** across **8,500 patients**, **6 clinical departments**, and **2,190 daily bed-capacity snapshots**, enforcing pre-load clinical data contracts, running PostgreSQL CTE/window-function models, benchmarking 30-day readmission classifiers, estimating marginal LOS drivers, and computing Kaplan-Meier 90-day readmission-free survival curves.

## Executive Dashboard
![Healthcare 30-Day Readmission, Survival & Capacity Analytics Dashboard](healthcare_readmission_dashboard.png)

## Architecture & Pipeline Layers
1. **Clinical Data Engine (`src/generate_healthcare_data.py`):** Simulates 8,500 patients (age, Charlson Comorbidity Index, heart failure, COPD, diabetes, social risk score), 14,000 inpatient encounters (2024–2025) with 90-day time-to-readmission censoring, and 365 days of departmental bed occupancy and ED boarding logs.
2. **Pre-Load Clinical Data Contracts (`tests/test_healthcare_contracts.py`):** Validates PK/composite-key uniqueness, FK referential integrity, chronological discharge integrity (`discharge_date >= admit_date`), Charlson bounds `[0, 10]`, and strict 30-day/90-day survival-time consistency.
3. **PostgreSQL Clinical Warehouse (`sql/schema.sql`, `sql/metrics.sql`):** Enforces relational constraints and executes 4 CTE + window-function SQL models (`LAG`, `LEAD`, `ROW_NUMBER`, `SUM() OVER`) covering quarterly penalty trajectories, departmental follow-up readmission gaps, patient multi-encounter sequences, and bed overcrowding rankings.
4. **Risk Modeling, LOS Drivers & Survival Analysis (`src/readmission_survival_analysis.py`):** Benchmarks **Logistic Regression**, **HistGradientBoosting**, and **Random Forest** on a strictly train-fitted 80/20 stratified split, quantifies marginal LOS drivers via **Ridge** and **HistGradientBoostingRegressor**, computes exact **Kaplan-Meier** survival curves with a k-sample **Log-Rank test**, and generates the 300 DPI executive dashboard.

## Key Findings (Verified Run Outputs)
* **30-Day Readmission Risk Benchmark (20% Holdout):** `Logistic Regression` achieved **ROC-AUC 0.8029, PR-AUC 0.7309, Brier 0.1706**, capturing **41.57%** of all 30-day readmissions within the top 20% predicted risk quintile (outperforming `HistGradientBoosting` at **AUC 0.7914** and `Random Forest` at **AUC 0.7844**).
* **Post-Discharge Follow-Up Care Impact:** Across every department, unscheduled follow-up drove an **11–13.5 pp** jump in 30-day readmissions — e.g., **Cardiology** (**51.00%** without follow-up vs. **38.33%** with follow-up; **\$17.33M / 24.07%** of total penalty exposure) and **Internal Medicine** (**47.41%** vs. **33.90%**; **\$16.72M / 23.22%** share).
* **Kaplan-Meier 90-Day Survival Curves (Log-Rank $\chi^2 = 2012.87$, $p < 0.001$):**
  * **Low CCI (0–1):** **79.0%** readmission-free at 30 days | **68.7%** at 90 days
  * **Moderate CCI (2–3):** **60.7%** at 30 days | **45.8%** at 90 days
  * **High CCI (4+):** **35.7%** at 30 days | **22.6%** at 90 days
* **Marginal Length-of-Stay Drivers (Mean LOS 7.43 days, Ridge MAE 2.512d):** ICU stay adds **+3.30 days**, Emergency admission adds **+1.70 days**, Skilled Nursing Facility (SNF) discharge adds **+1.65 days**, and Oncology adds **+1.28 days**.
* **Capacity Bottleneck:** **Internal Medicine** averaged **90.79%** bed occupancy and exceeded the 90% overcrowding threshold on **207 days (56.7% of the year)** with **17.10 hours** average ED boarding, followed by **Cardiology** (**86.81%**, 121 overcrowded days) and **Pulmonology** (**86.16%**, 119 overcrowded days).

## Repository Structure
```text
.
├── .github/workflows/ci.yml               # Automated pipeline & pytest CI
├── data/
│   ├── dim_departments.csv                # 6 clinical departments & bed capacities
│   ├── dim_patients.csv                   # 8,500 patient comorbidity & risk profiles
│   ├── fact_admissions.csv                # 14,000 inpatient admissions & 90d survival
│   ├── fact_daily_capacity.csv            # 2,190 daily bed occupancy & ED boarding logs
│   ├── readmission_model_benchmark.csv    # Holdout ROC-AUC, PR-AUC & risk capture
│   ├── los_driver_summary.csv             # Marginal LOS days added per clinical driver
│   ├── kaplan_meier_survival_curves.csv   # 90-day survival probabilities by CCI cohort
│   └── department_capacity_summary.csv    # Bed utilization & overcrowding summary
├── sql/
│   ├── schema.sql                         # PostgreSQL clinical star-schema DDL
│   └── metrics.sql                        # Quarterly, dept, sequence & capacity SQL
├── src/
│   ├── generate_healthcare_data.py        # Multi-table clinical data simulator
│   └── readmission_survival_analysis.py   # Readmission ML, LOS, KM survival & dashboard
├── tests/
│   └── test_healthcare_contracts.py       # Pre-load PK, FK & clinical rule contracts
├── healthcare_readmission_dashboard.png   # 300 DPI executive dashboard
├── requirements.txt
├── LICENSE
└── README.md
```

## How to Run Locally
```bash
git clone https://github.com/sudo-khan/healthcare-readmission-analytics.git
cd healthcare-readmission-analytics
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate clinical dataset & run pre-load contracts
python src/generate_healthcare_data.py
pytest -v

# 2. Load into PostgreSQL and execute analytical SQL models
psql --pset=pager=off -d <your_db> -f sql/schema.sql
psql --pset=pager=off -d <your_db> -c "\copy dim_departments FROM 'data/dim_departments.csv' CSV HEADER;" \
  -c "\copy dim_patients FROM 'data/dim_patients.csv' CSV HEADER;" \
  -c "\copy fact_admissions FROM 'data/fact_admissions.csv' CSV HEADER;" \
  -c "\copy fact_daily_capacity FROM 'data/fact_daily_capacity.csv' CSV HEADER;"
psql --pset=pager=off -d <your_db> -f sql/metrics.sql

# 3. Run readmission ML, LOS driver & survival analysis + generate dashboard
python src/readmission_survival_analysis.py
```
