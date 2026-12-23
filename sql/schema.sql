DROP TABLE IF EXISTS fact_daily_capacity CASCADE;
DROP TABLE IF EXISTS fact_admissions CASCADE;
DROP TABLE IF EXISTS dim_patients CASCADE;
DROP TABLE IF EXISTS dim_departments CASCADE;

CREATE TABLE dim_departments (
    dept_id INT PRIMARY KEY,
    dept_name VARCHAR(60) NOT NULL UNIQUE,
    staffed_beds INT NOT NULL CHECK (staffed_beds > 0),
    target_occupancy_pct NUMERIC(5,2) NOT NULL,
    daily_bed_cost_usd NUMERIC(10,2) NOT NULL,
    readmission_penalty_usd NUMERIC(10,2) NOT NULL
);

CREATE TABLE dim_patients (
    patient_id INT PRIMARY KEY,
    age INT NOT NULL CHECK (age BETWEEN 18 AND 110),
    sex CHAR(1) NOT NULL CHECK (sex IN ('F', 'M')),
    charlson_index INT NOT NULL CHECK (charlson_index BETWEEN 0 AND 10),
    diabetes_flag SMALLINT NOT NULL CHECK (diabetes_flag IN (0, 1)),
    heart_failure_flag SMALLINT NOT NULL CHECK (heart_failure_flag IN (0, 1)),
    copd_flag SMALLINT NOT NULL CHECK (copd_flag IN (0, 1)),
    insurance_type VARCHAR(30) NOT NULL,
    social_risk_score NUMERIC(4,1) NOT NULL
);

CREATE TABLE fact_admissions (
    admission_id INT PRIMARY KEY,
    patient_id INT NOT NULL REFERENCES dim_patients(patient_id),
    dept_id INT NOT NULL REFERENCES dim_departments(dept_id),
    admit_date DATE NOT NULL,
    discharge_date DATE NOT NULL CHECK (discharge_date >= admit_date),
    length_of_stay_days INT NOT NULL CHECK (length_of_stay_days >= 1),
    admission_type VARCHAR(20) NOT NULL,
    prior_ed_visits_6m INT NOT NULL CHECK (prior_ed_visits_6m >= 0),
    icu_stay_flag SMALLINT NOT NULL CHECK (icu_stay_flag IN (0, 1)),
    discharge_disposition VARCHAR(30) NOT NULL,
    follow_up_scheduled_flag SMALLINT NOT NULL CHECK (follow_up_scheduled_flag IN (0, 1)),
    total_charge_usd NUMERIC(12,2) NOT NULL CHECK (total_charge_usd > 0),
    readmitted_30d_flag SMALLINT NOT NULL CHECK (readmitted_30d_flag IN (0, 1)),
    event_90d_flag SMALLINT NOT NULL CHECK (event_90d_flag IN (0, 1)),
    followup_days_90d INT NOT NULL CHECK (followup_days_90d BETWEEN 1 AND 90)
);

CREATE TABLE fact_daily_capacity (
    record_date DATE NOT NULL,
    dept_id INT NOT NULL REFERENCES dim_departments(dept_id),
    staffed_beds INT NOT NULL,
    occupied_beds INT NOT NULL CHECK (occupied_beds >= 0),
    occupancy_rate_pct NUMERIC(5,2) NOT NULL,
    overcrowded_flag SMALLINT NOT NULL CHECK (overcrowded_flag IN (0, 1)),
    ed_boarding_hours NUMERIC(6,1) NOT NULL,
    PRIMARY KEY (record_date, dept_id)
);

CREATE INDEX idx_adm_patient ON fact_admissions(patient_id);
CREATE INDEX idx_adm_dept ON fact_admissions(dept_id);
CREATE INDEX idx_adm_date ON fact_admissions(admit_date);
CREATE INDEX idx_cap_dept_date ON fact_daily_capacity(dept_id, record_date);
