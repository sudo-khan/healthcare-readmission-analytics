-- ============================================================================
-- MODEL 1: Quarterly 30-Day Readmission Trend, LOS & Cumulative Penalty Cost
-- Uses CTEs, LAG(), LEAD(), and running SUM() OVER.
-- ============================================================================
WITH quarterly_clinical AS (
    SELECT
        DATE_TRUNC('quarter', a.discharge_date)::DATE AS discharge_quarter,
        COUNT(*) AS discharges,
        ROUND(AVG(a.length_of_stay_days), 2) AS avg_los_days,
        SUM(a.readmitted_30d_flag) AS readmissions_30d,
        ROUND(AVG(a.readmitted_30d_flag) * 100, 2) AS readmit_rate_pct,
        ROUND(SUM(CASE WHEN a.readmitted_30d_flag = 1 THEN d.readmission_penalty_usd ELSE 0 END), 2) AS penalty_cost_usd
    FROM fact_admissions a
    JOIN dim_departments d ON a.dept_id = d.dept_id
    GROUP BY 1
)
SELECT
    discharge_quarter,
    discharges,
    avg_los_days,
    readmit_rate_pct,
    ROUND(readmit_rate_pct - LAG(readmit_rate_pct) OVER (ORDER BY discharge_quarter), 2) AS qoq_readmit_delta_pp,
    LEAD(readmit_rate_pct) OVER (ORDER BY discharge_quarter) AS next_qtr_readmit_pct,
    penalty_cost_usd,
    ROUND(SUM(penalty_cost_usd) OVER (ORDER BY discharge_quarter), 2) AS cumulative_penalty_usd
FROM quarterly_clinical
ORDER BY discharge_quarter;

-- ============================================================================
-- MODEL 2: Department Readmission Exposure, LOS & Follow-Up Impact Ranking
-- ============================================================================
WITH dept_perf AS (
    SELECT
        d.dept_name,
        COUNT(a.admission_id) AS admissions,
        ROUND(AVG(a.length_of_stay_days), 2) AS avg_los_days,
        ROUND(AVG(a.readmitted_30d_flag) * 100, 2) AS readmit_30d_pct,
        ROUND(AVG(CASE WHEN a.follow_up_scheduled_flag = 1 THEN a.readmitted_30d_flag END) * 100, 2) AS readmit_with_followup_pct,
        ROUND(AVG(CASE WHEN a.follow_up_scheduled_flag = 0 THEN a.readmitted_30d_flag END) * 100, 2) AS readmit_no_followup_pct,
        ROUND(SUM(CASE WHEN a.readmitted_30d_flag = 1 THEN d.readmission_penalty_usd ELSE 0 END), 2) AS penalty_exposure_usd
    FROM fact_admissions a
    JOIN dim_departments d ON a.dept_id = d.dept_id
    GROUP BY d.dept_name
)
SELECT
    ROW_NUMBER() OVER (ORDER BY penalty_exposure_usd DESC) AS exposure_rank,
    dept_name,
    admissions,
    avg_los_days,
    readmit_30d_pct,
    readmit_with_followup_pct,
    readmit_no_followup_pct,
    penalty_exposure_usd,
    ROUND(penalty_exposure_usd / NULLIF(SUM(penalty_exposure_usd) OVER (), 0) * 100, 2) AS penalty_share_pct
FROM dept_perf
ORDER BY exposure_rank;

-- ============================================================================
-- MODEL 3: Patient Multi-Encounter Sequence & Repeat-Visit Risk
-- ============================================================================
WITH patient_seq AS (
    SELECT
        patient_id,
        admission_id,
        admit_date,
        discharge_date,
        readmitted_30d_flag,
        ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY admit_date, admission_id) AS visit_num,
        admit_date - LAG(discharge_date) OVER (PARTITION BY patient_id ORDER BY admit_date, admission_id) AS days_since_prev_discharge
    FROM fact_admissions
)
SELECT
    CASE
        WHEN visit_num = 1 THEN '1st Encounter'
        WHEN visit_num = 2 THEN '2nd Encounter'
        ELSE '3+ Encounters'
    END AS encounter_tier,
    COUNT(*) AS admissions,
    ROUND(AVG(readmitted_30d_flag) * 100, 2) AS readmit_30d_pct,
    ROUND(AVG(days_since_prev_discharge), 1) AS avg_days_since_prev_discharge
FROM patient_seq
GROUP BY 1
ORDER BY 1;

-- ============================================================================
-- MODEL 4: Department Capacity Utilization & Overcrowding (>90% Bed Stress)
-- ============================================================================
WITH cap_summary AS (
    SELECT
        d.dept_name,
        d.staffed_beds,
        ROUND(AVG(c.occupancy_rate_pct), 2) AS avg_occupancy_pct,
        SUM(c.overcrowded_flag) AS overcrowded_days,
        ROUND(AVG(c.ed_boarding_hours), 2) AS avg_ed_boarding_hrs
    FROM fact_daily_capacity c
    JOIN dim_departments d ON c.dept_id = d.dept_id
    GROUP BY d.dept_name, d.staffed_beds
)
SELECT
    ROW_NUMBER() OVER (ORDER BY avg_occupancy_pct DESC) AS congestion_rank,
    dept_name,
    staffed_beds,
    avg_occupancy_pct,
    overcrowded_days,
    ROUND(overcrowded_days::NUMERIC / 365.0 * 100, 1) AS pct_days_overcrowded,
    avg_ed_boarding_hrs
FROM cap_summary
ORDER BY congestion_rank;
