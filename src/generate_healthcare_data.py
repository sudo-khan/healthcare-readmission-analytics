from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(303)
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dimension: Clinical Departments
    departments = [
        {"dept_id": 1, "dept_name": "Cardiology", "staffed_beds": 68, "target_occupancy_pct": 85.0, "daily_bed_cost_usd": 2450.0, "readmission_penalty_usd": 14800.0},
        {"dept_id": 2, "dept_name": "Internal Medicine", "staffed_beds": 110, "target_occupancy_pct": 85.0, "daily_bed_cost_usd": 1750.0, "readmission_penalty_usd": 11200.0},
        {"dept_id": 3, "dept_name": "Pulmonology", "staffed_beds": 52, "target_occupancy_pct": 85.0, "daily_bed_cost_usd": 2100.0, "readmission_penalty_usd": 13600.0},
        {"dept_id": 4, "dept_name": "Orthopedics", "staffed_beds": 46, "target_occupancy_pct": 82.0, "daily_bed_cost_usd": 2300.0, "readmission_penalty_usd": 12400.0},
        {"dept_id": 5, "dept_name": "Oncology", "staffed_beds": 44, "target_occupancy_pct": 84.0, "daily_bed_cost_usd": 2900.0, "readmission_penalty_usd": 16200.0},
        {"dept_id": 6, "dept_name": "Neurology", "staffed_beds": 40, "target_occupancy_pct": 83.0, "daily_bed_cost_usd": 2600.0, "readmission_penalty_usd": 15100.0},
    ]
    df_depts = pd.DataFrame(departments)
    df_depts.to_csv(data_dir / "dim_departments.csv", index=False)

    # 2. Dimension: Patients (8,500 Unique Patients)
    n_patients = 8500
    ages = np.clip(rng.normal(63, 16, size=n_patients).round().astype(int), 18, 96)
    sexes = rng.choice(["F", "M"], size=n_patients, p=[0.52, 0.48])
    cci = np.clip(rng.poisson(np.where(ages >= 70, 3.6, np.where(ages >= 50, 2.0, 0.8))), 0, 10)
    diabetes = (rng.random(n_patients) < np.clip(0.14 + 0.06 * cci, 0.05, 0.78)).astype(int)
    heart_failure = (rng.random(n_patients) < np.clip(0.06 + 0.07 * cci, 0.02, 0.72)).astype(int)
    copd = (rng.random(n_patients) < np.clip(0.07 + 0.05 * cci, 0.02, 0.65)).astype(int)
    insurance = np.where(
        ages >= 65,
        rng.choice(["Medicare", "Private", "Medicaid"], size=n_patients, p=[0.78, 0.14, 0.08]),
        rng.choice(["Private", "Medicaid", "Self-Pay"], size=n_patients, p=[0.62, 0.28, 0.10]),
    )
    social_risk = np.round(np.clip(rng.normal(3.8, 2.1, size=n_patients), 0.0, 10.0), 1)

    df_pat = pd.DataFrame({
        "patient_id": np.arange(200001, 200001 + n_patients),
        "age": ages,
        "sex": sexes,
        "charlson_index": cci,
        "diabetes_flag": diabetes,
        "heart_failure_flag": heart_failure,
        "copd_flag": copd,
        "insurance_type": insurance,
        "social_risk_score": social_risk,
    })
    df_pat.to_csv(data_dir / "dim_patients.csv", index=False)

    # 3. Fact: Inpatient Admissions (14,000 Discharges across 2024–2025)
    n_adm = 14000
    pat_indices = rng.integers(0, n_patients, size=n_adm)
    dept_probs = [0.20, 0.28, 0.15, 0.14, 0.12, 0.11]
    dept_indices = rng.choice(len(departments), size=n_adm, p=dept_probs)
    start_dt = datetime(2024, 1, 1)
    admit_offsets = rng.integers(0, 700, size=n_adm)

    dept_base_los = {1: 4.8, 2: 4.2, 3: 5.1, 4: 3.1, 5: 6.0, 6: 5.4}
    dept_readmit_shift = {1: 0.35, 2: 0.15, 3: 0.30, 4: -0.55, 5: 0.42, 6: 0.18}

    admissions = []
    for i in range(n_adm):
        p = df_pat.iloc[pat_indices[i]]
        d = departments[dept_indices[i]]
        did = d["dept_id"]

        admit_type = str(rng.choice(["Emergency", "Urgent", "Elective"], p=[0.56, 0.22, 0.22] if did != 4 else [0.22, 0.18, 0.60]))
        prior_ed_6m = int(np.clip(rng.poisson(0.6 + 0.32 * p["charlson_index"] + (0.6 if admit_type == "Emergency" else 0.0)), 0, 12))
        icu_flag = int(rng.random() < np.clip(0.06 + 0.035 * p["charlson_index"] + (0.08 if admit_type == "Emergency" else 0.0), 0.02, 0.55))
        follow_up_flag = int(rng.random() < (0.76 if p["social_risk_score"] < 5.5 else 0.48))

        disp_probs = [0.58, 0.22, 0.17, 0.03] if p["age"] >= 65 else [0.76, 0.14, 0.06, 0.04]
        disposition = str(rng.choice(["Home", "Home Health", "SNF", "AMA"], p=disp_probs))

        # Length of Stay (LOS) model
        los_mean = (
            dept_base_los[did]
            + 0.48 * p["charlson_index"]
            + 3.4 * icu_flag
            + (1.15 if admit_type == "Emergency" else (-0.45 if admit_type == "Elective" else 0.3))
            + (1.85 if disposition == "SNF" else (0.75 if disposition == "Home Health" else 0.0))
            + 0.02 * max(0, p["age"] - 55)
        )
        los_days = int(max(1, round(rng.gamma(shape=max(1.5, los_mean / 1.4), scale=1.4))))
        los_days = min(los_days, 45)

        admit_dt = start_dt + timedelta(days=int(admit_offsets[i]))
        disch_dt = admit_dt + timedelta(days=los_days)

        # 30-day & 90-day readmission hazard (Weibull-like clinical risk)
        logit = (
            -3.15
            + dept_readmit_shift[did]
            + 0.34 * p["charlson_index"]
            + 0.42 * p["heart_failure_flag"]
            + 0.28 * p["copd_flag"]
            + 0.22 * p["diabetes_flag"]
            + 0.26 * prior_ed_6m
            + 0.14 * p["social_risk_score"]
            + 0.07 * min(los_days, 18)
            + (0.45 if admit_type == "Emergency" else 0.0)
            + (0.55 if disposition == "SNF" else (0.95 if disposition == "AMA" else 0.0))
            - 0.62 * follow_up_flag
        )
        p30 = 1.0 / (1.0 + np.exp(-logit))
        readmit_30d = int(rng.random() < p30)

        # Time-to-event within 90-day follow-up window for Kaplan-Meier survival analysis
        if readmit_30d == 1:
            # Skewed toward early post-discharge hazard (days 3–18)
            days_to_event = int(np.clip(round(rng.beta(1.5, 2.4) * 29) + 1, 1, 30))
            event_90d = 1
        else:
            p_31_90 = min(0.65, p30 * 0.72)
            if rng.random() < p_31_90:
                days_to_event = int(rng.integers(31, 91))
                event_90d = 1
            else:
                days_to_event = 90
                event_90d = 0

        total_charge = round(los_days * d["daily_bed_cost_usd"] * (1.55 if icu_flag else 1.0) * float(rng.uniform(0.92, 1.12)), 2)

        admissions.append({
            "admission_id": 800001 + i,
            "patient_id": int(p["patient_id"]),
            "dept_id": did,
            "admit_date": admit_dt.strftime("%Y-%m-%d"),
            "discharge_date": disch_dt.strftime("%Y-%m-%d"),
            "length_of_stay_days": los_days,
            "admission_type": admit_type,
            "prior_ed_visits_6m": prior_ed_6m,
            "icu_stay_flag": icu_flag,
            "discharge_disposition": disposition,
            "follow_up_scheduled_flag": follow_up_flag,
            "total_charge_usd": total_charge,
            "readmitted_30d_flag": readmit_30d,
            "event_90d_flag": event_90d,
            "followup_days_90d": days_to_event,
        })

    df_adm = pd.DataFrame(admissions)
    df_adm.to_csv(data_dir / "fact_admissions.csv", index=False)

    # 4. Fact: Daily Department Capacity & Occupancy (2025 full year = 365 x 6 = 2,190 rows)
    cap_start = datetime(2025, 1, 1)
    cap_rows = []
    dept_occ_base = {1: 0.87, 2: 0.91, 3: 0.86, 4: 0.76, 5: 0.82, 6: 0.80}
    for day_i in range(365):
        dt = cap_start + timedelta(days=day_i)
        winter_surge = 0.065 * np.cos(2 * np.pi * (day_i - 15) / 365.0)  # Jan/Dec respiratory peak
        weekday_bump = 0.03 if dt.weekday() < 4 else -0.04
        for d in departments:
            did = d["dept_id"]
            beds = d["staffed_beds"]
            occ_ratio = float(np.clip(rng.normal(dept_occ_base[did] + winter_surge + weekday_bump, 0.045), 0.52, 1.04))
            occ_beds = int(round(beds * occ_ratio))
            occ_pct = round((occ_beds / beds) * 100, 2)
            overcrowded = int(occ_pct >= 90.0)
            ed_boarding_hrs = round(float(max(0.0, (occ_pct - 82.0) * 1.45 + rng.normal(4.0, 2.0))), 1) if occ_pct > 82 else round(float(rng.uniform(0.5, 3.5)), 1)
            cap_rows.append({
                "record_date": dt.strftime("%Y-%m-%d"),
                "dept_id": did,
                "staffed_beds": beds,
                "occupied_beds": occ_beds,
                "occupancy_rate_pct": occ_pct,
                "overcrowded_flag": overcrowded,
                "ed_boarding_hours": ed_boarding_hrs,
            })

    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(data_dir / "fact_daily_capacity.csv", index=False)

    print("Generated Healthcare Readmission & Capacity Dataset:")
    print(f" - {len(df_depts)} Departments, {len(df_pat):,} Patients")
    print(
        f" - {len(df_adm):,} Inpatient Admissions | Mean LOS: {df_adm['length_of_stay_days'].mean():.2f} days | "
        f"30-Day Readmission Rate: {df_adm['readmitted_30d_flag'].mean() * 100:.2f}%"
    )
    print(f" - {len(df_cap):,} Daily Capacity Snapshots | Overcrowded (>90%) Days: {df_cap['overcrowded_flag'].sum()}")


if __name__ == "__main__":
    main()
