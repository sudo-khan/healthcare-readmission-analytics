import pandas as pd


def test_primary_keys_and_no_nulls():
    df_depts = pd.read_csv("data/dim_departments.csv")
    df_pat = pd.read_csv("data/dim_patients.csv")
    df_adm = pd.read_csv("data/fact_admissions.csv")
    df_cap = pd.read_csv("data/fact_daily_capacity.csv")

    assert df_depts["dept_id"].is_unique, "Duplicate dept_id."
    assert df_pat["patient_id"].is_unique, "Duplicate patient_id."
    assert df_adm["admission_id"].is_unique, "Duplicate admission_id."
    assert not df_cap.duplicated(subset=["record_date", "dept_id"]).any(), "Duplicate capacity composite key."
    assert df_pat.isna().sum().sum() == 0, "Unexpected nulls in dim_patients."
    assert df_adm.isna().sum().sum() == 0, "Unexpected nulls in fact_admissions."
    assert df_cap.isna().sum().sum() == 0, "Unexpected nulls in fact_daily_capacity."


def test_foreign_key_referential_integrity():
    df_depts = pd.read_csv("data/dim_departments.csv")
    df_pat = pd.read_csv("data/dim_patients.csv")
    df_adm = pd.read_csv("data/fact_admissions.csv")
    df_cap = pd.read_csv("data/fact_daily_capacity.csv")

    assert set(df_adm["patient_id"]).issubset(set(df_pat["patient_id"])), "Invalid patient_id FK."
    assert set(df_adm["dept_id"]).issubset(set(df_depts["dept_id"])), "Invalid dept_id FK in admissions."
    assert set(df_cap["dept_id"]).issubset(set(df_depts["dept_id"])), "Invalid dept_id FK in capacity."


def test_clinical_business_rules():
    df_pat = pd.read_csv("data/dim_patients.csv")
    df_adm = pd.read_csv("data/fact_admissions.csv")
    df_cap = pd.read_csv("data/fact_daily_capacity.csv")

    assert df_pat["age"].between(18, 110).all(), "Patient age out of clinical bounds."
    assert df_pat["charlson_index"].between(0, 10).all(), "Charlson index out of [0, 10]."
    assert (df_adm["length_of_stay_days"] >= 1).all(), "Non-positive LOS detected."
    assert (pd.to_datetime(df_adm["discharge_date"]) >= pd.to_datetime(df_adm["admit_date"])).all(), (
        "Discharge date precedes admit date."
    )
    assert (df_adm.loc[df_adm["readmitted_30d_flag"] == 1, "followup_days_90d"] <= 30).all(), (
        "30-day readmission has followup_days_90d > 30."
    )
    assert (df_adm.loc[df_adm["readmitted_30d_flag"] == 0, "followup_days_90d"] > 30).all(), (
        "Non-30d readmission has followup_days_90d <= 30."
    )
    assert (df_cap["occupied_beds"] >= 0).all() and (df_cap["occupancy_rate_pct"] >= 0).all()


if __name__ == "__main__":
    test_primary_keys_and_no_nulls()
    test_foreign_key_referential_integrity()
    test_clinical_business_rules()
    print("All 3 Healthcare Readmission Pre-Load Data Contract Suites Passed!")
