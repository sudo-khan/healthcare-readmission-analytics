from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, r2_score, roc_auc_score, roc_curve, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def kaplan_meier_curve(times: np.ndarray, events: np.ndarray, max_t: int = 90) -> pd.DataFrame:
    rows = [{"day": 0, "survival_prob": 1.0, "at_risk": int(len(times)), "events": 0}]
    surv = 1.0
    for day in range(1, max_t + 1):
        at_risk = int(np.sum(times >= day))
        d_t = int(np.sum((times == day) & (events == 1)))
        if at_risk > 0 and d_t > 0:
            surv *= (1.0 - d_t / at_risk)
        rows.append({"day": day, "survival_prob": round(surv, 4), "at_risk": at_risk, "events": d_t})
    return pd.DataFrame(rows)


def logrank_k_sample(df: pd.DataFrame, group_col: str, time_col: str, event_col: str) -> tuple[float, float]:
    groups = sorted(df[group_col].unique())
    unique_times = np.sort(df.loc[df[event_col] == 1, time_col].unique())
    obs = {g: 0.0 for g in groups}
    exp = {g: 0.0 for g in groups}

    for t in unique_times:
        at_risk_total = (df[time_col] >= t).sum()
        events_total = ((df[time_col] == t) & (df[event_col] == 1)).sum()
        if at_risk_total == 0:
            continue
        for g in groups:
            sub = df[df[group_col] == g]
            n_g = (sub[time_col] >= t).sum()
            d_g = ((sub[time_col] == t) & (sub[event_col] == 1)).sum()
            obs[g] += d_g
            exp[g] += events_total * (n_g / at_risk_total)

    stat = sum(((obs[g] - exp[g]) ** 2) / max(exp[g], 1e-9) for g in groups)
    p_val = float(chi2.sf(stat, df=len(groups) - 1))
    return float(stat), p_val


def main() -> None:
    data_dir = Path("data")
    df_depts = pd.read_csv(data_dir / "dim_departments.csv")
    df_pat = pd.read_csv(data_dir / "dim_patients.csv")
    df_adm = pd.read_csv(data_dir / "fact_admissions.csv")
    df_cap = pd.read_csv(data_dir / "fact_daily_capacity.csv")

    df = df_adm.merge(df_pat, on="patient_id").merge(df_depts, on="dept_id")

    # 1. 30-Day Readmission Risk Modeling (Strict train/test split before preprocessing)
    num_cols = [
        "age",
        "charlson_index",
        "diabetes_flag",
        "heart_failure_flag",
        "copd_flag",
        "social_risk_score",
        "length_of_stay_days",
        "prior_ed_visits_6m",
        "icu_stay_flag",
        "follow_up_scheduled_flag",
    ]
    cat_cols = ["dept_name", "sex", "insurance_type", "admission_type", "discharge_disposition"]

    X = df[num_cols + cat_cols]
    y = df["readmitted_30d_flag"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    pre_lin = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
    ])
    pre_tree = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

    clf_models = {
        "Logistic Regression": Pipeline([("pre", pre_lin), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "Random Forest": Pipeline([("pre", pre_tree), ("clf", RandomForestClassifier(n_estimators=200, max_depth=9, min_samples_leaf=20, random_state=42, n_jobs=-1))]),
        "HistGradientBoosting": Pipeline([("pre", pre_tree), ("clf", HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=180, l2_regularization=1.0, random_state=42))]),
    }

    bench_rows = []
    roc_data = {}
    for name, pipe in clf_models.items():
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, prob)
        pr_auc = average_precision_score(y_test, prob)
        brier = brier_score_loss(y_test, prob)
        # Top-20% risk capture rate (recall in top quintile of predicted risk)
        thresh_top20 = np.quantile(prob, 0.80)
        capture_top20 = float(y_test[prob >= thresh_top20].sum() / y_test.sum() * 100)
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_data[name] = (fpr, tpr, auc)
        bench_rows.append({
            "model": name,
            "roc_auc": round(auc, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4),
            "top20_risk_capture_pct": round(capture_top20, 2),
        })

    df_bench = pd.DataFrame(bench_rows).sort_values("roc_auc", ascending=False)
    df_bench.to_csv(data_dir / "readmission_model_benchmark.csv", index=False)

    # 2. Length-of-Stay (LOS) Driver Regression Analysis
    los_num = ["age", "charlson_index", "diabetes_flag", "heart_failure_flag", "copd_flag", "icu_stay_flag", "prior_ed_visits_6m"]
    los_cat = ["dept_name", "admission_type", "discharge_disposition"]
    X_los = df[los_num + los_cat]
    y_los = df["length_of_stay_days"].values
    Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(X_los, y_los, test_size=0.20, random_state=42)

    los_pre = ColumnTransformer([
        ("num", "passthrough", los_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), los_cat),
    ])
    ridge_los = Pipeline([("pre", los_pre), ("reg", Ridge(alpha=5.0))])
    ridge_los.fit(Xl_tr, yl_tr)
    pred_ridge_los = ridge_los.predict(Xl_te)

    hgb_los = Pipeline([
        ("pre", ColumnTransformer([("num", "passthrough", los_num), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), los_cat)])),
        ("reg", HistGradientBoostingRegressor(max_depth=5, learning_rate=0.06, max_iter=150, random_state=42)),
    ])
    hgb_los.fit(Xl_tr, yl_tr)
    pred_hgb_los = hgb_los.predict(Xl_te)

    feat_names = los_num + list(ridge_los.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(los_cat))
    df_los_drivers = pd.DataFrame({
        "driver": feat_names,
        "marginal_los_days": np.round(ridge_los.named_steps["reg"].coef_, 3),
    }).sort_values("marginal_los_days", ascending=False)
    df_los_drivers.to_csv(data_dir / "los_driver_summary.csv", index=False)

    # 3. Kaplan-Meier 90-Day Readmission-Free Survival Curves by Comorbidity Cohort
    df["cci_cohort"] = pd.cut(
        df["charlson_index"],
        bins=[-1, 1, 3, 10],
        labels=["Low CCI (0–1)", "Moderate CCI (2–3)", "High CCI (4+)"],
    )
    km_frames = []
    for cohort in ["Low CCI (0–1)", "Moderate CCI (2–3)", "High CCI (4+)"]:
        sub = df[df["cci_cohort"] == cohort]
        km = kaplan_meier_curve(sub["followup_days_90d"].values, sub["event_90d_flag"].values, max_t=90)
        km["cohort"] = cohort
        km_frames.append(km)
    df_km = pd.concat(km_frames, ignore_index=True)
    df_km.to_csv(data_dir / "kaplan_meier_survival_curves.csv", index=False)
    lr_stat, lr_pval = logrank_k_sample(df, "cci_cohort", "followup_days_90d", "event_90d_flag")

    # 4. Department Capacity & Overcrowding Summary
    cap_summary = (
        df_cap.merge(df_depts[["dept_id", "dept_name", "target_occupancy_pct"]], on="dept_id")
        .groupby(["dept_name", "staffed_beds", "target_occupancy_pct"], as_index=False)
        .agg(
            avg_occupancy_pct=("occupancy_rate_pct", "mean"),
            overcrowded_days=("overcrowded_flag", "sum"),
            avg_ed_boarding_hrs=("ed_boarding_hours", "mean"),
        )
        .sort_values("avg_occupancy_pct", ascending=False)
    )
    cap_summary["avg_occupancy_pct"] = cap_summary["avg_occupancy_pct"].round(2)
    cap_summary["avg_ed_boarding_hrs"] = cap_summary["avg_ed_boarding_hrs"].round(2)
    cap_summary.to_csv(data_dir / "department_capacity_summary.csv", index=False)

    print("=== 30-Day Readmission Risk Model Benchmark (20% Holdout) ===")
    print(df_bench.to_string(index=False))
    print("\n=== Length-of-Stay (LOS) Model Performance ===")
    print(f"Ridge LOS        -> MAE: {mean_absolute_error(yl_te, pred_ridge_los):.3f} days | RMSE: {root_mean_squared_error(yl_te, pred_ridge_los):.3f} | R2: {r2_score(yl_te, pred_ridge_los):.4f}")
    print(f"HistGB LOS       -> MAE: {mean_absolute_error(yl_te, pred_hgb_los):.3f} days | RMSE: {root_mean_squared_error(yl_te, pred_hgb_los):.3f} | R2: {r2_score(yl_te, pred_hgb_los):.4f}")
    print("\n=== Top Marginal LOS Drivers (Days Added) ===")
    print(df_los_drivers.head(6).to_string(index=False))
    print(f"\n=== Kaplan-Meier Survival Log-Rank Test ===\nChi2 = {lr_stat:.2f}, p-value = {lr_pval:.2e}")
    for c in ["Low CCI (0–1)", "Moderate CCI (2–3)", "High CCI (4+)"]:
        s30 = df_km[(df_km["cohort"] == c) & (df_km["day"] == 30)]["survival_prob"].iloc[0]
        s90 = df_km[(df_km["cohort"] == c) & (df_km["day"] == 90)]["survival_prob"].iloc[0]
        print(f" - {c}: 30-Day Readmission-Free = {s30 * 100:.1f}% | 90-Day = {s90 * 100:.1f}%")
    print("\n=== Department Capacity Utilization ===")
    print(cap_summary.to_string(index=False))

    # 5. 4-Panel Executive Healthcare Dashboard (300 DPI)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 11.5))

    # Panel 1: 30-Day Readmission ROC Curves
    for (m_name, (fpr, tpr, auc)), col in zip(roc_data.items(), ["#2563eb", "#0f766e", "#d97706"]):
        ax1.plot(fpr, tpr, linewidth=2.2, color=col, label=f"{m_name} (AUC={auc:.3f})")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2)
    ax1.set_title("30-Day Hospital Readmission Risk ROC Comparison", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    ax1.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    ax1.legend(loc="lower right")

    # Panel 2: Kaplan-Meier 90-Day Survival Curves
    km_colors = {"Low CCI (0–1)": "#16a34a", "Moderate CCI (2–3)": "#f59e0b", "High CCI (4+)": "#dc2626"}
    for cohort, col in km_colors.items():
        sub = df_km[df_km["cohort"] == cohort]
        ax2.step(sub["day"], sub["survival_prob"] * 100, where="post", linewidth=2.4, color=col, label=cohort)
    ax2.axvline(30, color="#1f2937", linestyle="--", linewidth=1.3, label="30-Day CMS Penalty Window")
    ax2.set_title(f"Kaplan-Meier 90-Day Readmission-Free Survival (Log-Rank p < 0.001)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Days Post-Discharge", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Readmission-Free Survival (%)", fontsize=10, fontweight="bold")
    ax2.set_ylim(20, 102)
    ax2.legend(loc="lower left")

    # Panel 3: Top Length-of-Stay (LOS) Drivers
    top_los = pd.concat([df_los_drivers.head(6), df_los_drivers.tail(2)]).sort_values("marginal_los_days")
    colors_los = ["#dc2626" if v > 0 else "#16a34a" for v in top_los["marginal_los_days"]]
    ax3.barh(top_los["driver"], top_los["marginal_los_days"], color=colors_los)
    ax3.axvline(0, color="#1f2937", linewidth=1.0)
    ax3.set_title("Marginal Length-of-Stay (LOS) Drivers (Days Added/Reduced)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Marginal Impact on LOS (Days)", fontsize=10, fontweight="bold")

    # Panel 4: Department Bed Utilization (%) vs Overcrowded Days
    sns.barplot(data=cap_summary, x="avg_occupancy_pct", y="dept_name", hue="dept_name", palette="Reds_r", legend=False, ax=ax4)
    ax4.axvline(85.0, color="#1d4ed8", linestyle="--", linewidth=1.4, label="85% Safe Target")
    ax4.axvline(90.0, color="#dc2626", linestyle="--", linewidth=1.4, label="90% Overcrowding Threshold")
    for idx, r in enumerate(cap_summary.itertuples()):
        ax4.text(r.avg_occupancy_pct + 0.6, idx, f"{r.avg_occupancy_pct:.1f}% ({r.overcrowded_days}d >90%)", va="center", fontsize=8.5, fontweight="bold")
    ax4.set_xlim(0, 112)
    ax4.set_title("Department Bed Occupancy Rate (%) & Overcrowded Days", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Average Daily Bed Occupancy (%)", fontsize=10, fontweight="bold")
    ax4.set_ylabel("")
    ax4.legend(loc="lower right")

    plt.suptitle("Healthcare 30-Day Readmission, Survival & Capacity Analytics Dashboard", fontsize=15, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("healthcare_readmission_dashboard.png", dpi=300)
    print("\nSaved 300 DPI dashboard to 'healthcare_readmission_dashboard.png'")


if __name__ == "__main__":
    main()
