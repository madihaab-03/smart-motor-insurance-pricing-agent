import os
import re
import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)

def extract_numeric(series: pd.Series) -> pd.Series:
    return series.astype(str).apply(
        lambda x: float(re.findall(r"[\d.]+", x)[0]) if re.findall(r"[\d.]+", x) else 0.0
    )

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["torque_nm"] = extract_numeric(data["max_torque"]) if "max_torque" in data.columns else data["displacement"] * 0.095
    data["power_bhp"] = extract_numeric(data["max_power"]) if "max_power" in data.columns else data["displacement"] * 0.072
    if "gross_weight" not in data.columns:
        data["gross_weight"] = 1350.0

    data["power_to_weight"] = data["power_bhp"] / (data["gross_weight"] + 1.0)
    data["torque_per_cc"] = data["torque_nm"] / (data["displacement"] + 1.0)
    data["driver_to_car_age_ratio"] = (data["age_of_policyholder"] * 100) / (data["age_of_car"] * 20 + 1.0)
    data["tenure_x_density"] = data["policy_tenure"] * np.log1p(data["population_density"])

    safety_flags = [
        "is_esc", "is_adjustable_steering", "is_tpms", "is_parking_sensors",
        "is_parking_camera", "is_front_fog_lights", "is_rear_window_wiper",
        "is_rear_window_washer", "is_rear_window_defogger", "is_brake_assist",
        "is_power_door_locks", "is_central_locking", "is_power_steering",
        "is_driver_seat_height_adjustable", "is_day_night_rear_view_mirror",
        "is_ecw", "is_speed_alert"
    ]
    available_flags = [c for c in safety_flags if c in data.columns]
    if available_flags:
        data["safety_equipment_count"] = sum((data[c].astype(str) == "Yes").astype(int) for c in available_flags)
    else:
        data["safety_equipment_count"] = (data["is_esc"].astype(str) == "Yes").astype(int) + (data["is_brake_assist"].astype(str) == "Yes").astype(int)

    return data

print("1. Loading dataset & engineering domain features...")
raw_df = pd.read_csv("data/train.csv")

registry_cols = [
    "policy_id", "age_of_car", "age_of_policyholder", "area_cluster",
    "segment", "fuel_type", "displacement", "airbags", "is_esc",
    "is_brake_assist", "ncap_rating", "is_claim"
]
raw_df[registry_cols].head(500).to_csv("models/registry_db.csv", index=False)

df = engineer_features(raw_df)

cat_cols = ["area_cluster", "segment", "fuel_type", "is_esc", "is_brake_assist"]
num_cols = [
    "policy_tenure", "age_of_car", "age_of_policyholder", "population_density",
    "displacement", "airbags", "ncap_rating", "torque_nm", "power_bhp",
    "power_to_weight", "torque_per_cc", "driver_to_car_age_ratio",
    "tenure_x_density", "safety_equipment_count"
]
features = cat_cols + num_cols
target = "is_claim"

for col in ["is_esc", "is_brake_assist"]:
    df[col] = df[col].astype(str)

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ("num", StandardScaler(), num_cols),
    ]
)

X_train_enc = preprocessor.fit_transform(X_train)
X_test_enc = preprocessor.transform(X_test)

print("2. Training Logistic Regression Baseline...")
lr = LogisticRegression(class_weight="balanced", max_iter=500)
lr.fit(X_train_enc, y_train)
lr_probs = lr.predict_proba(X_test_enc)[:, 1]

print("3. Training Tuned LightGBM...")
lgbm_raw = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=31,
    colsample_bytree=0.8,
    subsample=0.8,
    min_child_samples=50,
    class_weight="balanced",
    random_state=42,
    verbose=-1
)
lgbm_raw.fit(X_train_enc, y_train)
cal_lgbm = CalibratedClassifierCV(lgbm_raw, method="sigmoid", cv=3)
cal_lgbm.fit(X_train_enc, y_train)
lgbm_probs = cal_lgbm.predict_proba(X_test_enc)[:, 1]

print("4. Training Tuned XGBoost...")
scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())
xgb_raw = XGBClassifier(
    n_estimators=250,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    eval_metric="logloss",
    random_state=42
)
xgb_raw.fit(X_train_enc, y_train)
cal_xgb = CalibratedClassifierCV(xgb_raw, method="sigmoid", cv=3)
cal_xgb.fit(X_train_enc, y_train)
xgb_probs = cal_xgb.predict_proba(X_test_enc)[:, 1]

metrics_summary = [
    {
        "Model": "Logistic Regression (Baseline)",
        "ROC_AUC": round(roc_auc_score(y_test, lr_probs), 4),
        "PR_AUC": round(average_precision_score(y_test, lr_probs), 4),
        "Brier_Score": round(brier_score_loss(y_test, lr_probs), 4),
    },
    {
        "Model": "Calibrated LightGBM (Engineered)",
        "ROC_AUC": round(roc_auc_score(y_test, lgbm_probs), 4),
        "PR_AUC": round(average_precision_score(y_test, lgbm_probs), 4),
        "Brier_Score": round(brier_score_loss(y_test, lgbm_probs), 4),
    },
    {
        "Model": "Calibrated XGBoost (Engineered)",
        "ROC_AUC": round(roc_auc_score(y_test, xgb_probs), 4),
        "PR_AUC": round(average_precision_score(y_test, xgb_probs), 4),
        "Brier_Score": round(brier_score_loss(y_test, xgb_probs), 4),
    },
]
print("\n--- MODEL BENCHMARK RESULTS ---")
print(pd.DataFrame(metrics_summary).to_string(index=False))

if roc_auc_score(y_test, xgb_probs) > roc_auc_score(y_test, lgbm_probs):
    champion_raw, champion_cal, champion_probs, champion_name = xgb_raw, cal_xgb, xgb_probs, "XGBoost"
else:
    champion_raw, champion_cal, champion_probs, champion_name = lgbm_raw, cal_lgbm, lgbm_probs, "LightGBM"

print(f"\nChampion Selected: {champion_name}")

non_conformity = np.where(y_test == 1, 1.0 - champion_probs, champion_probs)
conformal_q90 = float(np.quantile(non_conformity, 0.90))

explainer = shap.TreeExplainer(champion_raw)
sv_sample = explainer.shap_values(X_test_enc[:1000])
if isinstance(sv_sample, list):
    sv_sample = sv_sample[1]
global_importance = pd.DataFrame({
    "Feature": features,
    "Mean_Abs_SHAP": np.mean(np.abs(sv_sample), axis=0)
}).sort_values("Mean_Abs_SHAP", ascending=False)

fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
fpr_ch, tpr_ch, _ = roc_curve(y_test, champion_probs)
prob_true, prob_pred = calibration_curve(y_test, champion_probs, n_bins=10)

artifacts = {
    "preprocessor": preprocessor,
    "baseline_model": lr,
    "lgbm_raw": champion_raw,
    "calibrated_lgbm": champion_cal,
    "champion_name": champion_name,
    "explainer": explainer,
    "features": features,
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "conformal_q90": conformal_q90,
    "metrics_summary": metrics_summary,
    "global_importance": global_importance,
    "roc_data": {"fpr_lr": fpr_lr[::20], "tpr_lr": tpr_lr[::20], "fpr_ch": fpr_ch[::20], "tpr_ch": tpr_ch[::20]},
    "cal_data": {"prob_true": prob_true, "prob_pred": prob_pred},
    "test_sample": X_test.assign(is_claim=y_test.values).head(2000),
}
joblib.dump(artifacts, "models/pricing_artifacts.pkl")
print("SUCCESS! Saved upgraded multi-model artifacts to 'models/pricing_artifacts.pkl'.")

