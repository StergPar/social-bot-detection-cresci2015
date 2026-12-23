# ==============================================================================
# Profile-Based Social Bot Detection Pipeline (Cresci-2015)
# Environment: Google Colab (requires cresci-2015.csv.zip in Google Drive)
# ==============================================================================

!pip -q install xgboost shap fastapi uvicorn joblib seaborn

import io
import json
import shutil
import subprocess
import time
import warnings
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from google.colab import output
from IPython.display import HTML, Image as IPImage, display
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------------------
# Configuration and Directory Setup
# ------------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path("/content/drive/MyDrive/cresci2015")
DATA_DIR = BASE_DIR / "cresci_extracted"
MODEL_DIR = BASE_DIR / "cresci_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

if DATA_DIR.exists():
    shutil.rmtree(DATA_DIR)
DATA_DIR.mkdir(parents=True, exist_ok=True)

archives = sorted(BASE_DIR.glob("cresci-2015*.zip"))
if not archives:
    raise FileNotFoundError(
        "Dataset archive not found. Upload cresci-2015.csv.zip to Google Drive before running."
    )

archive = archives[0]
print(f"Found archive: {archive}")

with zipfile.ZipFile(archive, "r") as zf:
    zf.extractall(DATA_DIR)
print(f"Extracted to: {DATA_DIR}")

for nested_zip in DATA_DIR.rglob("*.zip"):
    target = nested_zip.parent / nested_zip.stem
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    print(f"Extracting nested archive: {nested_zip.name}")
    with zipfile.ZipFile(nested_zip, "r") as zf:
        zf.extractall(target)

# ------------------------------------------------------------------------------
# Dataset Loading
# ------------------------------------------------------------------------------
ROOT = DATA_DIR / "cresci-2015.csv"

dataset_paths = {
    "E13": ROOT / "E13.csv" / "users.csv",  # Verified human accounts
    "TFP": ROOT / "TFP.csv" / "users.csv",  # Verified human accounts
    "FSF": ROOT / "FSF.csv" / "users.csv",  # Fake follower bot accounts
    "INT": ROOT / "INT.csv" / "users.csv",  # Fake follower bot accounts
    "TWT": ROOT / "TWT.csv" / "users.csv",  # Fake follower bot accounts
}

print("\nDataset paths:")
for name, path in dataset_paths.items():
    print(f"{name} -> {path} (exists={path.exists()})")
    if not path.exists():
        raise FileNotFoundError(f"Missing required dataset file: {path}")

raw = {}
for name, path in dataset_paths.items():
    df = pd.read_csv(path, low_memory=False)
    df["dataset_source"] = name
    raw[name] = df
    print(f"\n{'=' * 80}\n{name} {df.shape}\n{df.columns.tolist()}")

# ------------------------------------------------------------------------------
# Feature Engineering
# ------------------------------------------------------------------------------
def bool_to_int(series):
    """Convert boolean-like metadata columns to binary integer flags."""
    return (
        series.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
        .astype(int)
    )


def text_exists(series):
    """Return 1 when a profile text field is non-empty, otherwise 0."""
    return series.fillna("").astype(str).str.strip().ne("").astype(int)


def engineer_features(df, label):
    """Construct account-level numeric, temporal, flag, and ratio features."""
    out = pd.DataFrame()
    out["user_id"] = df["id"].astype(str)
    out["dataset_source"] = df["dataset_source"]
    out["label"] = label

    numeric_cols = [
        "statuses_count",
        "followers_count",
        "friends_count",
        "favourites_count",
        "listed_count",
        "utc_offset",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(df[col], errors="coerce")

    created = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    updated = pd.to_datetime(df["updated"], errors="coerce", utc=True)
    reference_time = updated.fillna(pd.Timestamp.now(tz="UTC"))
    out["account_age_days"] = (reference_time - created).dt.total_seconds() / 86400.0

    out["has_name"] = text_exists(df["name"])
    out["has_screen_name"] = text_exists(df["screen_name"])
    out["has_description"] = text_exists(df["description"])
    out["has_location"] = text_exists(df["location"])
    out["has_url"] = text_exists(df["url"])
    out["has_time_zone"] = text_exists(df["time_zone"])
    out["has_profile_banner"] = text_exists(df["profile_banner_url"])

    out["default_profile"] = bool_to_int(df["default_profile"])
    out["default_profile_image"] = bool_to_int(df["default_profile_image"])
    out["geo_enabled"] = bool_to_int(df["geo_enabled"])
    out["profile_use_background_image"] = bool_to_int(df["profile_use_background_image"])
    out["profile_background_tile"] = bool_to_int(df["profile_background_tile"])
    out["protected"] = bool_to_int(df["protected"])
    out["verified"] = bool_to_int(df["verified"])

    eps = 1e-9
    out["followers_friends_ratio"] = out["followers_count"] / (out["friends_count"] + eps)
    out["friends_followers_ratio"] = out["friends_count"] / (out["followers_count"] + eps)
    out["friends_over_followers_squared"] = (
        out["friends_count"] / ((out["followers_count"] + eps) ** 2)
    )
    out["reputation_score"] = (
        out["followers_count"] / (out["followers_count"] + out["friends_count"] + eps)
    )
    out["tweets_per_day"] = out["statuses_count"] / (out["account_age_days"] + eps)
    out["favourites_per_day"] = out["favourites_count"] / (out["account_age_days"] + eps)
    out["listed_per_followers"] = out["listed_count"] / (out["followers_count"] + eps)
    out["following_rate"] = out["friends_count"] / (out["account_age_days"] + eps)
    out["followers_growth_rate"] = out["followers_count"] / (out["account_age_days"] + eps)
    out["has_30_followers"] = (out["followers_count"] >= 30).astype(float)
    out["has_50_tweets"] = (out["statuses_count"] >= 50).astype(float)
    out["friends_gt_100"] = (out["friends_count"] >= 100).astype(float)
    out["two_followers_ge_friends"] = (
        (2 * out["followers_count"]) >= out["friends_count"]
    ).astype(float)
    out["friends_followers_ge_50"] = (out["friends_followers_ratio"] >= 50).astype(float)

    return out.replace([np.inf, -np.inf], np.nan)


E13 = engineer_features(raw["E13"], 0)
TFP = engineer_features(raw["TFP"], 0)
FSF = engineer_features(raw["FSF"], 1)
INT = engineer_features(raw["INT"], 1)
TWT = engineer_features(raw["TWT"], 1)

humans = pd.concat([E13, TFP], ignore_index=True).drop_duplicates(subset=["user_id"])
bots = pd.concat([FSF, INT, TWT], ignore_index=True).drop_duplicates(subset=["user_id"])

print("\nDeduplicated class counts:")
print("Humans:", humans.shape)
print("Bots:", bots.shape)

# Balance classes via undersampling to prevent majority-class bias during evaluation
sample_n = min(len(humans), len(bots))
balanced = pd.concat(
    [
        humans.sample(n=sample_n, random_state=RANDOM_STATE),
        bots.sample(n=sample_n, random_state=RANDOM_STATE),
    ],
    ignore_index=True,
).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

print("\nBalanced dataset:")
print(balanced.shape)
print(balanced["label"].value_counts())

feature_cols = [
    col for col in balanced.columns if col not in {"user_id", "dataset_source", "label"}
]
X = balanced[feature_cols].copy()
y = balanced["label"].astype(int)

print(f"\nFeature count: {len(feature_cols)}")
print(feature_cols)

# ------------------------------------------------------------------------------
# Model Pipelines and Cross-Validation
# ------------------------------------------------------------------------------
preprocess = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            feature_cols,
        )
    ]
)

models = {
    "RandomForest": Pipeline(
        [
            ("preprocess", preprocess),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    ),
    "XGBoost": Pipeline(
        [
            ("preprocess", preprocess),
            (
                "model",
                XGBClassifier(
                    n_estimators=500,
                    max_depth=4,
                    learning_rate=0.03,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []

for name, pipeline in models.items():
    print(f"\n{'=' * 80}\n{name}\n{'=' * 80}")
    y_pred = cross_val_predict(pipeline, X, y, cv=cv, method="predict")
    y_prob = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_prob),
    }
    results.append(metrics)
    for key, val in metrics.items():
        if key != "model":
            print(f"{key}: {val:.4f}")

    cm = confusion_matrix(y, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["human", "fake"]).plot(cmap="Blues")
    plt.title(f"{name} - Confusion Matrix")
    plt.show()

    fpr, tpr, _ = roc_curve(y, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.6f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} - ROC Curve")
    plt.legend()
    plt.show()

results_df = pd.DataFrame(results)
print("\nSummary comparison:")
print(results_df.to_string(index=False))

# ------------------------------------------------------------------------------
# Thesis Diagnostics (Fold Variance, Thresholds, Confusion Breakdown, Seeds)
# ------------------------------------------------------------------------------
xgb = models["XGBoost"]

print(f"\n{'=' * 80}\nTable 7.9 - Fold-Level Variance (XGBoost)\n{'=' * 80}")
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
cv_res = cross_validate(xgb, X, y, cv=cv, scoring=scoring, n_jobs=-1)
fold_df = pd.DataFrame({metric: cv_res[f"test_{metric}"] for metric in scoring})
fold_df.index = [f"Fold {i + 1}" for i in range(len(fold_df))]
fold_df.loc["Mean"] = fold_df.mean()
fold_df.loc["Std"] = fold_df.iloc[:-1].std()
print(fold_df.round(4).to_string())

print(f"\n{'=' * 80}\nTable 7.7 - Threshold Sensitivity (XGBoost)\n{'=' * 80}")
y_prob_xgb = cross_val_predict(xgb, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
threshold_rows = []
for threshold in [0.3, 0.5, 0.7]:
    y_pred_t = (y_prob_xgb >= threshold).astype(int)
    threshold_rows.append(
        {
            "Threshold": threshold,
            "Precision": precision_score(y, y_pred_t),
            "Recall": recall_score(y, y_pred_t),
            "F1-score": f1_score(y, y_pred_t),
        }
    )
print(pd.DataFrame(threshold_rows).round(4).to_string(index=False))

print(f"\n{'=' * 80}\nTable 7.6 - Out-of-Fold Confusion Breakdown (XGBoost)\n{'=' * 80}")
y_pred_xgb = cross_val_predict(xgb, X, y, cv=cv, n_jobs=-1)
tn, fp, fn, tp = confusion_matrix(y, y_pred_xgb).ravel()
total = len(y)
print(f"True Positives  (bots):   {tp:>5}  ({100 * tp / total:.2f}%)")
print(f"True Negatives  (humans): {tn:>5}  ({100 * tn / total:.2f}%)")
print(f"False Positives (FP):     {fp:>5}  ({100 * fp / total:.2f}%)")
print(f"False Negatives (FN):     {fn:>5}  ({100 * fn / total:.2f}%)")
print(f"Total:                    {total:>5}  (100.00%)")

seeds = [42, 7, 13, 99, 2024]
seed_rows = []
for name, base_pipe in models.items():
    for seed in seeds:
        pipe = clone(base_pipe).set_params(model__random_state=seed)
        seed_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        s_pred = cross_val_predict(pipe, X, y, cv=seed_cv, method="predict")
        s_prob = cross_val_predict(pipe, X, y, cv=seed_cv, method="predict_proba")[:, 1]
        seed_rows.append(
            {
                "model": name,
                "seed": seed,
                "accuracy": accuracy_score(y, s_pred),
                "f1": f1_score(y, s_pred),
                "roc_auc": roc_auc_score(y, s_prob),
            }
        )

seed_df = pd.DataFrame(seed_rows)
print("\nMulti-seed stability:")
print(seed_df.groupby("model")[["accuracy", "f1", "roc_auc"]].agg(["mean", "std"]).round(4).to_string())

# ------------------------------------------------------------------------------
# Model Persistence, Feature Importance, and SHAP Explainability
# ------------------------------------------------------------------------------
for name, pipeline in models.items():
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_DIR / f"{name}.joblib")
    print(f"Saved: {MODEL_DIR / f'{name}.joblib'}")

best_name = results_df.sort_values("roc_auc", ascending=False).iloc[0]["model"]
best_model = models[best_name]
joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
with open(MODEL_DIR / "feature_cols.json", "w", encoding="utf-8") as f:
    json.dump(feature_cols, f, indent=2)
print(f"\nBest model: {best_name}")

for name, pipeline in models.items():
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importance_df = pd.DataFrame(
            {"feature": feature_cols, "importance": estimator.feature_importances_}
        ).sort_values("importance", ascending=False)
        plt.figure(figsize=(9, 7))
        sns.barplot(data=importance_df.head(20), x="importance", y="feature")
        plt.title(f"{name} - Top 20 Feature Importances")
        plt.tight_layout()
        plt.show()

print("\nComputing SHAP values...")
X_sample = X.sample(min(500, len(X)), random_state=RANDOM_STATE)
X_trans = best_model.named_steps["preprocess"].transform(X_sample)
estimator = best_model.named_steps["model"]
explainer = shap.TreeExplainer(estimator)
shap_values = explainer.shap_values(X_trans)
sv = np.array(shap_values)

if sv.ndim == 3:
    shap_values_plot = sv[:, :, 1] if sv.shape[0] == X_trans.shape[0] else sv[1]
elif isinstance(shap_values, list):
    shap_values_plot = np.array(shap_values[1])
else:
    shap_values_plot = sv


def colab_show(title, width=18, height=8, dpi=130):
    plt.gcf().set_size_inches(width, height)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
    buf.seek(0)
    plt.close()
    print(f"\n{title}")
    display(IPImage(data=buf.read()))


shap.summary_plot(shap_values_plot, X_trans, feature_names=feature_cols, plot_type="bar", show=False)
colab_show("SHAP Feature Importance (Bar)")

shap.summary_plot(shap_values_plot, X_trans, feature_names=feature_cols, show=False)
colab_show("SHAP Summary Plot (Beeswarm)")

# ------------------------------------------------------------------------------
# FastAPI Service Generation and Colab Proxy Launch
# ------------------------------------------------------------------------------
api_code = r'''
import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional

MODEL_PATH = "/content/drive/MyDrive/cresci2015/cresci_models/best_model.joblib"
FEATURES_PATH = "/content/drive/MyDrive/cresci2015/cresci_models/feature_cols.json"

model = joblib.load(MODEL_PATH)
with open(FEATURES_PATH, "r", encoding="utf-8") as f:
    FEATURE_COLS = json.load(f)

app = FastAPI(title="Cresci-2015 Profile-Based Bot Detector")


class TwitterAccountFeatures(BaseModel):
    statuses_count: float = Field(..., ge=0)
    followers_count: float = Field(..., ge=0)
    friends_count: float = Field(..., ge=0)
    favourites_count: Optional[float] = 0
    listed_count: Optional[float] = 0
    utc_offset: Optional[float] = 0
    account_age_days: float = Field(..., gt=0)
    has_name: Optional[int] = 1
    has_screen_name: Optional[int] = 1
    has_description: Optional[int] = 1
    has_location: Optional[int] = 0
    has_url: Optional[int] = 0
    has_time_zone: Optional[int] = 0
    has_profile_banner: Optional[int] = 0
    default_profile: Optional[int] = 0
    default_profile_image: Optional[int] = 0
    geo_enabled: Optional[int] = 0
    profile_use_background_image: Optional[int] = 0
    profile_background_tile: Optional[int] = 0
    protected: Optional[int] = 0
    verified: Optional[int] = 0


def build_features(account):
    data = account.model_dump() if hasattr(account, "model_dump") else account.dict()
    eps = 1e-9

    data["followers_friends_ratio"] = data["followers_count"] / (data["friends_count"] + eps)
    data["friends_followers_ratio"] = data["friends_count"] / (data["followers_count"] + eps)
    data["friends_over_followers_squared"] = (
        data["friends_count"] / ((data["followers_count"] + eps) ** 2)
    )
    data["reputation_score"] = (
        data["followers_count"] / (data["followers_count"] + data["friends_count"] + eps)
    )
    data["tweets_per_day"] = data["statuses_count"] / (data["account_age_days"] + eps)
    data["favourites_per_day"] = data["favourites_count"] / (data["account_age_days"] + eps)
    data["listed_per_followers"] = data["listed_count"] / (data["followers_count"] + eps)
    data["following_rate"] = data["friends_count"] / (data["account_age_days"] + eps)
    data["followers_growth_rate"] = data["followers_count"] / (data["account_age_days"] + eps)
    data["has_30_followers"] = float(data["followers_count"] >= 30)
    data["has_50_tweets"] = float(data["statuses_count"] >= 50)
    data["friends_gt_100"] = float(data["friends_count"] >= 100)
    data["two_followers_ge_friends"] = float((2 * data["followers_count"]) >= data["friends_count"])
    data["friends_followers_ge_50"] = float(data["friends_followers_ratio"] >= 50)

    row = {col: data.get(col, np.nan) for col in FEATURE_COLS}
    return pd.DataFrame([row])


@app.get("/")
def root():
    return {"status": "ok", "model": "profile-based"}


@app.post("/predict")
def predict(account: TwitterAccountFeatures):
    features_df = build_features(account)
    bot_probability = float(model.predict_proba(features_df)[0, 1])
    return {
        "prediction": "fake_follower" if bot_probability >= 0.5 else "human",
        "bot_probability": bot_probability,
        "human_probability": 1.0 - bot_probability,
    }
'''

with open("/content/feature_based_model.py", "w", encoding="utf-8") as f:
    f.write(api_code)
print("\nFastAPI application written to /content/feature_based_model.py")

subprocess.Popen(
    ["uvicorn", "feature_based_model:app", "--host", "0.0.0.0", "--port", "8000"]
)
time.sleep(5)

proxy_url = output.eval_js("google.colab.kernel.proxyPort(8000)")
docs_url = proxy_url.rstrip("/") + "/docs"
print("Profile-based API Swagger UI:")
display(HTML(f'<a href="{docs_url}" target="_blank">{docs_url}</a>'))