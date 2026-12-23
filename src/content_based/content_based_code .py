# ==============================================================================
# Content-Based Social Bot Detection Pipeline (Cresci-2015)
# Environment: Google Colab (requires cresci-2015.csv.zip in Google Drive)
# ==============================================================================

!pip -q install fastapi uvicorn joblib seaborn

import json
import re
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
from google.colab import output
from IPython.display import HTML, display
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------------------
# Configuration and Archive Extraction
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
# Tweet Loading and Text Normalization
# ------------------------------------------------------------------------------
ROOT = DATA_DIR / "cresci-2015.csv"

tweets_paths = {
    "E13": ROOT / "E13.csv" / "tweets.csv",  # Verified human accounts
    "TFP": ROOT / "TFP.csv" / "tweets.csv",  # Verified human accounts
    "FSF": ROOT / "FSF.csv" / "tweets.csv",  # Fake follower bot accounts
    "INT": ROOT / "INT.csv" / "tweets.csv",  # Fake follower bot accounts
    "TWT": ROOT / "TWT.csv" / "tweets.csv",  # Fake follower bot accounts
}
labels_map = {"E13": 0, "TFP": 0, "FSF": 1, "INT": 1, "TWT": 1}
use_cols = [
    "text",
    "user_id",
    "num_hashtags",
    "num_urls",
    "num_mentions",
    "retweet_count",
    "reply_count",
    "favorite_count",
]


def read_tweets_csv(path):
    """Read tweets.csv using UTF-8 first, falling back to Latin-1 if needed."""
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=encoding, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    return pd.read_csv(
        path, low_memory=False, encoding="latin-1", engine="python", on_bad_lines="skip"
    )


frames = []
for name, path in tweets_paths.items():
    if not path.exists():
        print(f"Skipping missing file: {path}")
        continue
    df = read_tweets_csv(path)
    keep = [col for col in use_cols if col in df.columns]
    df = df[keep].copy()
    if "user_id" in df.columns:
        df["user_id"] = df["user_id"].astype(str)
    df["label"] = labels_map[name]
    df["dataset_source"] = name
    frames.append(df)
    print(f"{name}: {len(df):>7} tweets")

if not frames:
    raise FileNotFoundError("No tweets.csv files were loaded. Verify archive extraction paths.")

tweets = pd.concat(frames, ignore_index=True)

# Normalize URLs and mentions to placeholders while preserving hashtags
url_re = re.compile(r"http\S+|www\.\S+")
mention_re = re.compile(r"@\w+")
ws_re = re.compile(r"\s+")


def clean_text(text):
    value = str(text)
    value = url_re.sub(" URL ", value)
    value = mention_re.sub(" USR ", value)
    return ws_re.sub(" ", value).strip()


tweets["clean_text"] = tweets["text"].map(clean_text)
tweets = tweets[tweets["clean_text"].str.len() > 0].reset_index(drop=True)

num_cols = [
    "num_hashtags",
    "num_urls",
    "num_mentions",
    "retweet_count",
    "reply_count",
    "favorite_count",
]
for col in num_cols:
    if col not in tweets.columns:
        tweets[col] = 0
    tweets[col] = pd.to_numeric(tweets[col], errors="coerce").fillna(0)

print("\nClass distribution before balancing:", tweets["label"].value_counts().to_dict())

# Cap samples per class to bound runtime and memory usage in Colab
max_per_class = 30000
sample_n = min(tweets["label"].value_counts().min(), max_per_class)
tweets_bal = (
    tweets.groupby("label", group_keys=False)
    .apply(lambda g: g.sample(n=min(len(g), sample_n), random_state=RANDOM_STATE))
    .sample(frac=1.0, random_state=RANDOM_STATE)
    .reset_index(drop=True)
)

print("Class distribution after balancing:", tweets_bal["label"].value_counts().to_dict())
print(
    f"Total tweets: {len(tweets_bal)} | Unique users: {tweets_bal['user_id'].nunique()}"
)

text_col = "clean_text"


def make_text_pipeline(classifier):
    """Combine word and character TF-IDF representations with numeric tweet counters."""
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
        sublinear_tf=True,
        max_features=50000,
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        sublinear_tf=True,
        max_features=50000,
    )
    preprocess = ColumnTransformer(
        [
            ("text", FeatureUnion([("word", word_tfidf), ("char", char_tfidf)]), text_col),
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler(with_mean=False)),
                    ]
                ),
                num_cols,
            ),
        ]
    )
    return Pipeline([("pre", preprocess), ("clf", classifier)])


text_models = {
    "LogReg_TFIDF": make_text_pipeline(
        LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", solver="liblinear")
    ),
    "LinearSVM_TFIDF": make_text_pipeline(
        LinearSVC(C=1.0, class_weight="balanced")
    ),
}

X = tweets_bal[[text_col] + num_cols]
y = tweets_bal["label"].astype(int).values
groups = tweets_bal["user_id"].astype(str).values

# Group by user_id so tweets from the same account never span train and validation folds
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

text_results = []
oof_prob = {}

for name, model in text_models.items():
    print(f"\n{'=' * 80}\n{name}\n{'=' * 80}")

    if isinstance(model.named_steps["clf"], LinearSVC):
        scores = cross_val_predict(
            model, X, y, cv=cv, groups=groups, method="decision_function", n_jobs=-1
        )
        y_prob = 1.0 / (1.0 + np.exp(-scores))
        y_pred = (scores >= 0).astype(int)
    else:
        y_prob = cross_val_predict(
            model, X, y, cv=cv, groups=groups, method="predict_proba", n_jobs=-1
        )[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_prob),
    }
    text_results.append(metrics)
    oof_prob[name] = y_prob

    for key, val in metrics.items():
        if key != "model":
            print(f"{key}: {val:.4f}")

    cm = confusion_matrix(y, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["human", "bot"]).plot(cmap="Blues")
    plt.title(f"{name} - Confusion Matrix (Tweet-Level)")
    plt.show()

    fpr, tpr, _ = roc_curve(y, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} - ROC Curve")
    plt.legend()
    plt.show()

text_results_df = pd.DataFrame(text_results)
print("\nTweet-level model comparison:")
print(text_results_df.to_string(index=False))

# ------------------------------------------------------------------------------
# User-Level Probability Aggregation
# ------------------------------------------------------------------------------
best_text_name = max(text_results, key=lambda row: row["roc_auc"])["model"]
print(f"Selected content model for user aggregation: {best_text_name}")

user_df = pd.DataFrame({"user_id": groups, "label": y, "prob": oof_prob[best_text_name]})
user_agg = (
    user_df.groupby("user_id")
    .agg(label=("label", "first"), prob=("prob", "mean"))
    .reset_index()
)
user_pred = (user_agg["prob"] >= 0.5).astype(int)

user_metrics = {
    "accuracy": accuracy_score(user_agg["label"], user_pred),
    "precision": precision_score(user_agg["label"], user_pred),
    "recall": recall_score(user_agg["label"], user_pred),
    "f1": f1_score(user_agg["label"], user_pred),
    "roc_auc": roc_auc_score(user_agg["label"], user_agg["prob"]),
}
print("\nUser-level evaluation (mean tweet probability per account):")
for key, val in user_metrics.items():
    print(f"{key}: {val:.4f}")

cm_u = confusion_matrix(user_agg["label"], user_pred)
ConfusionMatrixDisplay(cm_u, display_labels=["human", "bot"]).plot(cmap="Greens")
plt.title("Content Model - Confusion Matrix (User-Level)")
plt.show()

# ------------------------------------------------------------------------------
# Model Persistence and Token Weight Inspection
# ------------------------------------------------------------------------------
final_text_model = make_text_pipeline(
    LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", solver="liblinear")
)
final_text_model.fit(X, y)

model_path = MODEL_DIR / "content_text_model.joblib"
config_path = MODEL_DIR / "content_text_config.json"
joblib.dump(final_text_model, model_path)
with open(config_path, "w", encoding="utf-8") as f:
    json.dump({"text_col": text_col, "num_cols": num_cols}, f, indent=2)
print(f"Saved model: {model_path}")

pre = final_text_model.named_steps["pre"]
word_vec = pre.named_transformers_["text"].transformer_list[0][1]
word_names = np.array(word_vec.get_feature_names_out())
coef = final_text_model.named_steps["clf"].coef_[0][: len(word_names)]
order = np.argsort(coef)

top_bot = pd.DataFrame(
    {"word": word_names[order[-20:]][::-1], "weight": coef[order[-20:]][::-1]}
)
top_human = pd.DataFrame({"word": word_names[order[:20]], "weight": coef[order[:20]]})

print("\nTop bot-indicative tokens:")
print(top_bot.to_string(index=False))
plt.figure(figsize=(9, 6))
sns.barplot(data=top_bot, x="weight", y="word")
plt.title("Content Model - Top Bot-Indicative Tokens (LogReg)")
plt.tight_layout()
plt.show()

print("\nTop human-indicative tokens:")
print(top_human.to_string(index=False))
plt.figure(figsize=(9, 6))
sns.barplot(data=top_human, x="weight", y="word")
plt.title("Content Model - Top Human-Indicative Tokens (LogReg)")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------------------
# FastAPI Service Generation and Colab Proxy Launch
# ------------------------------------------------------------------------------
content_api_code = r'''
import json
import re
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional

MODEL_PATH = "/content/drive/MyDrive/cresci2015/cresci_models/content_text_model.joblib"
CONFIG_PATH = "/content/drive/MyDrive/cresci2015/cresci_models/content_text_config.json"

model = joblib.load(MODEL_PATH)
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CFG = json.load(f)

TEXT_COL = CFG["text_col"]
NUM_COLS = CFG["num_cols"]

URL_RE = re.compile(r"http\S+|www\.\S+")
MEN_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")


def clean_text(text):
    value = URL_RE.sub(" URL ", str(text))
    value = MEN_RE.sub(" USR ", value)
    return WS_RE.sub(" ", value).strip()


def make_row(text, meta):
    row = {TEXT_COL: clean_text(text)}
    for col in NUM_COLS:
        row[col] = float(meta.get(col, 0))
    return pd.DataFrame([row])


def bot_proba(df):
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(df)[0, 1])
    score = float(model.decision_function(df)[0])
    return float(1.0 / (1.0 + np.exp(-score)))


app = FastAPI(title="Cresci-2015 Content-Based Bot Detector")


class Tweet(BaseModel):
    text: str
    num_hashtags: Optional[float] = 0
    num_urls: Optional[float] = 0
    num_mentions: Optional[float] = 0
    retweet_count: Optional[float] = 0
    reply_count: Optional[float] = 0
    favorite_count: Optional[float] = 0


class UserTweets(BaseModel):
    tweets: List[Tweet]


@app.get("/")
def root():
    return {"status": "ok", "model": "content-based (tweet text)"}


@app.post("/predict_text")
def predict_text(tweet: Tweet):
    meta = tweet.model_dump() if hasattr(tweet, "model_dump") else tweet.dict()
    prob = bot_proba(make_row(tweet.text, meta))
    return {
        "prediction": "bot" if prob >= 0.5 else "human",
        "bot_probability": prob,
        "human_probability": 1.0 - prob,
    }


@app.post("/predict_user")
def predict_user(user_tweets: UserTweets):
    probs = []
    for tweet in user_tweets.tweets:
        meta = tweet.model_dump() if hasattr(tweet, "model_dump") else tweet.dict()
        probs.append(bot_proba(make_row(tweet.text, meta)))
    mean_prob = float(np.mean(probs)) if probs else 0.0
    return {
        "n_tweets": len(probs),
        "prediction": "bot" if mean_prob >= 0.5 else "human",
        "mean_bot_probability": mean_prob,
    }
'''

with open("/content/content_based_api.py", "w", encoding="utf-8") as f:
    f.write(content_api_code)
print("\nFastAPI application written to /content/content_based_api.py")

subprocess.Popen(
    ["uvicorn", "content_based_api:app", "--host", "0.0.0.0", "--port", "8001"]
)
time.sleep(5)

proxy_url = output.eval_js("google.colab.kernel.proxyPort(8001)")
docs_url = proxy_url.rstrip("/") + "/docs"
print("Content-based API Swagger UI:")
display(HTML(f'<a href="{docs_url}" target="_blank">{docs_url}</a>'))