import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from avito_dups.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from avito_dups.features import IDF_MAX_DOCS, build_features, fit_idfs
from avito_dups.groups import pair_groups

SEED = 42
VALID_SHARE = 0.2
PRECISION_TARGET = 0.95
CHUNK_PAIRS = 500_000
MODEL_PARAMS = {"max_iter": 291, "max_leaf_nodes": 255}
NUMERIC_COLUMNS = ["itemID", "categoryID", "locationID", "metroID", "price", "lat", "lon"]
TEXT_COLUMNS = ["itemID", "title", "description", "attrsJSON", "images_array"]


def split_pairs(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = pair_groups(pairs["itemID_1"].to_numpy(), pairs["itemID_2"].to_numpy())
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALID_SHARE, random_state=SEED)
    train_idx, valid_idx = next(splitter.split(pairs, groups=groups))
    return pairs.iloc[train_idx], pairs.iloc[valid_idx]


def sample_idf_items(train_pairs: pd.DataFrame) -> np.ndarray:
    items = np.union1d(train_pairs["itemID_1"], train_pairs["itemID_2"])
    size = min(len(items), IDF_MAX_DOCS)
    return np.random.default_rng(SEED).choice(items, size=size, replace=False)


def make_features(pairs, items, texts, idfs) -> pd.DataFrame:
    parts = [
        build_features(pairs.iloc[start : start + CHUNK_PAIRS], items, texts, idfs)
        for start in range(0, len(pairs), CHUNK_PAIRS)
    ]
    features = pd.concat(parts)
    features["category_id"] = features["category_id"].astype("category")
    return features


def threshold_for_precision(y: np.ndarray, scores: np.ndarray) -> float:
    precision, _, thresholds = precision_recall_curve(y, scores)
    return float(np.append(thresholds[precision[:-1] >= PRECISION_TARGET], np.inf)[0])


def evaluate(y: np.ndarray, scores: np.ndarray, methods: np.ndarray) -> pd.DataFrame:
    threshold = threshold_for_precision(y, scores)
    predicted = scores >= threshold
    parts = {"all": np.full(len(y), True)}
    parts |= {f"method {method}": methods == method for method in np.unique(methods)}
    rows = {}
    for name, chosen in parts.items():
        labels = y[chosen]
        flagged = chosen & predicted
        both_classes = labels.min() != labels.max()
        rows[name] = {
            "pairs": int(chosen.sum()),
            "duplicates_share": labels.mean(),
            "roc_auc": roc_auc_score(labels, scores[chosen]) if both_classes else np.nan,
            "pr_auc": average_precision_score(labels, scores[chosen]) if both_classes else np.nan,
            "threshold": threshold,
            "precision": y[flagged].mean() if flagged.any() else np.nan,
            "recall": predicted[chosen & (y == 1)].mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def save_precision_recall(y: np.ndarray, scores: np.ndarray, point: pd.Series, path: Path):
    precision, recall, _ = precision_recall_curve(y, scores)
    figure = Figure(figsize=(6, 5))
    axes = figure.subplots()
    axes.plot(recall, precision)
    axes.scatter(
        [point["recall"]],
        [point["precision"]],
        color="red",
        zorder=3,
        label=f"порог {point['threshold']:.3f}",
    )
    axes.set_xlabel("Recall")
    axes.set_ylabel("Precision")
    axes.grid(alpha=0.3)
    axes.legend()
    figure.savefig(path, dpi=150, bbox_inches="tight")


def train(
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    params: dict = MODEL_PARAMS,
) -> pd.DataFrame:
    pairs = pd.read_parquet(processed_dir / "pairs.parquet")
    train_pairs, valid_pairs = split_pairs(pairs)

    print("Расчёт признаков", flush=True)
    items_path = processed_dir / "items.parquet"
    items = pd.read_parquet(items_path, columns=NUMERIC_COLUMNS).set_index("itemID")
    texts = pd.read_parquet(items_path, columns=TEXT_COLUMNS).set_index("itemID")
    idfs = fit_idfs(texts.loc[sample_idf_items(train_pairs)])
    X_train = make_features(train_pairs, items, texts, idfs)
    X_valid = make_features(valid_pairs, items, texts, idfs)
    del items, texts

    print("Обучение модели", flush=True)
    model = HistGradientBoostingClassifier(
        early_stopping=False, categorical_features="from_dtype", random_state=SEED, **params
    )
    model.fit(X_train, train_pairs["isDuplicate"].to_numpy())

    y_valid = valid_pairs["isDuplicate"].to_numpy()
    scores = model.predict_proba(X_valid)[:, 1]
    metrics = evaluate(y_valid, scores, valid_pairs["generationMethod"].to_numpy())

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifact = {"model": model, "idfs": idfs, "threshold": metrics.loc["all", "threshold"]}
    with open(models_dir / "model.pkl", "wb") as file:
        pickle.dump(artifact, file)
    metrics.round(4).to_json(reports_dir / "metrics.json", orient="index", indent=2)
    save_precision_recall(y_valid, scores, metrics.loc["all"], reports_dir / "precision_recall.png")
    return metrics
