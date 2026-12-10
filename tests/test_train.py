import json
import pickle

import numpy as np
import pandas as pd
import pytest

from avito_dups.train import evaluate, split_pairs, threshold_for_precision, train

LABELS = np.array([1, 1, 0, 1, 0, 1])
SCORES = np.array([0.95, 0.9, 0.8, 0.7, 0.4, 0.2])


def test_threshold_for_precision():
    assert threshold_for_precision(LABELS, SCORES) == 0.9
    assert threshold_for_precision(np.array([0, 1]), np.array([0.9, 0.1])) == np.inf


def test_evaluate_by_method():
    methods = np.array([1, 2, 1, 2, 1, 1])
    result = evaluate(LABELS, SCORES, methods)

    assert list(result.index) == ["all", "method 1", "method 2"]
    assert result["pairs"].tolist() == [6, 4, 2]
    assert result["recall"].tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert result.loc["all", "precision"] == 1.0
    assert np.isnan(result.loc["method 2", "roc_auc"])


def test_split_pairs_keeps_groups_apart():
    pairs = pd.DataFrame({"itemID_1": np.arange(0, 200, 2), "itemID_2": np.arange(1, 200, 2)})
    pairs = pd.concat([pairs, pairs.assign(itemID_2=pairs["itemID_2"] + 1000)], ignore_index=True)
    train_pairs, valid_pairs = split_pairs(pairs)

    assert len(train_pairs) + len(valid_pairs) == len(pairs)
    assert not set(train_pairs["itemID_1"]) & set(valid_pairs["itemID_1"])


def write_dataset(path, n_pairs=300):
    rng = np.random.default_rng(0)
    n_items = 2 * n_pairs
    labels = rng.integers(0, 2, n_pairs)
    titles = np.array([f"товар{i}" for i in range(n_items)])
    titles[1::2] = np.where(labels == 1, titles[::2], titles[1::2])
    pd.DataFrame(
        {
            "itemID": np.arange(n_items),
            "categoryID": rng.integers(1, 4, n_items),
            "locationID": rng.integers(1, 4, n_items),
            "metroID": rng.choice([1.0, 2.0, np.nan], n_items),
            "price": rng.integers(100, 1000, n_items).astype(float),
            "lat": rng.uniform(55, 56, n_items),
            "lon": rng.uniform(37, 38, n_items),
            "title": titles,
            "description": titles,
            "attrsJSON": ['{"Тип":"1"}'] * n_items,
            "images_array": ["1, 2"] * n_items,
        }
    ).to_parquet(path / "items.parquet")
    pd.DataFrame(
        {
            "itemID_1": np.arange(0, n_items, 2),
            "itemID_2": np.arange(1, n_items, 2),
            "isDuplicate": labels,
            "generationMethod": rng.choice([1, 3], n_pairs),
        }
    ).to_parquet(path / "pairs.parquet")


def test_train_writes_model_and_reports(tmp_path):
    write_dataset(tmp_path)
    metrics = train(
        tmp_path,
        tmp_path / "models",
        tmp_path / "reports",
        params={"max_iter": 10, "max_leaf_nodes": 7},
    )

    assert metrics.loc["all", "roc_auc"] > 0.9
    saved = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert saved["all"]["pairs"] == metrics.loc["all", "pairs"]
    assert (tmp_path / "reports" / "precision_recall.png").stat().st_size > 0
    with open(tmp_path / "models" / "model.pkl", "rb") as file:
        assert set(pickle.load(file)) == {"model", "idfs", "threshold"}
