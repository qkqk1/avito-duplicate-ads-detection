import numpy as np
import pandas as pd
import pytest

from avito_dups.features import (
    attribute_features,
    build_features,
    fit_title_idf,
    haversine_km,
    log_price_diff,
    relative_price_diff,
    same_or_nan,
    title_features,
)

MOSCOW = (55.7558, 37.6173)
PETERSBURG = (59.9343, 30.3351)


def make_items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "itemID": [1, 2, 3, 4],
            "categoryID": [10, 10, 20, 10],
            "locationID": [100, 100, 100, 200],
            "metroID": [5.0, 5.0, np.nan, 6.0],
            "price": [100.0, 150.0, np.nan, 100.0],
            "lat": [MOSCOW[0], MOSCOW[0], PETERSBURG[0], 55.0],
            "lon": [MOSCOW[1], MOSCOW[1], PETERSBURG[1], 37.0],
        }
    ).set_index("itemID")


def test_same_or_nan_keeps_unknown():
    first = np.array([5.0, 5.0, np.nan, np.nan])
    second = np.array([5.0, 6.0, 5.0, np.nan])
    result = same_or_nan(first, second)
    assert result[0] == 1.0
    assert result[1] == 0.0
    assert np.isnan(result[2])
    assert np.isnan(result[3])


def test_price_diffs():
    first = np.array([100.0, 100.0, np.nan])
    second = np.array([150.0, 100.0, 50.0])
    assert log_price_diff(first, second)[:2] == pytest.approx([np.log(1.5), 0.0])
    assert relative_price_diff(first, second)[:2] == pytest.approx([1 / 3, 0.0])
    assert np.isnan(log_price_diff(first, second)[2])
    assert np.isnan(relative_price_diff(first, second)[2])


def test_haversine_moscow_petersburg():
    distance = haversine_km(
        np.array([MOSCOW[0]]),
        np.array([MOSCOW[1]]),
        np.array([PETERSBURG[0]]),
        np.array([PETERSBURG[1]]),
    )
    assert distance[0] == pytest.approx(633.0, abs=1.0)
    assert haversine_km(
        np.array([55.0]), np.array([37.0]), np.array([55.0]), np.array([37.0])
    ) == pytest.approx([0.0])


def test_attribute_features_values():
    pairs = pd.DataFrame({"itemID_1": [1, 1, 2], "itemID_2": [2, 3, 4]})
    result = attribute_features(pairs, make_items())

    assert list(result.columns) == [
        "same_category",
        "same_location",
        "same_metro",
        "log_price_diff",
        "relative_price_diff",
        "distance_km",
    ]
    assert result["same_category"].tolist() == [1.0, 0.0, 1.0]
    assert result["same_location"].tolist() == [1.0, 1.0, 0.0]
    assert result["same_metro"].iloc[[0, 2]].tolist() == [1.0, 0.0]
    assert np.isnan(result["same_metro"].iloc[1])
    assert result["log_price_diff"].iloc[[0, 2]].tolist() == pytest.approx([np.log(1.5)] * 2)
    assert np.isnan(result["log_price_diff"].iloc[1])
    assert result["relative_price_diff"].iloc[[0, 2]].tolist() == pytest.approx([1 / 3] * 2)
    assert result["distance_km"].iloc[0] == pytest.approx(0.0)
    assert result["distance_km"].iloc[1] == pytest.approx(633.0, abs=1.0)
    assert result["distance_km"].iloc[2] == pytest.approx(92.65, abs=0.1)


def test_attribute_features_unknown_item():
    pairs = pd.DataFrame({"itemID_1": [1], "itemID_2": [999]})
    with pytest.raises(ValueError):
        attribute_features(pairs, make_items())


def make_titles() -> pd.Series:
    return pd.Series(
        ["iPhone 6 16gb", "iphone 6 16 gb", "Куртка зимняя", None, "Куртка", "iPhone 6 16gb"],
        index=pd.Index([1, 2, 3, 4, 5, 6], name="itemID"),
    )


def test_title_features_values():
    titles = make_titles()
    idf = fit_title_idf(titles)
    pairs = pd.DataFrame({"itemID_1": [1, 1, 3, 3, 1], "itemID_2": [2, 3, 5, 4, 6]})
    result = title_features(pairs, titles, idf)

    assert list(result.columns) == ["title_jaccard", "title_tfidf_cosine", "title_len_diff"]
    assert result["title_jaccard"].iloc[[0, 1, 2, 4]].tolist() == pytest.approx(
        [0.4, 0.0, 0.5, 1.0]
    )
    assert result["title_tfidf_cosine"].iloc[[0, 1, 2, 4]].tolist() == pytest.approx(
        [0.436378, 0.0, 0.634086, 1.0], abs=1e-5
    )
    assert result["title_len_diff"].iloc[[0, 1, 2, 4]].tolist() == [1.0, 0.0, 7.0, 0.0]
    assert result.iloc[3].isna().all()


def test_build_features_combines_both_parts():
    items = make_items()
    titles = pd.Series(["a b", "a b", "c", "d"], index=pd.Index([1, 2, 3, 4], name="itemID"))
    pairs = pd.DataFrame({"itemID_1": [1, 1], "itemID_2": [2, 3]})
    result = build_features(pairs, items, titles, fit_title_idf(titles))
    assert result.shape == (2, 9)
    assert result["title_jaccard"].tolist() == [1.0, 0.0]
    assert result["same_category"].tolist() == [1.0, 0.0]
