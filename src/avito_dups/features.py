import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

EARTH_RADIUS_KM = 6371.0088
TITLE_HASH_FEATURES = 1 << 22


def same_or_nan(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    result = (first == second).astype(np.float64)
    result[np.isnan(first) | np.isnan(second)] = np.nan
    return result


def log_price_diff(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.abs(np.log(first) - np.log(second))


def relative_price_diff(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.abs(first - second) / np.maximum(first, second)


def haversine_km(
    lat_first: np.ndarray,
    lon_first: np.ndarray,
    lat_second: np.ndarray,
    lon_second: np.ndarray,
) -> np.ndarray:
    phi_first = np.radians(lat_first)
    phi_second = np.radians(lat_second)
    half_dphi = (phi_second - phi_first) / 2
    half_dlambda = np.radians(lon_second - lon_first) / 2
    a = np.sin(half_dphi) ** 2 + np.cos(phi_first) * np.cos(phi_second) * np.sin(half_dlambda) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def item_positions(index: pd.Index, item_ids: pd.Series) -> np.ndarray:
    positions = index.get_indexer(item_ids)
    if (positions < 0).any():
        raise ValueError("pairs contain itemID that is missing in items")
    return positions


def attribute_features(pairs: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    left = item_positions(items.index, pairs["itemID_1"])
    right = item_positions(items.index, pairs["itemID_2"])

    def take(column: str) -> tuple[np.ndarray, np.ndarray]:
        values = items[column].to_numpy(dtype=np.float64)
        return values[left], values[right]

    price_first, price_second = take("price")
    lat_first, lat_second = take("lat")
    lon_first, lon_second = take("lon")

    return pd.DataFrame(
        {
            "same_category": same_or_nan(*take("categoryID")),
            "same_location": same_or_nan(*take("locationID")),
            "same_metro": same_or_nan(*take("metroID")),
            "log_price_diff": log_price_diff(price_first, price_second),
            "relative_price_diff": relative_price_diff(price_first, price_second),
            "distance_km": haversine_km(lat_first, lon_first, lat_second, lon_second),
        },
        index=pairs.index,
    )


def title_hasher() -> HashingVectorizer:
    return HashingVectorizer(
        token_pattern=r"\w+",
        n_features=TITLE_HASH_FEATURES,
        binary=True,
        norm=None,
        alternate_sign=False,
        dtype=np.float32,
    )


def fit_title_idf(titles: pd.Series) -> TfidfTransformer:
    counts = title_hasher().transform(titles.fillna(""))
    return TfidfTransformer().fit(counts)


def row_sums(matrix) -> np.ndarray:
    return np.asarray(matrix.sum(axis=1)).ravel()


def title_features(pairs: pd.DataFrame, titles: pd.Series, idf: TfidfTransformer) -> pd.DataFrame:
    left = item_positions(titles.index, pairs["itemID_1"])
    right = item_positions(titles.index, pairs["itemID_2"])
    unique, inverse = np.unique(np.concatenate([left, right]), return_inverse=True)
    first, second = inverse[: len(left)], inverse[len(left) :]

    chosen = titles.iloc[unique].fillna("")
    binary = title_hasher().transform(chosen)
    weighted = idf.transform(binary)
    lengths = chosen.str.len().to_numpy(dtype=np.float64)
    sizes = row_sums(binary)

    shared = row_sums(binary[first].multiply(binary[second]))
    union = sizes[first] + sizes[second] - shared
    jaccard = np.divide(shared, union, out=np.full(len(first), np.nan), where=union > 0)
    cosine = row_sums(weighted[first].multiply(weighted[second]))
    length_diff = np.abs(lengths[first] - lengths[second])

    empty = (sizes[first] == 0) | (sizes[second] == 0)
    jaccard[empty] = np.nan
    cosine[empty] = np.nan
    length_diff[empty] = np.nan

    return pd.DataFrame(
        {
            "title_jaccard": jaccard,
            "title_tfidf_cosine": cosine,
            "title_len_diff": length_diff,
        },
        index=pairs.index,
    )


def build_features(
    pairs: pd.DataFrame, items: pd.DataFrame, titles: pd.Series, idf: TfidfTransformer
) -> pd.DataFrame:
    return pd.concat([attribute_features(pairs, items), title_features(pairs, titles, idf)], axis=1)
