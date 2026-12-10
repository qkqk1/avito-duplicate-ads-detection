import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

EARTH_RADIUS_KM = 6371.0088
HASH_FEATURES = 1 << 22
IDF_MAX_DOCS = 500_000
WORD_PATTERN = r"\w+"
NUMBER_PATTERN = r"\d+"
ATTR_PAIR_PATTERN = r'"[^"]*"\s*:\s*(?:"[^"]*"|[^,}\s]+)'
ATTR_KEY_PATTERN = r'"[^"]*"(?=\s*:)'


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

    category_first, _ = take("categoryID")
    price_first, price_second = take("price")
    lat_first, lat_second = take("lat")
    lon_first, lon_second = take("lon")

    return pd.DataFrame(
        {
            "category_id": category_first,
            "same_location": same_or_nan(*take("locationID")),
            "same_metro": same_or_nan(*take("metroID")),
            "log_price_diff": log_price_diff(price_first, price_second),
            "relative_price_diff": relative_price_diff(price_first, price_second),
            "distance_km": haversine_km(lat_first, lon_first, lat_second, lon_second),
        },
        index=pairs.index,
    )


def token_hasher(token_pattern: str) -> HashingVectorizer:
    return HashingVectorizer(
        token_pattern=token_pattern,
        n_features=HASH_FEATURES,
        binary=True,
        norm=None,
        alternate_sign=False,
        dtype=np.float32,
    )


def tokenize(texts: pd.Series, token_pattern: str):
    return token_hasher(token_pattern).transform(texts.fillna(""))


def fit_idf(texts: pd.Series, max_docs: int = IDF_MAX_DOCS) -> TfidfTransformer:
    if len(texts) > max_docs:
        texts = texts.sample(n=max_docs, random_state=0)
    return TfidfTransformer().fit(tokenize(texts, WORD_PATTERN))


def fit_idfs(texts: pd.DataFrame) -> dict[str, TfidfTransformer]:
    return {name: fit_idf(texts[name]) for name in ("title", "description")}


def row_sums(matrix) -> np.ndarray:
    return np.asarray(matrix.sum(axis=1)).ravel()


def pair_rows(index: pd.Index, pairs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left = item_positions(index, pairs["itemID_1"])
    right = item_positions(index, pairs["itemID_2"])
    unique, inverse = np.unique(np.concatenate([left, right]), return_inverse=True)
    return unique, inverse[: len(left)], inverse[len(left) :]


def overlap(binary, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sizes = row_sums(binary)
    shared = row_sums(binary[first].multiply(binary[second]))
    union = sizes[first] + sizes[second] - shared
    jaccard = np.divide(shared, union, out=np.full(len(first), np.nan), where=union > 0)
    jaccard[(sizes[first] == 0) | (sizes[second] == 0)] = np.nan
    return jaccard, shared


def word_features(
    column: pd.Series, idf: TfidfTransformer, first: np.ndarray, second: np.ndarray, prefix: str
) -> dict[str, np.ndarray]:
    column = column.fillna("")
    binary = tokenize(column, WORD_PATTERN)
    jaccard, _ = overlap(binary, first, second)
    weighted = idf.transform(binary)
    cosine = row_sums(weighted[first].multiply(weighted[second]))
    lengths = column.str.len().to_numpy(dtype=np.float64)
    length_diff = np.abs(lengths[first] - lengths[second])
    empty = np.isnan(jaccard)
    cosine[empty] = np.nan
    length_diff[empty] = np.nan
    return {
        f"{prefix}_jaccard": jaccard,
        f"{prefix}_tfidf_cosine": cosine,
        f"{prefix}_len_diff": length_diff,
    }


def text_features(
    pairs: pd.DataFrame, texts: pd.DataFrame, idfs: dict[str, TfidfTransformer]
) -> pd.DataFrame:
    unique, first, second = pair_rows(texts.index, pairs)
    chosen = texts.iloc[unique]

    features = {}
    for name in ("title", "description"):
        features |= word_features(chosen[name], idfs[name], first, second, name)

    attrs = chosen["attrsJSON"]
    features["attrs_pair_jaccard"], _ = overlap(tokenize(attrs, ATTR_PAIR_PATTERN), first, second)
    features["attrs_key_jaccard"], _ = overlap(tokenize(attrs, ATTR_KEY_PATTERN), first, second)

    images = tokenize(chosen["images_array"], NUMBER_PATTERN)
    counts = row_sums(images)
    features["images_count_diff"] = np.abs(counts[first] - counts[second])
    features["images_shared"] = row_sums(images[first].multiply(images[second]))

    return pd.DataFrame(features, index=pairs.index)


def build_features(
    pairs: pd.DataFrame,
    items: pd.DataFrame,
    texts: pd.DataFrame,
    idfs: dict[str, TfidfTransformer],
) -> pd.DataFrame:
    return pd.concat([attribute_features(pairs, items), text_features(pairs, texts, idfs)], axis=1)
