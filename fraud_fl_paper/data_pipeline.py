import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class FraudDatasetBundle:
    name: str
    features: pd.DataFrame
    labels: np.ndarray
    timestamps: np.ndarray
    amounts: np.ndarray
    natural_groups: Optional[np.ndarray] = None


@dataclass
class ClientDataSplit:
    client_id: int
    x_train: np.ndarray
    y_train: np.ndarray
    amt_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    amt_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    amt_test: np.ndarray
    preprocessor: "LocalClientPreprocessor"


class LocalClientPreprocessor:
    def __init__(self):
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.medians: Dict[str, float] = {}
        self.freq_maps: Dict[str, Dict[str, float]] = {}
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None
        self.feature_names: List[str] = []

    def fit(self, df: pd.DataFrame) -> "LocalClientPreprocessor":
        self.numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        self.categorical_cols = [c for c in df.columns if c not in self.numeric_cols]
        self.feature_names = self.numeric_cols + self.categorical_cols

        for col in self.numeric_cols:
            median_val = float(df[col].median()) if not df[col].dropna().empty else 0.0
            self.medians[col] = median_val

        for col in self.categorical_cols:
            series = df[col].fillna("__MISSING__").astype(str)
            counts = series.value_counts(normalize=True)
            self.freq_maps[col] = counts.to_dict()

        raw_matrix = self._encode_dataframe(df)
        self.means = raw_matrix.mean(axis=0)
        stds = raw_matrix.std(axis=0)
        self.stds = np.where(stds < 1e-8, 1.0, stds)
        return self

    def _encode_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        columns = []
        for col in self.numeric_cols:
            vals = df[col].fillna(self.medians[col]).to_numpy(dtype=np.float32)
            columns.append(vals)
        for col in self.categorical_cols:
            series = df[col].fillna("__MISSING__").astype(str)
            freq_map = self.freq_maps[col]
            vals = series.map(lambda v: freq_map.get(v, 0.0)).to_numpy(dtype=np.float32)
            columns.append(vals)
        out = np.empty((len(df), len(columns)), dtype=np.float32)
        for idx, col_arr in enumerate(columns):
            out[:, idx] = col_arr
        return out

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.means is None or self.stds is None:
            raise RuntimeError("LocalClientPreprocessor must be fitted on local training data before transform.")
        raw_matrix = self._encode_dataframe(df)
        raw_matrix -= self.means
        raw_matrix /= self.stds
        np.nan_to_num(raw_matrix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return raw_matrix

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.fit(df)
        return self.transform(df)


def load_ulb_dataset(csv_path: str) -> FraudDatasetBundle:
    df = pd.read_csv(csv_path)
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    timestamps = df["Time"].to_numpy(dtype=np.float64)
    labels = df["Class"].to_numpy(dtype=np.int64)
    amounts = df["Amount"].to_numpy(dtype=np.float32)
    feature_cols = [c for c in df.columns if c not in ("Time", "Class")]
    features_df = df[feature_cols].astype(np.float32)
    return FraudDatasetBundle(
        name="ulb",
        features=features_df,
        labels=labels,
        timestamps=timestamps,
        amounts=amounts,
        natural_groups=None,
    )


def load_ieee_cis_dataset(
    transaction_csv: str,
    identity_csv: Optional[str] = None,
    max_rows: Optional[int] = None,
    max_missing_fraction: float = 0.50,
) -> FraudDatasetBundle:
    preview = pd.read_csv(transaction_csv, nrows=10000)
    required_cols = {"TransactionID", "TransactionDT", "isFraud", "TransactionAmt"}
    group_col = "ProductCD" if "ProductCD" in preview.columns else ("card4" if "card4" in preview.columns else None)
    if group_col is not None:
        required_cols.add(group_col)

    keep_tx_cols: List[str] = []
    dtype_map: Dict[str, object] = {}
    for col in preview.columns:
        miss_frac = float(preview[col].isna().mean())
        if col in required_cols or miss_frac <= max_missing_fraction:
            keep_tx_cols.append(col)
            if col == "isFraud":
                dtype_map[col] = np.int8
            elif col == "TransactionID":
                dtype_map[col] = np.int64
            elif col == "TransactionDT":
                dtype_map[col] = np.float64
            elif pd.api.types.is_numeric_dtype(preview[col]):
                dtype_map[col] = np.float32
            else:
                dtype_map[col] = "object"
    del preview

    df = pd.read_csv(
        transaction_csv,
        usecols=keep_tx_cols,
        dtype=dtype_map,
        nrows=max_rows if (max_rows is not None and max_rows > 0) else None,
    )

    if identity_csv is not None and max_missing_fraction > 0.76:
        id_preview = pd.read_csv(identity_csv, nrows=5000)
        id_dtypes: Dict[str, object] = {"TransactionID": np.int64}
        id_cols = ["TransactionID"]
        for col in id_preview.columns:
            if col == "TransactionID":
                continue
            if float(id_preview[col].isna().mean()) <= max_missing_fraction:
                id_cols.append(col)
                id_dtypes[col] = np.float32 if pd.api.types.is_numeric_dtype(id_preview[col]) else "object"
        del id_preview
        if len(id_cols) > 1:
            id_df = pd.read_csv(identity_csv, usecols=id_cols, dtype=id_dtypes)
            df = df.merge(id_df, on="TransactionID", how="left")
            del id_df

    df.sort_values("TransactionDT", kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)

    timestamps = df["TransactionDT"].to_numpy(dtype=np.float64)
    labels = df["isFraud"].to_numpy(dtype=np.int64)
    amounts = df["TransactionAmt"].fillna(0.0).to_numpy(dtype=np.float32)

    if group_col is not None and group_col in df.columns:
        natural_groups = df[group_col].fillna("OTHER").astype(str).to_numpy()
    else:
        natural_groups = None

    drop_cols = [c for c in ("TransactionID", "TransactionDT", "isFraud") if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)
    return FraudDatasetBundle(
        name="ieee_cis",
        features=df,
        labels=labels,
        timestamps=timestamps,
        amounts=amounts,
        natural_groups=natural_groups,
    )


def generate_synthetic_fraud_dataset(
    n_samples: int = 6000,
    n_features: int = 30,
    fraud_rate: float = 0.03,
    seed: int = 42,
) -> FraudDatasetBundle:
    rng = np.random.default_rng(seed)
    timestamps = np.sort(rng.uniform(0.0, 172800.0, size=n_samples))
    time_norm = timestamps / 172800.0

    group_names = np.array(["W", "C", "R", "H", "S"])
    group_probs = np.array([0.40, 0.20, 0.16, 0.14, 0.10])
    group_ids = rng.choice(len(group_names), size=n_samples, p=group_probs)
    natural_groups = group_names[group_ids]

    group_shifts = rng.normal(0.0, 0.45, size=(len(group_names), n_features))
    x_num = rng.normal(0.0, 1.0, size=(n_samples, n_features)) + group_shifts[group_ids]

    signal_weights = np.zeros(n_features, dtype=np.float64)
    signal_weights[:8] = np.array([1.3, -1.1, 0.9, -0.8, 1.0, -0.7, 0.6, 0.8])
    drift_weights = np.zeros(n_features, dtype=np.float64)
    drift_weights[8:12] = np.array([0.8, -0.7, 0.6, -0.5])

    amounts = np.exp(rng.normal(3.6, 1.1, size=n_samples)).astype(np.float32)
    amount_z = (np.log1p(amounts) - 3.6) / 1.1

    group_risk = np.array([-0.2, 0.5, 0.1, -0.3, 0.4])[group_ids]
    linear_score = (
        x_num @ signal_weights
        + (time_norm[:, None] * (x_num @ drift_weights)[:, None]).ravel()
        + 0.45 * amount_z
        + group_risk
        + rng.normal(0.0, 0.6, size=n_samples)
    )
    threshold = np.quantile(linear_score, 1.0 - fraud_rate)
    labels = (linear_score >= threshold).astype(np.int64)

    col_names = [f"V{idx + 1}" for idx in range(n_features)]
    feature_df = pd.DataFrame(x_num.astype(np.float32), columns=col_names)
    feature_df["Amount"] = amounts
    feature_df["ProductCD"] = natural_groups

    return FraudDatasetBundle(
        name="synthetic",
        features=feature_df,
        labels=labels,
        timestamps=timestamps,
        amounts=amounts,
        natural_groups=natural_groups,
    )


def temporal_train_val_test_split(
    bundle: FraudDatasetBundle,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(bundle.timestamps, kind="mergesort")
    n_total = len(order)
    train_end = int(n_total * train_ratio)
    val_end = int(n_total * (train_ratio + val_ratio))
    train_idx = order[:train_end]
    val_idx = order[train_end:val_end]
    test_idx = order[val_end:]
    return train_idx, val_idx, test_idx


def partition_dirichlet(
    labels: np.ndarray,
    num_clients: int = 5,
    beta: float = 0.5,
    seed: int = 42,
    min_samples_per_client: int = 20,
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    n_samples = len(labels)
    for _ in range(30):
        client_buckets: List[List[int]] = [[] for _ in range(num_clients)]
        for cls in np.unique(labels):
            cls_indices = np.where(labels == cls)[0]
            rng.shuffle(cls_indices)
            proportions = rng.dirichlet(np.full(num_clients, beta))
            cut_points = (np.cumsum(proportions) * len(cls_indices)).astype(int)[:-1]
            splits = np.split(cls_indices, cut_points)
            for cid, part in enumerate(splits):
                client_buckets[cid].extend(part.tolist())
        if all(len(bucket) >= min_samples_per_client for bucket in client_buckets):
            return [np.array(sorted(bucket), dtype=np.int64) for bucket in client_buckets]

    shuffled = np.arange(n_samples)
    rng.shuffle(shuffled)
    return [np.sort(chunk).astype(np.int64) for chunk in np.array_split(shuffled, num_clients)]


def partition_by_natural_attribute(
    groups: np.ndarray,
    num_clients: int = 5,
) -> List[np.ndarray]:
    unique_groups, counts = np.unique(groups, return_counts=True)
    sorted_groups = unique_groups[np.argsort(-counts)]
    client_buckets: List[List[int]] = [[] for _ in range(num_clients)]
    for idx, grp in enumerate(sorted_groups):
        target_client = idx % num_clients
        matching = np.where(groups == grp)[0].tolist()
        client_buckets[target_client].extend(matching)
    return [np.array(sorted(bucket), dtype=np.int64) for bucket in client_buckets if len(bucket) > 0]


def build_client_splits(
    bundle: FraudDatasetBundle,
    num_clients: int = 5,
    partition_mode: str = "dirichlet",
    beta: float = 0.5,
    seed: int = 42,
) -> Tuple[List[ClientDataSplit], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    train_idx, val_idx, test_idx = temporal_train_val_test_split(bundle)

    if partition_mode == "natural" and bundle.natural_groups is not None:
        train_rel_parts = partition_by_natural_attribute(bundle.natural_groups[train_idx], num_clients)
        val_rel_parts = partition_by_natural_attribute(bundle.natural_groups[val_idx], num_clients)
    else:
        train_rel_parts = partition_dirichlet(bundle.labels[train_idx], num_clients=num_clients, beta=beta, seed=seed)
        val_rel_parts = partition_dirichlet(
            bundle.labels[val_idx],
            num_clients=num_clients,
            beta=beta,
            seed=seed + 1000,
            min_samples_per_client=5,
        )

    test_df = bundle.features.iloc[test_idx]
    y_test_global = bundle.labels[test_idx]
    amt_test_global = bundle.amounts[test_idx]

    splits: List[ClientDataSplit] = []
    for cid in range(len(train_rel_parts)):
        c_train_idx = train_idx[train_rel_parts[cid]]
        c_val_idx = val_idx[val_rel_parts[cid % len(val_rel_parts)]]

        preprocessor = LocalClientPreprocessor()
        x_train = preprocessor.fit_transform(bundle.features.iloc[c_train_idx])
        x_val = preprocessor.transform(bundle.features.iloc[c_val_idx])
        x_test = preprocessor.transform(test_df)

        splits.append(
            ClientDataSplit(
                client_id=cid,
                x_train=x_train,
                y_train=bundle.labels[c_train_idx],
                amt_train=bundle.amounts[c_train_idx],
                x_val=x_val,
                y_val=bundle.labels[c_val_idx],
                amt_val=bundle.amounts[c_val_idx],
                x_test=x_test,
                y_test=y_test_global,
                amt_test=amt_test_global,
                preprocessor=preprocessor,
            )
        )

    return splits, (train_idx, val_idx, test_idx)


class SharedPrivacyPreservingPreprocessor:
    def __init__(
        self,
        clip_bound: float = 10.0,
        dp_sigma: float = 0.05,
        seed: int = 42,
    ):
        self.clip_bound = float(clip_bound)
        self.dp_sigma = float(dp_sigma)
        self.seed = int(seed)
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.feature_names: List[str] = []
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None

    def _encode_raw_matrix(self, df: pd.DataFrame) -> np.ndarray:
        cols: List[np.ndarray] = []
        for col in self.numeric_cols:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            vals = np.clip(np.arcsinh(vals), -self.clip_bound, self.clip_bound)
            cols.append(vals)
        for col in self.categorical_cols:
            series = df[col].fillna("__MISSING__").astype(str)
            hashed = np.array(
                [((zlib.crc32(f"{col}={v}".encode("utf-8")) % 2048) / 1024.0) - 1.0 for v in series],
                dtype=np.float32,
            )
            cols.append(hashed)
        out = np.empty((len(df), len(cols)), dtype=np.float32)
        for idx, col_arr in enumerate(cols):
            out[:, idx] = col_arr
        return out

    def fit_federated(self, client_dfs: List[pd.DataFrame]) -> "SharedPrivacyPreservingPreprocessor":
        ref = client_dfs[0]
        self.numeric_cols = [c for c in ref.columns if pd.api.types.is_numeric_dtype(ref[c])]
        self.categorical_cols = [c for c in ref.columns if c not in self.numeric_cols]
        self.feature_names = self.numeric_cols + self.categorical_cols

        rng = np.random.default_rng(self.seed)
        total_n = 0.0
        sum_x = None
        sum_x2 = None
        for cdf in client_dfs:
            mat = self._encode_raw_matrix(cdf)
            n_k = float(len(mat))
            if n_k == 0.0:
                continue
            noisy_sum = mat.sum(axis=0, dtype=np.float64) + rng.normal(0.0, self.dp_sigma * self.clip_bound, size=mat.shape[1])
            noisy_sq = np.square(mat, dtype=np.float32).sum(axis=0, dtype=np.float64) + rng.normal(
                0.0, self.dp_sigma * (self.clip_bound ** 2), size=mat.shape[1]
            )
            sum_x = noisy_sum if sum_x is None else (sum_x + noisy_sum)
            sum_x2 = noisy_sq if sum_x2 is None else (sum_x2 + noisy_sq)
            total_n += n_k

        global_mean = sum_x / max(total_n, 1.0)
        global_var = np.maximum((sum_x2 / max(total_n, 1.0)) - np.square(global_mean), 1e-4)
        self.means = global_mean.astype(np.float32)
        self.stds = np.sqrt(global_var).astype(np.float32)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        raw = self._encode_raw_matrix(df)
        raw -= self.means
        raw /= self.stds
        np.nan_to_num(raw, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return raw


def build_shared_client_splits(
    bundle: FraudDatasetBundle,
    num_clients: int = 5,
    partition_mode: str = "natural",
    beta: float = 0.5,
    seed: int = 42,
    dp_sigma: float = 0.05,
) -> Tuple[List[ClientDataSplit], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    train_idx, val_idx, test_idx = temporal_train_val_test_split(bundle)
    if partition_mode == "natural" and bundle.natural_groups is not None:
        train_rel_parts = partition_by_natural_attribute(bundle.natural_groups[train_idx], num_clients)
        val_rel_parts = partition_by_natural_attribute(bundle.natural_groups[val_idx], num_clients)
    else:
        train_rel_parts = partition_dirichlet(bundle.labels[train_idx], num_clients=num_clients, beta=beta, seed=seed)
        val_rel_parts = partition_dirichlet(
            bundle.labels[val_idx],
            num_clients=num_clients,
            beta=beta,
            seed=seed + 1000,
            min_samples_per_client=5,
        )

    client_train_dfs = [bundle.features.iloc[train_idx[part]] for part in train_rel_parts]
    shared_prep = SharedPrivacyPreservingPreprocessor(dp_sigma=dp_sigma, seed=seed).fit_federated(client_train_dfs)

    test_df = bundle.features.iloc[test_idx]
    x_test_shared = shared_prep.transform(test_df)
    y_test_global = bundle.labels[test_idx]
    amt_test_global = bundle.amounts[test_idx]

    splits: List[ClientDataSplit] = []
    for cid in range(len(train_rel_parts)):
        c_train_idx = train_idx[train_rel_parts[cid]]
        c_val_idx = val_idx[val_rel_parts[cid % len(val_rel_parts)]]
        splits.append(
            ClientDataSplit(
                client_id=cid,
                x_train=shared_prep.transform(bundle.features.iloc[c_train_idx]),
                y_train=bundle.labels[c_train_idx],
                amt_train=bundle.amounts[c_train_idx],
                x_val=shared_prep.transform(bundle.features.iloc[c_val_idx]),
                y_val=bundle.labels[c_val_idx],
                amt_val=bundle.amounts[c_val_idx],
                x_test=x_test_shared,
                y_test=y_test_global,
                amt_test=amt_test_global,
                preprocessor=shared_prep,
            )
        )
    return splits, (train_idx, val_idx, test_idx)


def summarize_client_folds(splits: List[ClientDataSplit]) -> List[Dict[str, float]]:
    summary: List[Dict[str, float]] = []
    for sp in splits:
        summary.append(
            {
                "client_id": int(sp.client_id),
                "train_rows": int(len(sp.y_train)),
                "train_frauds": int(sp.y_train.sum()),
                "train_fraud_rate_pct": float(sp.y_train.mean() * 100.0) if len(sp.y_train) else 0.0,
                "val_rows": int(len(sp.y_val)),
                "val_frauds": int(sp.y_val.sum()),
                "test_rows": int(len(sp.y_test)),
                "test_frauds": int(sp.y_test.sum()),
            }
        )
    return summary
