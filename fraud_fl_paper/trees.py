import importlib
import pickle
from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from fraud_fl_paper.data_pipeline import ClientDataSplit
from fraud_fl_paper.metrics_and_privacy import (
    compute_fraud_metrics,
    run_shadow_mia_attack,
    select_local_threshold,
)


def create_gbdt_classifier(seed: int) -> Tuple[Any, str]:
    try:
        lgb = importlib.import_module("lightgbm")
        model = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=seed,
            verbosity=-1,
            n_jobs=1,
        )
        return model, "lightgbm"
    except ImportError:
        model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=seed,
        )
        return model, "sklearn_hist_gbdt"


def run_centralized_gbdt(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    amt_test: np.ndarray,
    seed: int = 42,
) -> Tuple[Any, Dict[str, float]]:
    model, backend = create_gbdt_classifier(seed)
    model.fit(x_train, y_train)
    val_probs = model.predict_proba(x_val)[:, 1]
    thresh = select_local_threshold(y_val, val_probs, mode="f1")
    test_probs = model.predict_proba(x_test)[:, 1]
    metrics = compute_fraud_metrics(y_test, test_probs, amt_test, thresh)
    metrics["comm_mb_per_round"] = 0.0
    metrics["mia_roc_auc"] = run_shadow_mia_attack(
        model.predict_proba(x_train)[:, 1],
        test_probs,
        y_train,
        y_test,
        seed=seed,
    )
    metrics["backend"] = backend
    return model, metrics


def run_federated_tree_ensemble(
    client_splits: List[ClientDataSplit],
    seed: int = 42,
) -> Tuple[List[Any], Dict[str, float]]:
    local_models: List[Any] = []
    client_weights = np.array([len(s.y_train) for s in client_splits], dtype=np.float64)
    client_weights = client_weights / client_weights.sum()
    backend_name = "sklearn_hist_gbdt"
    serialized_bytes = 0

    for cid, split in enumerate(client_splits):
        model, backend_name = create_gbdt_classifier(seed + cid)
        if len(np.unique(split.y_train)) < 2:
            local_models.append(None)
            continue
        model.fit(split.x_train, split.y_train)
        serialized_bytes += len(pickle.dumps(model))
        local_models.append(model)

    def ensemble_predict(x_data: np.ndarray) -> np.ndarray:
        preds = np.zeros(len(x_data), dtype=np.float64)
        active_weight = 0.0
        for model, w in zip(local_models, client_weights):
            if model is None:
                continue
            preds += w * model.predict_proba(x_data)[:, 1]
            active_weight += w
        if active_weight <= 0.0:
            return preds
        return preds / active_weight

    per_client_metrics: List[Dict[str, float]] = []
    member_probs_all = []
    member_labels_all = []
    non_member_probs_all = []
    non_member_labels_all = []

    for split in client_splits:
        val_probs = ensemble_predict(split.x_val)
        thresh = select_local_threshold(split.y_val, val_probs, mode="f1")
        test_probs = ensemble_predict(split.x_test)
        per_client_metrics.append(compute_fraud_metrics(split.y_test, test_probs, split.amt_test, thresh))

        member_probs_all.append(ensemble_predict(split.x_train))
        member_labels_all.append(split.y_train)
        non_member_probs_all.append(test_probs)
        non_member_labels_all.append(split.y_test)

    aggregated = {
        key: float(np.mean([m[key] for m in per_client_metrics]))
        for key in per_client_metrics[0].keys()
    }
    aggregated["comm_mb_per_round"] = float(serialized_bytes / (1024.0 * 1024.0))
    aggregated["mia_roc_auc"] = run_shadow_mia_attack(
        np.concatenate(member_probs_all),
        np.concatenate(non_member_probs_all),
        np.concatenate(member_labels_all),
        np.concatenate(non_member_labels_all),
        seed=seed,
    )
    aggregated["backend"] = backend_name
    return local_models, aggregated
