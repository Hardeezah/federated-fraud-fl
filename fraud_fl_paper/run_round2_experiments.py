import argparse
import ctypes
import gc
import json
import os
import time
from typing import Any, Dict, List
import numpy as np
import torch

from fraud_fl_paper.data_pipeline import (
    FraudDatasetBundle,
    LocalClientPreprocessor,
    build_client_splits,
    build_shared_client_splits,
    load_ieee_cis_dataset,
    load_ulb_dataset,
    summarize_client_folds,
    temporal_train_val_test_split,
)
from fraud_fl_paper.federated import (
    FederatedConfig,
    compute_per_client_dp_accounting,
    evaluate_per_client_models,
    predict_probabilities,
    run_federated_training,
    run_isolated_clients_mlp,
)
from fraud_fl_paper.metrics_and_privacy import (
    compute_confidence_interval,
    compute_fraud_metrics,
    run_calibrated_lira_attack,
    run_gradient_inversion_update_audit,
    run_paired_significance_tests,
    select_local_threshold,
)
from fraud_fl_paper.models import FraudMLP


def aggregate_seed_runs(runs: List[Dict[str, float]]) -> Dict[str, float]:
    keys = list(runs[0].keys())
    summary: Dict[str, float] = {}
    for key in keys:
        vals = [float(r[key]) for r in runs]
        mean_val, half_ci = compute_confidence_interval(vals)
        summary[f"{key}_mean"] = mean_val
        summary[f"{key}_ci95"] = half_ci
    return summary


def release_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def load_json_checkpoint(path: str) -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_unconfounded_bn_and_dp_controls(
    bundle: FraudDatasetBundle,
    seeds: List[int],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    out_path: str,
    results: Dict[str, Any],
) -> Dict[str, Any]:
    variants = [
        ("fedprox_focal_bn_drop", dict(algorithm="fedprox", use_batchnorm=True, dropout=0.2, fedbn_local_bn=False, clip_without_noise=False, target_epsilon=float("inf"))),
        ("fedprox_focal_fedbn", dict(algorithm="fedprox", use_batchnorm=True, dropout=0.2, fedbn_local_bn=True, clip_without_noise=False, target_epsilon=float("inf"))),
        ("fedprox_focal_no_bn_no_drop", dict(algorithm="fedprox", use_batchnorm=False, dropout=0.0, fedbn_local_bn=False, clip_without_noise=False, target_epsilon=float("inf"))),
        ("fedprox_focal_no_bn_clip_only", dict(algorithm="fedprox", use_batchnorm=False, dropout=0.0, fedbn_local_bn=False, clip_without_noise=True, target_epsilon=float("inf"))),
        ("fedprox_focal_norm_alpha_no_bn", dict(algorithm="fedprox", use_batchnorm=False, dropout=0.0, fedbn_local_bn=False, clip_without_noise=False, normalized_alpha=True, target_epsilon=float("inf"))),
        ("dp_fedprox_eps8_no_bn", dict(algorithm="dp_fedprox", use_batchnorm=False, dropout=0.0, fedbn_local_bn=False, clip_without_noise=False, target_epsilon=8.0)),
    ]
    partial = results.setdefault("_stage1_partial", {})
    runs_by_variant: Dict[str, List[Dict[str, float]]] = {label: list(partial.get(label, [])) for label, _ in variants}
    done_seeds = min(len(runs_by_variant[label]) for label, _ in variants)
    for seed_idx, seed in enumerate(seeds):
        if seed_idx < done_seeds:
            continue
        t0 = time.perf_counter()
        splits, _ = build_client_splits(bundle, num_clients=5, partition_mode="dirichlet", beta=0.5, seed=seed)
        for label, params in variants:
            cfg = FederatedConfig(
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                mu=0.01,
                use_focal=True,
                seed=seed,
                **params,
            )
            model, client_models, metrics = run_federated_training(splits, cfg, device)
            runs_by_variant[label].append(metrics)
            del model, client_models
            release_memory()
        del splits
        release_memory()
        results["_stage1_partial"] = runs_by_variant
        save_json_checkpoint(out_path, results)
        print(f"    [controls seed={seed}] done in {time.perf_counter()-t0:.1f}s | no_bn={runs_by_variant['fedprox_focal_no_bn_no_drop'][-1]['pr_auc']:.4f} | fedbn={runs_by_variant['fedprox_focal_fedbn'][-1]['pr_auc']:.4f} | dp8={runs_by_variant['dp_fedprox_eps8_no_bn'][-1]['pr_auc']:.4f}", flush=True)
    out: Dict[str, Any] = {
        "summary": {label: aggregate_seed_runs(runs_by_variant[label]) for label, _ in variants},
        "per_seed_pr_auc": {label: [float(m["pr_auc"]) for m in runs_by_variant[label]] for label, _ in variants},
    }
    out["significance_vs_bn_free_ref"] = run_paired_significance_tests(
        out["per_seed_pr_auc"],
        reference_method="fedprox_focal_no_bn_no_drop",
    )
    results.pop("_stage1_partial", None)
    return out


def run_lira_and_gradient_inversion_audit(
    splits: List[Any],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> Dict[str, Any]:
    ref_split = splits[0]
    rng = np.random.default_rng(42)
    n_eval = min(len(ref_split.y_train), len(ref_split.y_test), 2000)
    m_idx = rng.choice(len(ref_split.y_train), size=n_eval, replace=False)
    nm_idx = rng.choice(len(ref_split.y_test), size=n_eval, replace=False)
    x_m, y_m = ref_split.x_train[m_idx], ref_split.y_train[m_idx]
    x_nm, y_nm = ref_split.x_test[nm_idx], ref_split.y_test[nm_idx]

    shadow_seeds = [100, 101, 102]

    lira_results: Dict[str, Any] = {}
    dp_accounting_by_eps: Dict[str, Any] = {}
    for eps_label, alg, eps_val in [
        ("inf_no_bn", "fedprox", float("inf")),
        ("eps_8", "dp_fedprox", 8.0),
        ("eps_3", "dp_fedprox", 3.0),
        ("eps_1", "dp_fedprox", 1.0),
    ]:
        cfg = FederatedConfig(
            algorithm=alg,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            mu=0.01,
            use_focal=True,
            use_batchnorm=False,
            dropout=0.0,
            target_epsilon=eps_val,
            seed=42,
        )
        dp_accounting_by_eps[eps_label] = compute_per_client_dp_accounting(splits, cfg)
        target_model, _, _ = run_federated_training(splits, cfg, device)
        target_m_probs = predict_probabilities(target_model, x_m, device)
        target_nm_probs = predict_probabilities(target_model, x_nm, device)
        del target_model
        release_memory()

        sh_m_probs = []
        sh_nm_probs = []
        shadow_splits = splits[1:]
        for sh_idx, _sh_seed in enumerate(shadow_seeds):
            sh_cfg = FederatedConfig(
                algorithm=alg,
                rounds=max(4, rounds // 2),
                local_epochs=1,
                batch_size=batch_size,
                learning_rate=learning_rate,
                mu=0.01,
                use_focal=True,
                use_batchnorm=False,
                dropout=0.0,
                target_epsilon=eps_val,
                seed=200 + sh_idx,
            )
            sh_model, _, _ = run_federated_training(shadow_splits, sh_cfg, device)
            sh_m_probs.append(predict_probabilities(sh_model, x_m, device))
            sh_nm_probs.append(predict_probabilities(sh_model, x_nm, device))
            del sh_model
            release_memory()

        lira_results[eps_label] = run_calibrated_lira_attack(
            target_m_probs,
            target_nm_probs,
            y_m,
            y_nm,
            sh_m_probs,
            sh_nm_probs,
        )
        print(f"    [lira {eps_label}] auc={lira_results[eps_label]['lira_roc_auc']:.4f} tpr@1%={lira_results[eps_label]['lira_tpr_at_1pct_fpr']:.4f}", flush=True)

    inv_batch_n = 8
    fraud_idx = np.where(ref_split.y_train == 1)[0]
    legit_idx = np.where(ref_split.y_train == 0)[0]
    chosen = np.concatenate([fraud_idx[:2], legit_idx[: inv_batch_n - min(2, len(fraud_idx))]])
    x_inv = ref_split.x_train[chosen]
    y_inv = ref_split.y_train[chosen]
    input_dim = x_inv.shape[1]

    def fresh_model():
        torch.manual_seed(42)
        return FraudMLP(input_dim=input_dim, use_batchnorm=False, dropout=0.0)

    sig_8 = float(np.mean([r["sigma_k"] for r in dp_accounting_by_eps["eps_8"]]))
    sig_3 = float(np.mean([r["sigma_k"] for r in dp_accounting_by_eps["eps_3"]]))
    sig_1 = float(np.mean([r["sigma_k"] for r in dp_accounting_by_eps["eps_1"]]))
    grad_inversion = {
        "no_dp": run_gradient_inversion_update_audit(fresh_model, x_inv, y_inv, dp_noise_multiplier=0.0, steps=150),
        "dp_eps8": run_gradient_inversion_update_audit(fresh_model, x_inv, y_inv, dp_noise_multiplier=sig_8, steps=150),
        "dp_eps3": run_gradient_inversion_update_audit(fresh_model, x_inv, y_inv, dp_noise_multiplier=sig_3, steps=150),
        "dp_eps1": run_gradient_inversion_update_audit(fresh_model, x_inv, y_inv, dp_noise_multiplier=sig_1, steps=150),
    }

    return {
        "lira": lira_results,
        "gradient_inversion": grad_inversion,
        "dp_accounting": dp_accounting_by_eps,
    }


def run_per_client_and_shared_preprocessing(
    bundle: FraudDatasetBundle,
    partition_mode: str,
    seeds: List[int],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    out_path: str,
    results: Dict[str, Any],
) -> Dict[str, Any]:
    partial = results.setdefault("_stage3_partial", {})
    if "fold_summary" in partial:
        fold_summary = partial["fold_summary"]
        num_clients = len(fold_summary)
    else:
        ref_splits, _ = build_client_splits(bundle, num_clients=5, partition_mode=partition_mode, beta=0.5, seed=42)
        fold_summary = summarize_client_folds(ref_splits)
        num_clients = len(ref_splits)
        del ref_splits
        release_memory()
        partial["fold_summary"] = fold_summary

    per_client_iso: Dict[int, List[float]] = {c: list(partial.get("per_client_iso", {}).get(str(c), [])) for c in range(num_clients)}
    per_client_fedavg: Dict[int, List[float]] = {c: list(partial.get("per_client_fedavg", {}).get(str(c), [])) for c in range(num_clients)}
    per_client_fedprox_nobn: Dict[int, List[float]] = {c: list(partial.get("per_client_fedprox_nobn", {}).get(str(c), [])) for c in range(num_clients)}

    shared_fedavg_runs = list(partial.get("shared_fedavg_runs", []))
    shared_fedprox_nobn_runs = list(partial.get("shared_fedprox_nobn_runs", []))
    local_fedavg_runs = list(partial.get("local_fedavg_runs", []))
    local_fedprox_nobn_runs = list(partial.get("local_fedprox_nobn_runs", []))
    done_seeds = len(shared_fedprox_nobn_runs)

    for seed_idx, seed in enumerate(seeds):
        if seed_idx < done_seeds:
            continue
        local_splits, _ = build_client_splits(bundle, num_clients=5, partition_mode=partition_mode, beta=0.5, seed=seed)
        iso_models, _ = run_isolated_clients_mlp(
            local_splits,
            FederatedConfig(algorithm="isolated", rounds=rounds, local_epochs=local_epochs, batch_size=batch_size, learning_rate=learning_rate, use_focal=True, seed=seed),
            device,
        )
        for cm in evaluate_per_client_models(iso_models, local_splits, device):
            per_client_iso[cm["client_id"]].append(float(cm["pr_auc"]))
        del iso_models
        release_memory()

        fa_g, fa_models, fa_m = run_federated_training(
            local_splits,
            FederatedConfig(algorithm="fedavg", rounds=rounds, local_epochs=local_epochs, batch_size=batch_size, learning_rate=learning_rate, use_focal=False, seed=seed),
            device,
        )
        local_fedavg_runs.append(fa_m)
        for cm in evaluate_per_client_models(fa_models, local_splits, device):
            per_client_fedavg[cm["client_id"]].append(float(cm["pr_auc"]))
        del fa_g, fa_models
        release_memory()

        fp_g, fp_models, fp_m = run_federated_training(
            local_splits,
            FederatedConfig(algorithm="fedprox", rounds=rounds, local_epochs=local_epochs, batch_size=batch_size, learning_rate=learning_rate, mu=0.01, use_focal=True, use_batchnorm=False, dropout=0.0, seed=seed),
            device,
        )
        local_fedprox_nobn_runs.append(fp_m)
        for cm in evaluate_per_client_models(fp_models, local_splits, device):
            per_client_fedprox_nobn[cm["client_id"]].append(float(cm["pr_auc"]))
        del fp_g, fp_models, local_splits
        release_memory()

        shared_splits, _ = build_shared_client_splits(bundle, num_clients=5, partition_mode=partition_mode, beta=0.5, seed=seed)
        sfa_g, sfa_ms, sfa_m = run_federated_training(
            shared_splits,
            FederatedConfig(algorithm="fedavg", rounds=rounds, local_epochs=local_epochs, batch_size=batch_size, learning_rate=learning_rate, use_focal=False, seed=seed),
            device,
        )
        shared_fedavg_runs.append(sfa_m)
        del sfa_g, sfa_ms
        release_memory()

        sfp_g, sfp_ms, sfp_m = run_federated_training(
            shared_splits,
            FederatedConfig(algorithm="fedprox", rounds=rounds, local_epochs=local_epochs, batch_size=batch_size, learning_rate=learning_rate, mu=0.01, use_focal=True, use_batchnorm=False, dropout=0.0, seed=seed),
            device,
        )
        shared_fedprox_nobn_runs.append(sfp_m)
        del sfp_g, sfp_ms, shared_splits
        release_memory()
        results["_stage3_partial"] = {
            "fold_summary": fold_summary,
            "per_client_iso": {str(k): v for k, v in per_client_iso.items()},
            "per_client_fedavg": {str(k): v for k, v in per_client_fedavg.items()},
            "per_client_fedprox_nobn": {str(k): v for k, v in per_client_fedprox_nobn.items()},
            "local_fedavg_runs": local_fedavg_runs,
            "local_fedprox_nobn_runs": local_fedprox_nobn_runs,
            "shared_fedavg_runs": shared_fedavg_runs,
            "shared_fedprox_nobn_runs": shared_fedprox_nobn_runs,
        }
        save_json_checkpoint(out_path, results)
        print(f"    [stage3 seed={seed}] done", flush=True)

    results.pop("_stage3_partial", None)
    per_client_summary = []
    for cid in range(num_clients):
        iso_mean, iso_ci = compute_confidence_interval(per_client_iso[cid])
        fa_mean, fa_ci = compute_confidence_interval(per_client_fedavg[cid])
        fp_mean, fp_ci = compute_confidence_interval(per_client_fedprox_nobn[cid])
        per_client_summary.append(
            {
                "client_id": cid,
                "train_rows": fold_summary[cid]["train_rows"],
                "train_frauds": fold_summary[cid]["train_frauds"],
                "val_frauds": fold_summary[cid]["val_frauds"],
                "isolated_pr_auc_mean": iso_mean,
                "isolated_pr_auc_ci95": iso_ci,
                "fedavg_pr_auc_mean": fa_mean,
                "fedavg_pr_auc_ci95": fa_ci,
                "fedprox_nobn_pr_auc_mean": fp_mean,
                "fedprox_nobn_pr_auc_ci95": fp_ci,
            }
        )

    return {
        "partition_mode": partition_mode,
        "fold_summary": fold_summary,
        "per_client_pr_auc": per_client_summary,
        "local_vs_shared_preprocessing": {
            "local_fedavg_bce": aggregate_seed_runs(local_fedavg_runs),
            "shared_dp_fedavg_bce": aggregate_seed_runs(shared_fedavg_runs),
            "local_fedprox_focal_no_bn": aggregate_seed_runs(local_fedprox_nobn_runs),
            "shared_dp_fedprox_focal_no_bn": aggregate_seed_runs(shared_fedprox_nobn_runs),
        },
    }


def run_scaffold_tuning_audit(
    bundle: FraudDatasetBundle,
    partition_mode: str,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    splits, _ = build_client_splits(bundle, num_clients=5, partition_mode=partition_mode, beta=0.5, seed=42)
    grid = [
        ("sgd_lr0.05", "sgd", 0.05),
        ("sgd_lr0.15", "sgd", 0.15),
        ("sgd_lr0.30", "sgd", 0.30),
        ("adam_lr0.002", "adam", 0.002),
    ]
    results = {}
    for label, opt_name, lr_val in grid:
        cfg = FederatedConfig(
            algorithm="scaffold",
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=0.002,
            use_focal=True,
            scaffold_optimizer=opt_name,
            scaffold_lr=lr_val,
            seed=42,
        )
        _, _, m = run_federated_training(splits, cfg, device)
        results[label] = {
            "optimizer": opt_name,
            "lr": lr_val,
            "pr_auc": float(m["pr_auc"]),
            "f1": float(m["f1"]),
            "cost_savings_ratio": float(m["cost_savings_ratio"]),
        }
    return results


def run_five_seed_drift_refresh(
    bundle: FraudDatasetBundle,
    partition_mode: str,
    seeds: List[int],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> Dict[str, Any]:
    early_scores = []
    static_late_scores = []
    refreshed_late_scores = []

    for seed in seeds:
        splits, _ = build_client_splits(bundle, num_clients=5, partition_mode=partition_mode, beta=0.5, seed=seed)
        cfg = FederatedConfig(
            algorithm="fedprox",
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            mu=0.01,
            use_focal=True,
            use_batchnorm=False,
            dropout=0.0,
            seed=seed,
        )
        model, _, _ = run_federated_training(splits, cfg, device)
        ref_split = splits[0]
        mid = len(ref_split.y_test) // 2
        val_probs = predict_probabilities(model, ref_split.x_val, device)
        thresh = select_local_threshold(ref_split.y_val, val_probs, mode="f1")

        early_m = compute_fraud_metrics(
            ref_split.y_test[:mid],
            predict_probabilities(model, ref_split.x_test[:mid], device),
            ref_split.amt_test[:mid],
            thresh,
        )
        late_static_m = compute_fraud_metrics(
            ref_split.y_test[mid:],
            predict_probabilities(model, ref_split.x_test[mid:], device),
            ref_split.amt_test[mid:],
            thresh,
        )

        ref_x_late = ref_split.x_test[mid:].copy()
        ref_y_late = ref_split.y_test[mid:].copy()
        ref_amt_late = ref_split.amt_test[mid:].copy()
        del model
        release_memory()

        refresh_splits = []
        while splits:
            sp = splits.pop(0)
            refresh_splits.append(
                type(sp)(
                    client_id=sp.client_id,
                    x_train=np.vstack([sp.x_train, sp.x_val]),
                    y_train=np.concatenate([sp.y_train, sp.y_val]),
                    amt_train=np.concatenate([sp.amt_train, sp.amt_val]),
                    x_val=sp.x_test[:mid],
                    y_val=sp.y_test[:mid],
                    amt_val=sp.amt_test[:mid],
                    x_test=sp.x_test[mid:],
                    y_test=sp.y_test[mid:],
                    amt_test=sp.amt_test[mid:],
                    preprocessor=sp.preprocessor,
                )
            )
            del sp
        release_memory()
        refreshed_model, _, _ = run_federated_training(
            refresh_splits,
            FederatedConfig(
                algorithm="fedprox",
                rounds=max(3, rounds // 2),
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                mu=0.01,
                use_focal=True,
                use_batchnorm=False,
                dropout=0.0,
                seed=seed,
            ),
            device,
        )
        late_refreshed_m = compute_fraud_metrics(
            ref_y_late,
            predict_probabilities(refreshed_model, ref_x_late, device),
            ref_amt_late,
            thresh,
        )
        early_scores.append(float(early_m["pr_auc"]))
        static_late_scores.append(float(late_static_m["pr_auc"]))
        refreshed_late_scores.append(float(late_refreshed_m["pr_auc"]))
        del refresh_splits, refreshed_model, ref_x_late, ref_y_late, ref_amt_late
        release_memory()
        print(f"    [drift seed={seed}] early={early_scores[-1]:.4f} static={static_late_scores[-1]:.4f} refreshed={refreshed_late_scores[-1]:.4f}", flush=True)

    e_m, e_ci = compute_confidence_interval(early_scores)
    s_m, s_ci = compute_confidence_interval(static_late_scores)
    r_m, r_ci = compute_confidence_interval(refreshed_late_scores)
    sig = run_paired_significance_tests(
        {"static_late": static_late_scores, "refreshed_late": refreshed_late_scores},
        reference_method="refreshed_late",
    )
    return {
        "model": "fedprox_focal_no_bn",
        "partition_mode": partition_mode,
        "early_pr_auc_mean": e_m,
        "early_pr_auc_ci95": e_ci,
        "static_late_pr_auc_mean": s_m,
        "static_late_pr_auc_ci95": s_ci,
        "refreshed_late_pr_auc_mean": r_m,
        "refreshed_late_pr_auc_ci95": r_ci,
        "per_seed": {
            "early": early_scores,
            "static_late": static_late_scores,
            "refreshed_late": refreshed_late_scores,
        },
        "significance": sig,
    }


def run_fair_latency_and_calibration(
    bundle: FraudDatasetBundle,
    partition_mode: str,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    num_runs: int,
    device: torch.device,
) -> Dict[str, Any]:
    from fraud_fl_paper.quantization_and_latency import benchmark_fair_onnx_and_calibration
    from fraud_fl_paper.trees import run_centralized_gbdt

    splits, (tr_idx, va_idx, te_idx) = build_client_splits(
        bundle, num_clients=5, partition_mode=partition_mode, beta=0.5, seed=42
    )
    cent_prep = LocalClientPreprocessor()
    x_tr = cent_prep.fit_transform(bundle.features.iloc[tr_idx])
    x_va = cent_prep.transform(bundle.features.iloc[va_idx])
    x_te = cent_prep.transform(bundle.features.iloc[te_idx])
    y_tr = bundle.labels[tr_idx].copy()
    y_va = bundle.labels[va_idx].copy()
    y_te = bundle.labels[te_idx].copy()
    amt_te = bundle.amounts[te_idx].copy()
    raw_test_df = bundle.features.iloc[te_idx].copy()
    bundle.features = bundle.features.iloc[:0]
    release_memory()

    cfg = FederatedConfig(
        algorithm="fedprox",
        rounds=rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        mu=0.01,
        use_focal=True,
        use_batchnorm=False,
        dropout=0.0,
        seed=42,
    )
    model, _, _ = run_federated_training(splits, cfg, device)

    lgb_model, _ = run_centralized_gbdt(
        x_tr,
        y_tr,
        x_va,
        y_va,
        x_te,
        y_te,
        amt_te,
        seed=42,
    )
    del x_tr, x_va, x_te
    release_memory()
    ref_split = splits[0]
    return benchmark_fair_onnx_and_calibration(
        model=model,
        local_calib_x=ref_split.x_val,
        x_val=ref_split.x_val,
        y_val=ref_split.y_val,
        x_test=ref_split.x_test,
        y_test=ref_split.y_test,
        amt_test=ref_split.amt_test,
        lgb_model=lgb_model,
        raw_test_df=raw_test_df,
        preprocessor=ref_split.preprocessor,
        num_runs=num_runs,
    )


def execute_round2_dataset(
    dataset_name: str,
    data_dir: str,
    output_dir: str,
    seeds: List[int],
    rounds: int = 12,
    local_epochs: int = 2,
    batch_size: int = 2048,
    learning_rate: float = 0.002,
    latency_runs: int = 5000,
    stage: str = "all",
) -> Dict[str, Any]:
    torch.set_num_threads(2)
    device = torch.device("cpu")
    if dataset_name == "ulb":
        bundle = load_ulb_dataset(os.path.join(data_dir, "creditcard.csv"))
        main_partition = "dirichlet"
    else:
        bundle = load_ieee_cis_dataset(
            os.path.join(data_dir, "train_transaction.csv"),
            os.path.join(data_dir, "train_identity.csv"),
        )
        main_partition = "natural"

    out_path = os.path.join(output_dir, "round2_supplement.json")
    results: Dict[str, Any] = load_json_checkpoint(out_path)
    results["dataset"] = dataset_name
    results["seeds"] = seeds
    results["main_partition"] = main_partition

    def want(name: str) -> bool:
        return stage == "all" or stage == name

    if want("1") and "bn_unconfounded_controls" not in results:
        print(f"[{dataset_name}] 1/5 unconfounded BN/dropout/clipping/FedBN controls...", flush=True)
        results["bn_unconfounded_controls"] = run_unconfounded_bn_and_dp_controls(
            bundle, seeds, rounds, local_epochs, batch_size, learning_rate, device, out_path, results
        )
        save_json_checkpoint(out_path, results)
        release_memory()

    if want("2") and "privacy_audit_v2" not in results:
        print(f"[{dataset_name}] 2/5 calibrated LiRA + update gradient inversion + DP accounting...", flush=True)
        splits, _ = build_client_splits(bundle, num_clients=5, partition_mode="dirichlet", beta=0.5, seed=42)
        if stage == "2":
            del bundle
            release_memory()
        results["privacy_audit_v2"] = run_lira_and_gradient_inversion_audit(
            splits, rounds, local_epochs, batch_size, learning_rate, device
        )
        del splits
        save_json_checkpoint(out_path, results)
        release_memory()

    if want("3") and "per_client_and_preprocessing" not in results:
        print(f"[{dataset_name}] 3/5 per-client PR-AUC + shared DP preprocessing + SCAFFOLD tuning...", flush=True)
        results["per_client_and_preprocessing"] = run_per_client_and_shared_preprocessing(
            bundle, main_partition, seeds[:5], rounds, local_epochs, batch_size, learning_rate, device, out_path, results
        )
        results["scaffold_tuning"] = run_scaffold_tuning_audit(
            bundle, main_partition, rounds, local_epochs, batch_size, device
        )
        save_json_checkpoint(out_path, results)
        release_memory()

    if want("4") and "fair_latency_and_calibration" not in results:
        print(f"[{dataset_name}] 4/5 fair ONNX-LightGBM latency + throughput + local calibration...", flush=True)
        results["fair_latency_and_calibration"] = run_fair_latency_and_calibration(
            bundle, main_partition, rounds, local_epochs, batch_size, learning_rate, latency_runs, device
        )
        save_json_checkpoint(out_path, results)
        release_memory()

    if want("5") and "five_seed_drift" not in results:
        print(f"[{dataset_name}] 5/5 5-seed concept drift refresh...", flush=True)
        results["five_seed_drift"] = run_five_seed_drift_refresh(
            bundle, main_partition, seeds[:5], rounds, local_epochs, batch_size, learning_rate, device
        )
        save_json_checkpoint(out_path, results)
        release_memory()
    print(f"[{dataset_name}] Round-2 stage={stage} saved to {out_path}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ulb", "ieee_cis"], required=True)
    parser.add_argument("--data-dir", default="/home/dee/schorlarship/fraud_fl_paper/data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--latency-runs", type=int, default=5000)
    parser.add_argument("--stage", choices=["1", "2", "3", "4", "5", "all"], default="all")
    args = parser.parse_args()
    seeds = list(range(42, 42 + args.num_seeds))
    execute_round2_dataset(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seeds=seeds,
        latency_runs=args.latency_runs,
        stage=args.stage,
    )


if __name__ == "__main__":
    main()
