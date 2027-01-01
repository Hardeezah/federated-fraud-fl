import argparse
import json
import os
import pickle
from typing import Any, Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from fraud_fl_paper.data_pipeline import (
    FraudDatasetBundle,
    LocalClientPreprocessor,
    build_client_splits,
    generate_synthetic_fraud_dataset,
    load_ieee_cis_dataset,
    load_ulb_dataset,
    temporal_train_val_test_split,
)
from fraud_fl_paper.federated import (
    FederatedConfig,
    predict_probabilities,
    run_centralized_mlp,
    run_federated_training,
    run_isolated_clients_mlp,
)
from fraud_fl_paper.metrics_and_privacy import (
    compute_confidence_interval,
    compute_fraud_metrics,
    select_local_threshold,
)
from fraud_fl_paper.models import FraudMLP
from fraud_fl_paper.quantization_and_latency import (
    benchmark_fp32_vs_local_int8,
    compute_local_feature_attributions,
)
from fraud_fl_paper.trees import run_centralized_gbdt, run_federated_tree_ensemble


def aggregate_seed_runs(run_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    numeric_keys = [
        "pr_auc",
        "f1",
        "fdr",
        "recall",
        "recall_at_1pct_fpr",
        "recall_at_01pct_fpr",
        "cost_savings_ratio",
        "ece",
        "comm_mb_per_round",
        "mia_roc_auc",
    ]
    summary: Dict[str, Any] = {}
    for key in numeric_keys:
        vals = [float(r[key]) for r in run_list if key in r]
        if vals:
            mean_val, ci95 = compute_confidence_interval(vals)
            summary[f"{key}_mean"] = mean_val
            summary[f"{key}_ci95"] = ci95
    return summary


def load_selected_bundle(dataset_name: str, data_dir: str, max_rows: int) -> FraudDatasetBundle:
    if dataset_name == "ulb":
        path = os.path.join(data_dir, "creditcard.csv")
        return load_ulb_dataset(path)
    if dataset_name == "ieee_cis":
        tx_path = os.path.join(data_dir, "train_transaction.csv")
        id_path = os.path.join(data_dir, "train_identity.csv")
        return load_ieee_cis_dataset(
            transaction_csv=tx_path,
            identity_csv=id_path if os.path.exists(id_path) else None,
            max_rows=max_rows if max_rows > 0 else None,
        )
    n_synth = max_rows if max_rows > 0 else 6000
    return generate_synthetic_fraud_dataset(n_samples=n_synth, n_features=30, fraud_rate=0.03, seed=42)


def run_experiment_1_main_comparison(
    bundle: FraudDatasetBundle,
    seeds: List[int],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    partition_mode: str,
    beta: float,
    device: torch.device,
) -> Dict[str, Any]:
    method_runs: Dict[str, List[Dict[str, Any]]] = {
        "centralized_gbdt": [],
        "centralized_mlp": [],
        "isolated_single_client": [],
        "fedavg": [],
        "fedprox_focal": [],
        "scaffold": [],
        "ditto": [],
        "federated_trees": [],
    }
    reference_model = None
    reference_gbdt = None
    reference_splits = None

    train_idx, val_idx, test_idx = temporal_train_val_test_split(bundle)
    central_prep = LocalClientPreprocessor()
    x_tr_c = central_prep.fit_transform(bundle.features.iloc[train_idx])
    x_va_c = central_prep.transform(bundle.features.iloc[val_idx])
    x_te_c = central_prep.transform(bundle.features.iloc[test_idx])
    y_tr_c = bundle.labels[train_idx]
    amt_tr_c = bundle.amounts[train_idx]
    y_va_c = bundle.labels[val_idx]
    y_te_c = bundle.labels[test_idx]
    amt_te_c = bundle.amounts[test_idx]

    for seed in seeds:
        client_splits, _ = build_client_splits(
            bundle,
            num_clients=5,
            partition_mode=partition_mode,
            beta=beta,
            seed=seed,
        )
        gbdt_model, gbdt_metrics = run_centralized_gbdt(
            x_tr_c, y_tr_c, x_va_c, y_va_c, x_te_c, y_te_c, amt_te_c, seed=seed
        )
        method_runs["centralized_gbdt"].append(gbdt_metrics)

        base_cfg = FederatedConfig(
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
        )
        _, cent_mlp_metrics = run_centralized_mlp(
            x_tr_c, y_tr_c, amt_tr_c, x_va_c, y_va_c, x_te_c, y_te_c, amt_te_c, base_cfg, device
        )
        method_runs["centralized_mlp"].append(cent_mlp_metrics)

        _, iso_metrics = run_isolated_clients_mlp(client_splits, base_cfg, device)
        method_runs["isolated_single_client"].append(iso_metrics)

        _, _, fedavg_metrics = run_federated_training(
            client_splits,
            FederatedConfig(
                algorithm="fedavg",
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                use_focal=False,
                seed=seed,
            ),
            device,
        )
        method_runs["fedavg"].append(fedavg_metrics)

        fp_model, _, fp_metrics = run_federated_training(
            client_splits,
            FederatedConfig(
                algorithm="fedprox",
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                mu=0.01,
                use_focal=True,
                seed=seed,
            ),
            device,
        )
        method_runs["fedprox_focal"].append(fp_metrics)

        _, _, scaf_metrics = run_federated_training(
            client_splits,
            FederatedConfig(
                algorithm="scaffold",
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                use_focal=True,
                seed=seed,
            ),
            device,
        )
        method_runs["scaffold"].append(scaf_metrics)

        _, _, ditto_metrics = run_federated_training(
            client_splits,
            FederatedConfig(
                algorithm="ditto",
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                use_focal=True,
                seed=seed,
            ),
            device,
        )
        method_runs["ditto"].append(ditto_metrics)

        _, ftree_metrics = run_federated_tree_ensemble(client_splits, seed=seed)
        method_runs["federated_trees"].append(ftree_metrics)
        print(
            f"  [Exp1 seed={seed}] GBDT={gbdt_metrics['pr_auc']:.4f} | CentMLP={cent_mlp_metrics['pr_auc']:.4f} | "
            f"FedAvg={fedavg_metrics['pr_auc']:.4f} | FedProx+Focal={fp_metrics['pr_auc']:.4f} | "
            f"SCAFFOLD={scaf_metrics['pr_auc']:.4f} | Ditto={ditto_metrics['pr_auc']:.4f} | "
            f"FedTrees={ftree_metrics['pr_auc']:.4f}",
            flush=True,
        )

        if reference_model is None:
            reference_model = fp_model
            reference_gbdt = gbdt_model
            reference_splits = client_splits

    summary = {name: aggregate_seed_runs(runs) for name, runs in method_runs.items()}
    return {
        "summary": summary,
        "partition_mode": partition_mode,
        "beta": beta,
        "reference_model": reference_model,
        "reference_gbdt": reference_gbdt,
        "reference_splits": reference_splits,
    }


def run_experiment_2_heterogeneity_sweep(
    bundle: FraudDatasetBundle,
    seeds: List[int],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    exp1_summary: Optional[Dict[str, Any]] = None,
    exp1_regime_label: Optional[str] = None,
) -> Dict[str, Any]:
    regimes: List[Dict[str, Any]] = [
        {"label": "dirichlet_0.1", "mode": "dirichlet", "beta": 0.1},
        {"label": "dirichlet_0.5", "mode": "dirichlet", "beta": 0.5},
        {"label": "dirichlet_1.0", "mode": "dirichlet", "beta": 1.0},
    ]
    if bundle.natural_groups is not None:
        regimes.append({"label": "natural_attribute", "mode": "natural", "beta": 0.5})

    results: Dict[str, Any] = {}
    for regime in regimes:
        if exp1_summary is not None and exp1_regime_label == regime["label"]:
            results[regime["label"]] = {
                "fedavg": exp1_summary["fedavg"],
                "fedprox": exp1_summary["fedprox_focal"],
                "scaffold": exp1_summary["scaffold"],
                "ditto": exp1_summary["ditto"],
            }
            continue
        alg_results: Dict[str, List[Dict[str, Any]]] = {"fedavg": [], "fedprox": [], "scaffold": [], "ditto": []}
        for seed in seeds:
            splits, _ = build_client_splits(
                bundle, num_clients=5, partition_mode=regime["mode"], beta=regime["beta"], seed=seed
            )
            for alg in alg_results:
                cfg = FederatedConfig(
                    algorithm=alg,
                    rounds=rounds,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    mu=0.01 if alg == "fedprox" else 0.0,
                    use_focal=(alg != "fedavg"),
                    seed=seed,
                )
                _, _, metrics = run_federated_training(splits, cfg, device)
                alg_results[alg].append(metrics)
        results[regime["label"]] = {alg: aggregate_seed_runs(runs) for alg, runs in alg_results.items()}
    return results


def run_experiment_3_ablations(
    bundle: FraudDatasetBundle,
    seeds: List[int],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    exp1_summary: Optional[Dict[str, Any]] = None,
    exp1_is_dirichlet_05: bool = False,
) -> Dict[str, Any]:
    variants = [
        ("fedavg_bce", dict(algorithm="fedavg", mu=0.0, use_focal=False, amount_weighted=False, target_epsilon=float("inf"))),
        ("fedprox_bce", dict(algorithm="fedprox", mu=0.01, use_focal=False, amount_weighted=False, target_epsilon=float("inf"))),
        ("fedavg_focal", dict(algorithm="fedavg", mu=0.0, use_focal=True, amount_weighted=False, target_epsilon=float("inf"))),
        ("fedprox_focal", dict(algorithm="fedprox", mu=0.01, use_focal=True, amount_weighted=False, target_epsilon=float("inf"))),
        ("fedprox_amount_focal", dict(algorithm="fedprox", mu=0.01, use_focal=True, amount_weighted=True, target_epsilon=float("inf"))),
        ("dp_fedprox_eps8", dict(algorithm="dp_fedprox", mu=0.01, use_focal=True, amount_weighted=False, target_epsilon=8.0)),
    ]
    reuse_map = {"fedavg_bce": "fedavg", "fedprox_focal": "fedprox_focal"}
    ablation_summary: Dict[str, Any] = {}
    for label, params in variants:
        if exp1_is_dirichlet_05 and exp1_summary is not None and label in reuse_map:
            ablation_summary[label] = exp1_summary[reuse_map[label]]
            continue
        runs = []
        for seed in seeds:
            splits, _ = build_client_splits(bundle, num_clients=5, partition_mode="dirichlet", beta=0.5, seed=seed)
            cfg = FederatedConfig(
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed,
                **params,
            )
            _, _, metrics = run_federated_training(splits, cfg, device)
            runs.append(metrics)
        ablation_summary[label] = aggregate_seed_runs(runs)
    return ablation_summary


def run_experiment_4_privacy_tradeoff(
    bundle: FraudDatasetBundle,
    seeds: List[int],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    exp3_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    epsilons = [1.0, 3.0, 8.0, float("inf")]
    results: Dict[str, Any] = {}
    for eps in epsilons:
        key = "inf" if np.isinf(eps) else f"eps_{int(eps)}"
        if exp3_summary is not None and key == "eps_8" and "dp_fedprox_eps8" in exp3_summary:
            results[key] = exp3_summary["dp_fedprox_eps8"]
            continue
        if exp3_summary is not None and key == "inf" and "fedprox_focal" in exp3_summary:
            results[key] = exp3_summary["fedprox_focal"]
            continue
        runs = []
        for seed in seeds:
            splits, _ = build_client_splits(bundle, num_clients=5, partition_mode="dirichlet", beta=0.5, seed=seed)
            alg = "fedprox" if np.isinf(eps) else "dp_fedprox"
            cfg = FederatedConfig(
                algorithm=alg,
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                mu=0.01,
                use_focal=True,
                target_epsilon=eps,
                seed=seed,
            )
            _, _, metrics = run_federated_training(splits, cfg, device)
            runs.append(metrics)
        results[key] = aggregate_seed_runs(runs)
    return results


def run_experiment_6_drift_and_explainability(
    model,
    client_splits,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> Dict[str, Any]:
    ref_split = client_splits[0]
    n_test = len(ref_split.y_test)
    mid = n_test // 2

    val_probs = predict_probabilities(model, ref_split.x_val, device)
    thresh = select_local_threshold(ref_split.y_val, val_probs, mode="f1")

    early_probs = predict_probabilities(model, ref_split.x_test[:mid], device)
    late_probs_static = predict_probabilities(model, ref_split.x_test[mid:], device)
    early_metrics = compute_fraud_metrics(ref_split.y_test[:mid], early_probs, ref_split.amt_test[:mid], thresh)
    late_static_metrics = compute_fraud_metrics(ref_split.y_test[mid:], late_probs_static, ref_split.amt_test[mid:], thresh)

    refresh_splits = []
    for sp in client_splits:
        x_aug = np.vstack([sp.x_train, sp.x_val])
        y_aug = np.concatenate([sp.y_train, sp.y_val])
        amt_aug = np.concatenate([sp.amt_train, sp.amt_val])
        refresh_splits.append(
            type(sp)(
                client_id=sp.client_id,
                x_train=x_aug,
                y_train=y_aug,
                amt_train=amt_aug,
                x_val=sp.x_test[:mid],
                y_val=sp.y_test[:mid],
                amt_val=sp.amt_test[:mid],
                x_test=sp.x_test[mid:],
                y_test=sp.y_test[mid:],
                amt_test=sp.amt_test[mid:],
                preprocessor=sp.preprocessor,
            )
        )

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
            seed=42,
        ),
        device,
    )
    late_probs_refreshed = predict_probabilities(refreshed_model, ref_split.x_test[mid:], device)
    late_refreshed_metrics = compute_fraud_metrics(ref_split.y_test[mid:], late_probs_refreshed, ref_split.amt_test[mid:], thresh)

    fraud_indices = np.where(ref_split.y_test == 1)[0]
    explain_x = ref_split.x_test[fraud_indices[:32]] if len(fraud_indices) > 0 else ref_split.x_test[:32]
    attributions = compute_local_feature_attributions(
        model=model,
        x_background=ref_split.x_train[:128],
        x_explain=explain_x,
        feature_names=ref_split.preprocessor.feature_names,
        top_k=8,
    )
    return {
        "early_window_pr_auc": early_metrics["pr_auc"],
        "late_window_static_pr_auc": late_static_metrics["pr_auc"],
        "late_window_refreshed_pr_auc": late_refreshed_metrics["pr_auc"],
        "explainability": attributions,
    }


def save_json_checkpoint(all_results: Dict[str, Any], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "all_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)


def save_tables_and_figures(all_results: Dict[str, Any], output_dir: str) -> None:
    save_json_checkpoint(all_results, output_dir)

    if "exp1_main_comparison" in all_results:
        pd.DataFrame.from_dict(all_results["exp1_main_comparison"], orient="index").to_csv(
            os.path.join(output_dir, "table1_main_comparison.csv")
        )
    if "exp3_ablations" in all_results:
        pd.DataFrame.from_dict(all_results["exp3_ablations"], orient="index").to_csv(
            os.path.join(output_dir, "table2_ablations.csv")
        )
    if "exp4_privacy_tradeoff" in all_results:
        priv = all_results["exp4_privacy_tradeoff"]
        pd.DataFrame.from_dict(priv, orient="index").to_csv(
            os.path.join(output_dir, "table3_privacy_tradeoff.csv")
        )
        eps_labels = list(priv.keys())
        pr_aucs = [priv[k]["pr_auc_mean"] for k in eps_labels]
        mia_aucs = [priv[k]["mia_roc_auc_mean"] for k in eps_labels]

        fig, ax1 = plt.subplots(figsize=(6.5, 4.0))
        x_pos = np.arange(len(eps_labels))
        ax1.plot(x_pos, pr_aucs, marker="o", color="#1f4e79", label="Fraud PR-AUC")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(eps_labels)
        ax1.set_xlabel("Privacy Budget")
        ax1.set_ylabel("PR-AUC", color="#1f4e79")
        ax2 = ax1.twinx()
        ax2.plot(x_pos, mia_aucs, marker="s", linestyle="--", color="#b22222", label="MIA ROC-AUC")
        ax2.set_ylabel("MIA ROC-AUC", color="#b22222")
        plt.title("DP-FedProx Privacy-Utility and MIA Resistance Trade-off")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "fig2_privacy_utility_tradeoff.png"), dpi=200)
        plt.close(fig)

    if "exp5_quantization_latency" in all_results:
        lat = all_results["exp5_quantization_latency"]
        models_lat = ["FP32 MLP", "INT8 MLP"]
        p50_vals = [lat["fp32"]["p50_ms"], lat["int8"]["p50_ms"]]
        p95_vals = [lat["fp32"]["p95_ms"], lat["int8"]["p95_ms"]]
        p99_vals = [lat["fp32"]["p99_ms"], lat["int8"]["p99_ms"]]
        if "gbdt" in lat:
            models_lat.append("GBDT")
            p50_vals.append(lat["gbdt"]["p50_ms"])
            p95_vals.append(lat["gbdt"]["p95_ms"])
            p99_vals.append(lat["gbdt"]["p99_ms"])

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        idx = np.arange(len(models_lat))
        width = 0.25
        ax.bar(idx - width, p50_vals, width, label="p50")
        ax.bar(idx, p95_vals, width, label="p95")
        ax.bar(idx + width, p99_vals, width, label="p99")
        ax.set_xticks(idx)
        ax.set_xticklabels(models_lat)
        ax.set_ylabel("Single-Transaction Latency (ms)")
        ax.set_title(f"Batch-Size-1 CPU Latency ({lat['hardware_cpu']})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "fig3_latency_percentiles.png"), dpi=200)
        plt.close(fig)


def execute_full_suite(
    dataset_name: str,
    data_dir: str,
    output_dir: str,
    seeds: List[int],
    rounds: int,
    local_epochs: int,
    latency_runs: int,
    batch_size: int = 1024,
    learning_rate: float = 2e-3,
    max_rows: int = 0,
    save_model: bool = True,
    skip_latency: bool = False,
    latency_only: bool = False,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_selected_bundle(dataset_name, data_dir, max_rows=max_rows)
    partition_mode = "natural" if (dataset_name == "ieee_cis" and bundle.natural_groups is not None) else "dirichlet"
    exp1_regime_label = "natural_attribute" if partition_mode == "natural" else "dirichlet_0.5"

    model_ckpt_path = os.path.join(output_dir, "reference_fedprox_mlp.pt")
    gbdt_ckpt_path = os.path.join(output_dir, "reference_gbdt.pkl")
    results_json_path = os.path.join(output_dir, "all_results.json")

    if latency_only:
        with open(results_json_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        client_splits, _ = build_client_splits(
            bundle, num_clients=5, partition_mode=partition_mode, beta=0.5, seed=seeds[0]
        )
        ref_split = client_splits[0]
        ref_model = FraudMLP(input_dim=ref_split.x_train.shape[1])
        ref_model.load_state_dict(torch.load(model_ckpt_path, map_location="cpu", weights_only=True))
        ref_gbdt = None
        if os.path.exists(gbdt_ckpt_path):
            with open(gbdt_ckpt_path, "rb") as f:
                ref_gbdt = pickle.load(f)
        all_results["exp5_quantization_latency"] = benchmark_fp32_vs_local_int8(
            model=ref_model,
            local_calib_x=ref_split.x_val,
            x_val=ref_split.x_val,
            y_val=ref_split.y_val,
            x_test=ref_split.x_test,
            y_test=ref_split.y_test,
            amt_test=ref_split.amt_test,
            gbdt_model=ref_gbdt,
            num_latency_runs=latency_runs,
        )
        save_tables_and_figures(all_results, output_dir)
        return all_results

    all_results: Dict[str, Any] = {
        "dataset": bundle.name,
        "num_rows": int(len(bundle.labels)),
        "fraud_rate": float(bundle.labels.mean()),
        "seeds": seeds,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
    }

    print(f"[{bundle.name}] Running Experiment 1 (Main Comparison)...", flush=True)
    exp1_out = run_experiment_1_main_comparison(
        bundle, seeds, rounds, local_epochs, batch_size, learning_rate, partition_mode=partition_mode, beta=0.5, device=device
    )
    all_results["exp1_main_comparison"] = exp1_out["summary"]
    save_json_checkpoint(all_results, output_dir)

    if save_model and exp1_out["reference_model"] is not None:
        torch.save(exp1_out["reference_model"].cpu().state_dict(), model_ckpt_path)
    if save_model and exp1_out["reference_gbdt"] is not None:
        with open(gbdt_ckpt_path, "wb") as f:
            pickle.dump(exp1_out["reference_gbdt"], f)

    print(f"[{bundle.name}] Running Experiment 2 (Non-IID Heterogeneity Sweep)...", flush=True)
    all_results["exp2_heterogeneity_sweep"] = run_experiment_2_heterogeneity_sweep(
        bundle,
        seeds,
        rounds,
        local_epochs,
        batch_size,
        learning_rate,
        device=device,
        exp1_summary=exp1_out["summary"],
        exp1_regime_label=exp1_regime_label,
    )
    save_json_checkpoint(all_results, output_dir)

    print(f"[{bundle.name}] Running Experiment 3 (Component Ablations)...", flush=True)
    exp3_out = run_experiment_3_ablations(
        bundle,
        seeds,
        rounds,
        local_epochs,
        batch_size,
        learning_rate,
        device=device,
        exp1_summary=exp1_out["summary"],
        exp1_is_dirichlet_05=(exp1_regime_label == "dirichlet_0.5"),
    )
    all_results["exp3_ablations"] = exp3_out
    save_json_checkpoint(all_results, output_dir)

    print(f"[{bundle.name}] Running Experiment 4 (DP Privacy-Utility & MIA)...", flush=True)
    all_results["exp4_privacy_tradeoff"] = run_experiment_4_privacy_tradeoff(
        bundle,
        seeds,
        rounds,
        local_epochs,
        batch_size,
        learning_rate,
        device=device,
        exp3_summary=exp3_out,
    )
    save_json_checkpoint(all_results, output_dir)

    if not skip_latency:
        print(f"[{bundle.name}] Running Experiment 5 (FP32 vs Locally Calibrated INT8 Latency)...", flush=True)
        ref_split = exp1_out["reference_splits"][0]
        all_results["exp5_quantization_latency"] = benchmark_fp32_vs_local_int8(
            model=exp1_out["reference_model"],
            local_calib_x=ref_split.x_val,
            x_val=ref_split.x_val,
            y_val=ref_split.y_val,
            x_test=ref_split.x_test,
            y_test=ref_split.y_test,
            amt_test=ref_split.amt_test,
            gbdt_model=exp1_out["reference_gbdt"],
            num_latency_runs=latency_runs,
        )
        save_json_checkpoint(all_results, output_dir)

    print(f"[{bundle.name}] Running Experiment 6 (Temporal Drift & Local Explainability)...", flush=True)
    all_results["exp6_drift_and_explainability"] = run_experiment_6_drift_and_explainability(
        model=exp1_out["reference_model"],
        client_splits=exp1_out["reference_splits"],
        rounds=rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
    )

    save_tables_and_figures(all_results, output_dir)
    print(f"[{bundle.name}] Completed all experiments -> {output_dir}", flush=True)
    return all_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiments 1-6 for the Federated Financial Fraud Paper.")
    parser.add_argument("--dataset", choices=["synthetic", "ulb", "ieee_cis"], default="synthetic")
    parser.add_argument("--data-dir", default="/home/dee/schorlarship/fraud_fl_paper/data")
    parser.add_argument("--output-dir", default="/home/dee/schorlarship/fraud_fl_paper/results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--latency-runs", type=int, default=10000)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--latency-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    execute_full_suite(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seeds=args.seeds,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        latency_runs=args.latency_runs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_rows=args.max_rows,
        skip_latency=args.skip_latency,
        latency_only=args.latency_only,
    )
