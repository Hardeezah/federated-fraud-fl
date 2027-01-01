import os
import tempfile
import unittest
import numpy as np
import torch

from fraud_fl_paper.data_pipeline import (
    build_client_splits,
    build_shared_client_splits,
    generate_synthetic_fraud_dataset,
    load_ieee_cis_dataset,
    summarize_client_folds,
    temporal_train_val_test_split,
)
from fraud_fl_paper.federated import (
    FederatedConfig,
    compute_per_client_dp_accounting,
    run_federated_training,
)
from fraud_fl_paper.metrics_and_privacy import (
    calibrate_noise_multiplier,
    compute_expected_calibration_error,
    compute_fraud_metrics,
    compute_rdp_epsilon,
    fit_local_isotonic_calibration,
    fit_local_temperature_calibration,
    run_calibrated_lira_attack,
    run_gradient_inversion_update_audit,
    run_paired_significance_tests,
    select_local_threshold,
)
from fraud_fl_paper.models import FraudMLP, SmoothedFocalLoss
from fraud_fl_paper.quantization_and_latency import export_lightgbm_to_onnx_tree_ensemble
from fraud_fl_paper.run_experiments import execute_full_suite
from fraud_fl_paper.trees import create_gbdt_classifier


class TestFraudFLPipeline(unittest.TestCase):
    def setUp(self):
        self.bundle = generate_synthetic_fraud_dataset(n_samples=1200, n_features=16, fraud_rate=0.05, seed=7)

    def test_low_memory_ieee_loader_sorts_and_filters_sparse_cols(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "mini_tx.csv")
            df = pd.DataFrame(
                {
                    "TransactionID": [3, 1, 2, 4],
                    "TransactionDT": [300.0, 100.0, 200.0, 400.0],
                    "isFraud": [0, 1, 0, 1],
                    "TransactionAmt": [50.0, 120.0, 15.0, 250.0],
                    "ProductCD": ["W", "C", "W", "R"],
                    "dense_num": [1.0, 2.0, np.nan, 4.0],
                    "sparse_num": [np.nan, np.nan, np.nan, 9.0],
                }
            )
            df.to_csv(csv_path, index=False)
            bundle = load_ieee_cis_dataset(csv_path, max_missing_fraction=0.50)
            self.assertEqual(bundle.timestamps.tolist(), [100.0, 200.0, 300.0, 400.0])
            self.assertIn("dense_num", bundle.features.columns)
            self.assertNotIn("sparse_num", bundle.features.columns)
            self.assertEqual(bundle.features["dense_num"].dtype, np.float32)

    def test_temporal_split_has_zero_future_leakage(self):
        train_idx, val_idx, test_idx = temporal_train_val_test_split(self.bundle)
        self.assertLessEqual(float(self.bundle.timestamps[train_idx].max()), float(self.bundle.timestamps[val_idx].min()))
        self.assertLessEqual(float(self.bundle.timestamps[val_idx].max()), float(self.bundle.timestamps[test_idx].min()))
        self.assertEqual(len(train_idx) + len(val_idx) + len(test_idx), len(self.bundle.labels))

    def test_local_preprocessors_are_strictly_client_isolated(self):
        splits, _ = build_client_splits(self.bundle, num_clients=5, partition_mode="natural", seed=7)
        self.assertEqual(len(splits), 5)
        means_0 = splits[0].preprocessor.means
        means_1 = splits[1].preprocessor.means
        self.assertFalse(np.allclose(means_0, means_1))

    def test_smoothed_focal_loss_handles_zero_fraud_client(self):
        criterion = SmoothedFocalLoss(pos_count=0, total_count=500, gamma=2.0)
        self.assertGreaterEqual(criterion.alpha_pos, 0.5)
        self.assertLessEqual(criterion.alpha_pos, 0.95)
        logits = torch.zeros(16, requires_grad=True)
        targets = torch.zeros(16, dtype=torch.long)
        loss = criterion(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())

    def test_rdp_privacy_calibration_respects_budget(self):
        sigma = calibrate_noise_multiplier(target_epsilon=3.0, sample_rate=1.0, steps=10, delta=1e-5)
        achieved = compute_rdp_epsilon(sigma, sample_rate=1.0, steps=10, delta=1e-5)
        self.assertLessEqual(achieved, 3.05)
        self.assertGreater(sigma, 0.0)

    def test_all_federated_algorithms_and_dp_execute_cleanly(self):
        splits, _ = build_client_splits(self.bundle, num_clients=5, partition_mode="dirichlet", beta=0.5, seed=7)
        device = torch.device("cpu")
        for alg, eps in [("fedavg", float("inf")), ("fedprox", float("inf")), ("scaffold", float("inf")), ("ditto", float("inf")), ("dp_fedprox", 8.0)]:
            cfg = FederatedConfig(algorithm=alg, rounds=3, local_epochs=1, target_epsilon=eps, seed=7)
            model, _, metrics = run_federated_training(splits, cfg, device)
            self.assertIsInstance(model, FraudMLP)
            self.assertIn("pr_auc", metrics)
            self.assertIn("mia_roc_auc", metrics)
            self.assertGreater(metrics["pr_auc"], 0.01)
            self.assertLessEqual(metrics["pr_auc"], 1.0)
            if alg == "dp_fedprox":
                self.assertLessEqual(metrics["achieved_epsilon"], 8.1)

    def test_threshold_and_metrics_bundle(self):
        y_val = np.array([0] * 95 + [1] * 5)
        p_val = np.concatenate([np.linspace(0.01, 0.3, 95), np.linspace(0.7, 0.99, 5)])
        thresh = select_local_threshold(y_val, p_val, mode="f1")
        metrics = compute_fraud_metrics(y_val, p_val, np.full(100, 100.0), thresh)
        self.assertGreater(metrics["pr_auc"], 0.9)
        self.assertGreater(metrics["cost_savings_ratio"], 0.8)

    def test_end_to_end_experiment_suite_smoke(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            res = execute_full_suite(
                dataset_name="synthetic",
                data_dir=tmp_dir,
                output_dir=tmp_dir,
                seeds=[42, 43],
                rounds=2,
                local_epochs=1,
                latency_runs=100,
                max_rows=1200,
            )
            self.assertIn("exp1_main_comparison", res)
            self.assertIn("exp2_heterogeneity_sweep", res)
            self.assertIn("exp3_ablations", res)
            self.assertIn("exp4_privacy_tradeoff", res)
            self.assertIn("exp5_quantization_latency", res)
            self.assertIn("exp6_drift_and_explainability", res)
            self.assertEqual(res["exp5_quantization_latency"]["int8"]["backend"], "onnxruntime_int8")
            self.assertEqual(res["exp6_drift_and_explainability"]["explainability"]["method"], "shap_gradient_explainer")
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "all_results.json")))
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "table1_main_comparison.csv")))
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "fig2_privacy_utility_tradeoff.png")))
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "fig3_latency_percentiles.png")))

    def test_round2_fedbn_shared_prep_lira_inversion_onnx_lgb_and_calibration(self):
        import onnxruntime as ort

        splits, _ = build_client_splits(self.bundle, num_clients=5, partition_mode="natural", seed=7)
        fold_stats = summarize_client_folds(splits)
        self.assertEqual(len(fold_stats), 5)
        self.assertGreater(sum(r["train_rows"] for r in fold_stats), 500)

        shared_splits, _ = build_shared_client_splits(self.bundle, num_clients=5, partition_mode="natural", seed=7)
        self.assertTrue(np.allclose(shared_splits[0].preprocessor.means, shared_splits[1].preprocessor.means))

        device = torch.device("cpu")
        for cfg in [
            FederatedConfig(algorithm="fedprox", rounds=2, local_epochs=1, use_batchnorm=True, fedbn_local_bn=True, seed=7),
            FederatedConfig(algorithm="fedprox", rounds=2, local_epochs=1, use_batchnorm=False, dropout=0.0, clip_without_noise=True, seed=7),
            FederatedConfig(algorithm="fedprox", rounds=2, local_epochs=1, use_batchnorm=False, dropout=0.0, normalized_alpha=True, seed=7),
        ]:
            _, eval_models, metrics = run_federated_training(splits, cfg, device)
            self.assertEqual(len(eval_models), 5)
            self.assertGreater(metrics["pr_auc"], 0.01)

        acct = compute_per_client_dp_accounting(
            splits,
            FederatedConfig(algorithm="dp_fedprox", rounds=4, local_epochs=1, batch_size=64, target_epsilon=8.0),
        )
        self.assertEqual(len(acct), 5)
        self.assertTrue(all(r["sigma_k"] > 0.0 and r["achieved_epsilon"] <= 8.1 for r in acct))

        rng = np.random.default_rng(7)
        y_m = np.array([0] * 45 + [1] * 5)
        y_nm = np.array([0] * 45 + [1] * 5)
        p_m = np.clip(y_m * 0.7 + rng.uniform(0.05, 0.25, 50), 0.01, 0.99)
        p_nm = np.clip(y_nm * 0.5 + rng.uniform(0.10, 0.35, 50), 0.01, 0.99)
        sh_m = [np.clip(rng.uniform(0.1, 0.4, 50), 0.01, 0.99) for _ in range(3)]
        sh_nm = [np.clip(rng.uniform(0.1, 0.4, 50), 0.01, 0.99) for _ in range(3)]
        lira = run_calibrated_lira_attack(p_m, p_nm, y_m, y_nm, sh_m, sh_nm)
        self.assertGreaterEqual(lira["lira_roc_auc"], 0.0)
        self.assertLessEqual(lira["lira_tpr_at_1pct_fpr"], 1.0)

        x_small = splits[0].x_train[:4]
        y_small = splits[0].y_train[:4]
        inv_raw = run_gradient_inversion_update_audit(
            lambda: FraudMLP(input_dim=x_small.shape[1], use_batchnorm=False, dropout=0.0),
            x_small,
            y_small,
            dp_noise_multiplier=0.0,
            steps=20,
        )
        inv_dp = run_gradient_inversion_update_audit(
            lambda: FraudMLP(input_dim=x_small.shape[1], use_batchnorm=False, dropout=0.0),
            x_small,
            y_small,
            dp_noise_multiplier=1.5,
            steps=20,
        )
        self.assertGreater(inv_dp["reconstruction_mse"], 0.0)
        self.assertTrue(np.isfinite(inv_raw["feature_cosine"]))

        temp, _, cal_t = fit_local_temperature_calibration(p_nm, y_nm, p_nm)
        _, cal_iso = fit_local_isotonic_calibration(p_nm, y_nm, p_nm)
        self.assertGreater(temp, 0.0)
        self.assertLessEqual(compute_expected_calibration_error(y_nm, cal_iso), compute_expected_calibration_error(y_nm, p_nm) + 0.05)

        sig = run_paired_significance_tests(
            {"a": [0.70, 0.72, 0.71, 0.73, 0.74], "b": [0.60, 0.61, 0.62, 0.63, 0.64], "c": [0.65, 0.66, 0.67, 0.68, 0.69]},
            reference_method="a",
        )
        self.assertLess(sig["friedman"]["p_value"], 0.05)

        lgb_model, backend = create_gbdt_classifier(7)
        if backend == "lightgbm":
            lgb_model.fit(splits[0].x_train, splits[0].y_train)
            with tempfile.TemporaryDirectory() as tmp_dir:
                onnx_path = os.path.join(tmp_dir, "lgb.onnx")
                export_lightgbm_to_onnx_tree_ensemble(lgb_model, splits[0].x_train.shape[1], onnx_path)
                sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                onnx_probs = sess.run(["prob"], {"input": splits[0].x_test[:64].astype(np.float32)})[0].squeeze(-1)
                py_probs = lgb_model.predict_proba(splits[0].x_test[:64])[:, 1]
                self.assertLess(float(np.max(np.abs(onnx_probs - py_probs))), 1e-4)
