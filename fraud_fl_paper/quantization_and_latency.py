import copy
import importlib
import os
import platform
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from fraud_fl_paper.metrics_and_privacy import (
    compute_expected_calibration_error,
    compute_fraud_metrics,
    select_local_threshold,
)
from fraud_fl_paper.models import FraudMLP


def detect_cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def measure_batch1_latency_ms(
    predict_single_fn: Callable[[np.ndarray], float],
    x_samples: np.ndarray,
    num_runs: int = 2000,
    warmup_runs: int = 100,
) -> Dict[str, float]:
    n_available = len(x_samples)
    for idx in range(warmup_runs):
        sample = x_samples[idx % n_available : (idx % n_available) + 1]
        predict_single_fn(sample)

    latencies_ms = np.empty(num_runs, dtype=np.float64)
    for idx in range(num_runs):
        sample = x_samples[idx % n_available : (idx % n_available) + 1]
        t0 = time.perf_counter()
        predict_single_fn(sample)
        latencies_ms[idx] = (time.perf_counter() - t0) * 1000.0

    return {
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "mean_ms": float(np.mean(latencies_ms)),
        "num_runs": int(num_runs),
    }


def fuse_linear_bn_to_plain_mlp(model: FraudMLP) -> nn.Sequential:
    cpu_model = copy.deepcopy(model).cpu().eval()
    modules = list(cpu_model.network.children())
    fused_layers: List[nn.Module] = []
    idx = 0
    while idx < len(modules):
        layer = modules[idx]
        if isinstance(layer, nn.Linear) and idx + 1 < len(modules) and isinstance(modules[idx + 1], nn.BatchNorm1d):
            bn = modules[idx + 1]
            fused_linear = nn.Linear(layer.in_features, layer.out_features, bias=True)
            with torch.no_grad():
                w_bn = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                fused_linear.weight.copy_(layer.weight * w_bn.unsqueeze(1))
                b_linear = layer.bias if layer.bias is not None else torch.zeros_like(bn.running_mean)
                fused_linear.bias.copy_((b_linear - bn.running_mean) * w_bn + bn.bias)
            fused_layers.append(fused_linear)
            idx += 2
        elif isinstance(layer, nn.Dropout):
            idx += 1
        else:
            fused_layers.append(copy.deepcopy(layer))
            idx += 1
    return nn.Sequential(*fused_layers).eval()


class LocallyCalibratedInt8MLP:
    def __init__(self, fused_mlp: nn.Sequential, local_calibration_x: np.ndarray):
        self.layer_weights_q: List[np.ndarray] = []
        self.layer_weight_scales: List[np.ndarray] = []
        self.layer_biases: List[np.ndarray] = []
        self.activation_scales: List[float] = []
        self.is_relu_after: List[bool] = []

        modules = list(fused_mlp.children())
        calib_tensor = torch.from_numpy(local_calibration_x.astype(np.float32))
        current_act = calib_tensor

        idx = 0
        while idx < len(modules):
            layer = modules[idx]
            if isinstance(layer, nn.Linear):
                act_max = float(torch.max(torch.abs(current_act)).item())
                act_scale = max(act_max / 127.0, 1e-8)
                self.activation_scales.append(act_scale)

                w_fp = layer.weight.detach().numpy().astype(np.float32)
                w_max = np.max(np.abs(w_fp), axis=1, keepdims=True)
                w_scale = np.maximum(w_max / 127.0, 1e-8).astype(np.float32)
                w_q = np.clip(np.round(w_fp / w_scale), -128, 127).astype(np.int8)

                self.layer_weights_q.append(w_q)
                self.layer_weight_scales.append(w_scale.squeeze(1))
                self.layer_biases.append(layer.bias.detach().numpy().astype(np.float32))

                with torch.no_grad():
                    current_act = layer(current_act)
                has_relu = idx + 1 < len(modules) and isinstance(modules[idx + 1], nn.ReLU)
                self.is_relu_after.append(has_relu)
                if has_relu:
                    current_act = torch.relu(current_act)
                    idx += 2
                else:
                    idx += 1
            else:
                idx += 1

    def size_kb(self) -> float:
        total_bytes = 0
        for w_q, w_s, b in zip(self.layer_weights_q, self.layer_weight_scales, self.layer_biases):
            total_bytes += w_q.nbytes + w_s.nbytes + b.nbytes
        total_bytes += len(self.activation_scales) * 4
        return float(total_bytes / 1024.0)

    def predict_proba(self, x_np: np.ndarray) -> np.ndarray:
        act = x_np.astype(np.float32)
        for w_q, w_s, b, a_s, use_relu in zip(
            self.layer_weights_q,
            self.layer_weight_scales,
            self.layer_biases,
            self.activation_scales,
            self.is_relu_after,
        ):
            act_q = np.clip(np.round(act / a_s), -128, 127).astype(np.int32)
            out_int = act_q @ w_q.astype(np.int32).T
            act = out_int.astype(np.float32) * (a_s * w_s[None, :]) + b[None, :]
            if use_relu:
                act = np.maximum(act, 0.0)
        logits = act.squeeze(-1)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def try_onnx_runtime_benchmark(
    fused_mlp: nn.Sequential,
    local_calib_x: np.ndarray,
    x_test: np.ndarray,
    num_runs: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    try:
        importlib.import_module("onnx")
        ort = importlib.import_module("onnxruntime")
        ort_quant = importlib.import_module("onnxruntime.quantization")
    except ImportError:
        return None, None

    with tempfile.TemporaryDirectory() as tmp_dir:
        fp32_path = os.path.join(tmp_dir, "model_fp32.onnx")
        int8_path = os.path.join(tmp_dir, "model_int8.onnx")
        dummy = torch.from_numpy(local_calib_x[:1].astype(np.float32))
        torch.onnx.export(
            fused_mlp,
            dummy,
            fp32_path,
            input_names=["input"],
            output_names=["logit"],
            dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}},
            opset_version=13,
        )

        class LocalCalibReader(ort_quant.CalibrationDataReader):
            def __init__(self, data: np.ndarray):
                self._iter = iter([{"input": data[i : i + 1].astype(np.float32)} for i in range(min(len(data), 256))])

            def get_next(self):
                return next(self._iter, None)

        ort_quant.quantize_static(
            model_input=fp32_path,
            model_output=int8_path,
            calibration_data_reader=LocalCalibReader(local_calib_x),
            quant_format=ort_quant.QuantFormat.QDQ,
            weight_type=ort_quant.QuantType.QInt8,
            activation_type=ort_quant.QuantType.QInt8,
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        fp32_sess = ort.InferenceSession(fp32_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        int8_sess = ort.InferenceSession(int8_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

        def run_sess(sess, arr: np.ndarray) -> np.ndarray:
            logits = sess.run(["logit"], {"input": arr.astype(np.float32)})[0].squeeze(-1)
            return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

        fp32_lat = measure_batch1_latency_ms(lambda s: float(run_sess(fp32_sess, s)[0]), x_test, num_runs=num_runs)
        int8_lat = measure_batch1_latency_ms(lambda s: float(run_sess(int8_sess, s)[0]), x_test, num_runs=num_runs)

        return (
            {
                "backend": "onnxruntime_fp32",
                "probs": run_sess(fp32_sess, x_test),
                "size_kb": os.path.getsize(fp32_path) / 1024.0,
                **fp32_lat,
            },
            {
                "backend": "onnxruntime_int8",
                "probs": run_sess(int8_sess, x_test),
                "size_kb": os.path.getsize(int8_path) / 1024.0,
                **int8_lat,
            },
        )


def benchmark_fp32_vs_local_int8(
    model: FraudMLP,
    local_calib_x: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    amt_test: np.ndarray,
    gbdt_model: Any = None,
    num_latency_runs: int = 2000,
) -> Dict[str, Any]:
    fused_mlp = fuse_linear_bn_to_plain_mlp(model)
    cpu_name = detect_cpu_name()
    torch.set_num_threads(1)

    ort_fp32, ort_int8 = try_onnx_runtime_benchmark(fused_mlp, local_calib_x, x_test, num_latency_runs)
    if ort_fp32 is not None and ort_int8 is not None:
        fp32_probs = ort_fp32["probs"]
        int8_probs = ort_int8["probs"]
        with torch.no_grad():
            val_probs = torch.sigmoid(fused_mlp(torch.from_numpy(x_val.astype(np.float32)))).squeeze(-1).numpy()
        thresh = select_local_threshold(y_val, val_probs, mode="f1")
        fp32_metrics = compute_fraud_metrics(y_test, fp32_probs, amt_test, thresh)
        int8_metrics = compute_fraud_metrics(y_test, int8_probs, amt_test, thresh)
        results: Dict[str, Any] = {
            "hardware_cpu": cpu_name,
            "parameter_count": model.parameter_count(),
            "fp32": {k: v for k, v in ort_fp32.items() if k != "probs"} | fp32_metrics,
            "int8": {k: v for k, v in ort_int8.items() if k != "probs"} | int8_metrics,
        }
    else:
        with torch.no_grad():
            val_probs = torch.sigmoid(fused_mlp(torch.from_numpy(x_val.astype(np.float32)))).squeeze(-1).numpy()
            fp32_probs = torch.sigmoid(fused_mlp(torch.from_numpy(x_test.astype(np.float32)))).squeeze(-1).numpy()
        thresh = select_local_threshold(y_val, val_probs, mode="f1")

        int8_model = LocallyCalibratedInt8MLP(fused_mlp, local_calib_x)
        int8_probs = int8_model.predict_proba(x_test)

        def fp32_single(arr: np.ndarray) -> float:
            with torch.no_grad():
                return float(torch.sigmoid(fused_mlp(torch.from_numpy(arr.astype(np.float32)))).item())

        fp32_lat = measure_batch1_latency_ms(fp32_single, x_test, num_runs=num_latency_runs)
        int8_lat = measure_batch1_latency_ms(lambda s: float(int8_model.predict_proba(s)[0]), x_test, num_runs=num_latency_runs)

        fp32_metrics = compute_fraud_metrics(y_test, fp32_probs, amt_test, thresh)
        int8_metrics = compute_fraud_metrics(y_test, int8_probs, amt_test, thresh)
        results = {
            "hardware_cpu": cpu_name,
            "parameter_count": model.parameter_count(),
            "fp32": {
                "backend": "pytorch_fp32_fused",
                "size_kb": model.fp32_size_kb(),
                **fp32_lat,
                **fp32_metrics,
            },
            "int8": {
                "backend": "local_symmetric_int8",
                "size_kb": int8_model.size_kb(),
                **int8_lat,
                **int8_metrics,
            },
        }

    results["recall_drop_int8_vs_fp32"] = float(results["fp32"]["recall"] - results["int8"]["recall"])
    results["ece_delta_int8_vs_fp32"] = float(
        compute_expected_calibration_error(y_test, int8_probs)
        - compute_expected_calibration_error(y_test, fp32_probs)
    )

    if gbdt_model is not None:
        gbdt_lat = measure_batch1_latency_ms(
            lambda s: float(gbdt_model.predict_proba(s)[0, 1]),
            x_test,
            num_runs=min(num_latency_runs, 1000),
        )
        results["gbdt"] = gbdt_lat

    return results


def export_lightgbm_to_onnx_tree_ensemble(
    lgb_model: Any,
    num_features: int,
    out_path: str,
) -> str:
    onnx = importlib.import_module("onnx")
    helper = onnx.helper
    TensorProto = onnx.TensorProto

    dump = lgb_model.booster_.dump_model()
    tree_infos = dump["tree_info"]

    nodes_treeids: List[int] = []
    nodes_nodeids: List[int] = []
    nodes_featureids: List[int] = []
    nodes_values: List[float] = []
    nodes_modes: List[str] = []
    nodes_truenodeids: List[int] = []
    nodes_falsenodeids: List[int] = []
    nodes_missing_tracks_true: List[int] = []
    nodes_hitrates: List[float] = []

    target_treeids: List[int] = []
    target_nodeids: List[int] = []
    target_ids: List[int] = []
    target_weights: List[float] = []

    for tree_id, tinfo in enumerate(tree_infos):
        next_id = [0]

        def traverse(node: Dict[str, Any]) -> int:
            nid = next_id[0]
            next_id[0] += 1
            pos = len(nodes_nodeids)
            nodes_treeids.append(tree_id)
            nodes_nodeids.append(nid)
            nodes_hitrates.append(1.0)
            if "split_index" in node:
                nodes_featureids.append(int(node["split_feature"]))
                nodes_values.append(float(node["threshold"]))
                nodes_modes.append("BRANCH_LEQ")
                nodes_truenodeids.append(0)
                nodes_falsenodeids.append(0)
                nodes_missing_tracks_true.append(1 if node.get("default_left", True) else 0)
                left_id = traverse(node["left_child"])
                right_id = traverse(node["right_child"])
                nodes_truenodeids[pos] = left_id
                nodes_falsenodeids[pos] = right_id
            else:
                nodes_featureids.append(0)
                nodes_values.append(0.0)
                nodes_modes.append("LEAF")
                nodes_truenodeids.append(0)
                nodes_falsenodeids.append(0)
                nodes_missing_tracks_true.append(0)
                target_treeids.append(tree_id)
                target_nodeids.append(nid)
                target_ids.append(0)
                target_weights.append(float(node["leaf_value"]))
            return nid

        traverse(tinfo["tree_structure"])

    tree_node = helper.make_node(
        "TreeEnsembleRegressor",
        inputs=["input"],
        outputs=["raw_score"],
        domain="ai.onnx.ml",
        n_targets=1,
        post_transform="NONE",
        nodes_treeids=nodes_treeids,
        nodes_nodeids=nodes_nodeids,
        nodes_featureids=nodes_featureids,
        nodes_values=nodes_values,
        nodes_modes=nodes_modes,
        nodes_truenodeids=nodes_truenodeids,
        nodes_falsenodeids=nodes_falsenodeids,
        nodes_missing_value_tracks_true=nodes_missing_tracks_true,
        nodes_hitrates=nodes_hitrates,
        target_treeids=target_treeids,
        target_nodeids=target_nodeids,
        target_ids=target_ids,
        target_weights=target_weights,
    )
    sig_node = helper.make_node("Sigmoid", inputs=["raw_score"], outputs=["prob"])

    graph = helper.make_graph(
        [tree_node, sig_node],
        "lightgbm_tree_ensemble",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, int(num_features)])],
        [helper.make_tensor_value_info("prob", TensorProto.FLOAT, [None, 1])],
    )
    model_proto = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13), helper.make_opsetid("ai.onnx.ml", 1)],
    )
    model_proto.ir_version = 9
    onnx.save(model_proto, out_path)
    return out_path


def measure_batch_throughput_ms(
    predict_batch_fn: Callable[[np.ndarray], np.ndarray],
    x_samples: np.ndarray,
    batch_size: int,
    num_runs: int = 500,
    warmup_runs: int = 30,
) -> Dict[str, float]:
    n_avail = len(x_samples)
    if n_avail < batch_size:
        reps = int(np.ceil(batch_size / max(n_avail, 1)))
        pool = np.tile(x_samples, (reps, 1))[:batch_size].astype(np.float32)
    else:
        pool = x_samples[:batch_size].astype(np.float32)

    for _ in range(warmup_runs):
        predict_batch_fn(pool)

    lat_ms = np.empty(num_runs, dtype=np.float64)
    for idx in range(num_runs):
        t0 = time.perf_counter()
        predict_batch_fn(pool)
        lat_ms[idx] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(np.mean(lat_ms))
    return {
        "batch_size": int(batch_size),
        "p50_ms": float(np.percentile(lat_ms, 50)),
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "p99_ms": float(np.percentile(lat_ms, 99)),
        "mean_ms": mean_ms,
        "per_tx_ms": float(mean_ms / batch_size),
        "tx_per_sec": float((batch_size * 1000.0) / max(mean_ms, 1e-9)),
    }


def benchmark_fair_onnx_and_calibration(
    model: FraudMLP,
    local_calib_x: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    amt_test: np.ndarray,
    lgb_model: Any,
    raw_test_df: Any = None,
    preprocessor: Any = None,
    num_runs: int = 5000,
) -> Dict[str, Any]:
    from fraud_fl_paper.metrics_and_privacy import (
        fit_local_isotonic_calibration,
        fit_local_temperature_calibration,
    )

    ort = importlib.import_module("onnxruntime")
    ort_quant = importlib.import_module("onnxruntime.quantization")
    fused_mlp = fuse_linear_bn_to_plain_mlp(model)
    torch.set_num_threads(1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        fp32_path = os.path.join(tmp_dir, "mlp_fp32.onnx")
        int8_path = os.path.join(tmp_dir, "mlp_int8.onnx")
        lgb_path = os.path.join(tmp_dir, "lgb.onnx")

        dummy = torch.from_numpy(local_calib_x[:1].astype(np.float32))
        torch.onnx.export(
            fused_mlp,
            dummy,
            fp32_path,
            input_names=["input"],
            output_names=["logit"],
            dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}},
            opset_version=13,
        )

        class LocalCalibReader(ort_quant.CalibrationDataReader):
            def __init__(self, data: np.ndarray):
                self._iter = iter([{"input": data[i : i + 1].astype(np.float32)} for i in range(min(len(data), 256))])

            def get_next(self):
                return next(self._iter, None)

        ort_quant.quantize_static(
            model_input=fp32_path,
            model_output=int8_path,
            calibration_data_reader=LocalCalibReader(local_calib_x),
            quant_format=ort_quant.QuantFormat.QDQ,
            weight_type=ort_quant.QuantType.QInt8,
            activation_type=ort_quant.QuantType.QInt8,
        )
        export_lightgbm_to_onnx_tree_ensemble(lgb_model, x_test.shape[1], lgb_path)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        fp32_sess = ort.InferenceSession(fp32_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        int8_sess = ort.InferenceSession(int8_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        lgb_sess = ort.InferenceSession(lgb_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

        def run_mlp(sess, arr: np.ndarray) -> np.ndarray:
            logits = sess.run(["logit"], {"input": arr.astype(np.float32)})[0].squeeze(-1)
            return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

        def run_lgb_onnx(arr: np.ndarray) -> np.ndarray:
            return lgb_sess.run(["prob"], {"input": arr.astype(np.float32)})[0].squeeze(-1)

        lgb_onnx_probs = run_lgb_onnx(x_test[:512])
        lgb_py_probs = lgb_model.predict_proba(x_test[:512])[:, 1]
        lgb_max_diff = float(np.max(np.abs(lgb_onnx_probs - lgb_py_probs)))

        fp32_b1 = measure_batch1_latency_ms(lambda s: float(run_mlp(fp32_sess, s)[0]), x_test, num_runs=num_runs)
        int8_b1 = measure_batch1_latency_ms(lambda s: float(run_mlp(int8_sess, s)[0]), x_test, num_runs=num_runs)
        lgb_onnx_b1 = measure_batch1_latency_ms(lambda s: float(run_lgb_onnx(s)[0]), x_test, num_runs=num_runs)
        lgb_py_b1 = measure_batch1_latency_ms(
            lambda s: float(lgb_model.predict_proba(s)[0, 1]), x_test, num_runs=min(num_runs, 1000)
        )

        throughput = {
            "fp32": [measure_batch_throughput_ms(lambda b: run_mlp(fp32_sess, b), x_test, bs) for bs in (1, 64, 256)],
            "int8": [measure_batch_throughput_ms(lambda b: run_mlp(int8_sess, b), x_test, bs) for bs in (1, 64, 256)],
            "lgb_onnx": [measure_batch_throughput_ms(run_lgb_onnx, x_test, bs) for bs in (1, 64, 256)],
        }

        e2e_preprocessing_ms = None
        if raw_test_df is not None and preprocessor is not None:
            single_rows = [raw_test_df.iloc[i : i + 1] for i in range(min(len(raw_test_df), 200))]
            n_r = len(single_rows)
            for i in range(20):
                _ = run_mlp(int8_sess, preprocessor.transform(single_rows[i % n_r]))
            lat_e2e = np.empty(300, dtype=np.float64)
            lat_prep = np.empty(300, dtype=np.float64)
            for i in range(300):
                row_df = single_rows[i % n_r]
                t0 = time.perf_counter()
                x_row = preprocessor.transform(row_df)
                t1 = time.perf_counter()
                _ = run_mlp(int8_sess, x_row)
                t2 = time.perf_counter()
                lat_prep[i] = (t1 - t0) * 1000.0
                lat_e2e[i] = (t2 - t0) * 1000.0
            e2e_preprocessing_ms = {
                "preprocess_p50_ms": float(np.percentile(lat_prep, 50)),
                "preprocess_p99_ms": float(np.percentile(lat_prep, 99)),
                "e2e_int8_p50_ms": float(np.percentile(lat_e2e, 50)),
                "e2e_int8_p99_ms": float(np.percentile(lat_e2e, 99)),
            }

        fp32_val = run_mlp(fp32_sess, x_val)
        fp32_test = run_mlp(fp32_sess, x_test)
        int8_val = run_mlp(int8_sess, x_val)
        int8_test = run_mlp(int8_sess, x_test)

        temp_fp32, cal_val_t, cal_test_t = fit_local_temperature_calibration(fp32_val, y_val, fp32_test)
        cal_val_iso, cal_test_iso = fit_local_isotonic_calibration(fp32_val, y_val, fp32_test)
        temp_int8, cal_val_t8, cal_test_t8 = fit_local_temperature_calibration(int8_val, y_val, int8_test)
        cal_val_iso8, cal_test_iso8 = fit_local_isotonic_calibration(int8_val, y_val, int8_test)

        th_raw = select_local_threshold(y_val, fp32_val, mode="f1")
        th_t = select_local_threshold(y_val, cal_val_t, mode="f1")
        th_iso = select_local_threshold(y_val, cal_val_iso, mode="f1")
        th_t8 = select_local_threshold(y_val, cal_val_t8, mode="f1")
        th_iso8 = select_local_threshold(y_val, cal_val_iso8, mode="f1")

        calibration = {
            "fp32_uncalibrated": compute_fraud_metrics(y_test, fp32_test, amt_test, th_raw),
            "fp32_temperature": {"temperature": temp_fp32, **compute_fraud_metrics(y_test, cal_test_t, amt_test, th_t)},
            "fp32_isotonic": compute_fraud_metrics(y_test, cal_test_iso, amt_test, th_iso),
            "int8_uncalibrated": compute_fraud_metrics(y_test, int8_test, amt_test, th_raw),
            "int8_temperature": {"temperature": temp_int8, **compute_fraud_metrics(y_test, cal_test_t8, amt_test, th_t8)},
            "int8_isotonic": compute_fraud_metrics(y_test, cal_test_iso8, amt_test, th_iso8),
        }

        return {
            "hardware_cpu": detect_cpu_name(),
            "parameter_count": model.parameter_count(),
            "onnx_lgb_max_prob_diff": lgb_max_diff,
            "fp32": {"size_kb": os.path.getsize(fp32_path) / 1024.0, **fp32_b1},
            "int8": {"size_kb": os.path.getsize(int8_path) / 1024.0, **int8_b1},
            "lgb_onnx": {"size_kb": os.path.getsize(lgb_path) / 1024.0, **lgb_onnx_b1},
            "lgb_python": lgb_py_b1,
            "throughput": throughput,
            "end_to_end": e2e_preprocessing_ms,
            "calibration": calibration,
        }


class _TwoDimLogitAdapter(nn.Module):
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_model(x)
        return out.unsqueeze(-1) if out.ndim == 1 else out


def compute_local_feature_attributions(
    model: FraudMLP,
    x_background: np.ndarray,
    x_explain: np.ndarray,
    feature_names: List[str],
    top_k: int = 8,
) -> Dict[str, Any]:
    cpu_model = copy.deepcopy(model).cpu().eval()
    try:
        shap = importlib.import_module("shap")
        wrapped = _TwoDimLogitAdapter(cpu_model).eval()
        bg_tensor = torch.from_numpy(x_background[:64].astype(np.float32))
        ex_tensor = torch.from_numpy(x_explain[:16].astype(np.float32))
        explainer = shap.GradientExplainer(wrapped, bg_tensor)
        shap_vals = explainer.shap_values(ex_tensor)
        arr = np.asarray(shap_vals)
        mean_abs = np.mean(np.abs(arr.reshape(-1, len(feature_names))), axis=0)
        method = "shap_gradient_explainer"
    except Exception:
        ex_tensor = torch.from_numpy(x_explain[:64].astype(np.float32)).requires_grad_(True)
        logits = cpu_model(ex_tensor)
        logits.sum().backward()
        grads = ex_tensor.grad.detach().numpy()
        baseline = np.mean(x_background, axis=0, keepdims=True)
        attributions = np.abs((x_explain[:64] - baseline) * grads)
        mean_abs = np.mean(attributions, axis=0)
        method = "local_input_x_gradient"

    ranked_indices = np.argsort(-mean_abs)[:top_k]
    return {
        "method": method,
        "top_features": [
            {"feature": feature_names[int(i)], "mean_abs_attribution": float(mean_abs[int(i)])}
            for i in ranked_indices
        ],
    }
