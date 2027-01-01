import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import optimize, stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(y_true, dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = max(len(labels), 1)
    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(probs[mask].mean())
        avg_acc = float(labels[mask].mean())
        ece += (count / total) * abs(avg_acc - avg_conf)
    return float(ece)


def select_local_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    mode: str = "f1",
    target_fpr: float = 0.01,
) -> float:
    probs = np.asarray(y_val_prob, dtype=np.float64)
    labels = np.asarray(y_val, dtype=np.int64)
    if mode == "fpr":
        neg_probs = probs[labels == 0]
        if len(neg_probs) == 0:
            return 0.5
        return float(np.quantile(neg_probs, max(0.0, min(1.0, 1.0 - target_fpr))))

    if labels.sum() == 0:
        return 0.5
    candidates = np.unique(np.quantile(probs, np.linspace(0.5, 0.999, 120)))
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in candidates:
        preds = (probs >= thresh).astype(np.int64)
        score = f1_score(labels, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return best_thresh


def recall_at_fixed_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_fpr: float,
) -> float:
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    pos_count = int(labels.sum())
    neg_probs = probs[labels == 0]
    if pos_count == 0 or len(neg_probs) == 0:
        return 0.0
    thresh = float(np.quantile(neg_probs, max(0.0, min(1.0, 1.0 - target_fpr))))
    tp = int(((probs >= thresh) & (labels == 1)).sum())
    return float(tp / pos_count)


def compute_fraud_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    review_cost_per_alert: float = 2.0,
) -> Dict[str, float]:
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    tx_amounts = np.asarray(amounts, dtype=np.float64)
    preds = (probs >= threshold).astype(np.int64)

    pr_auc = float(average_precision_score(labels, probs)) if labels.sum() > 0 else 0.0
    f1 = float(f1_score(labels, preds, zero_division=0))

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    fdr = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    rec_1pct = recall_at_fixed_fpr(labels, probs, 0.01)
    rec_01pct = recall_at_fixed_fpr(labels, probs, 0.001)

    total_fraud_amount = float(tx_amounts[labels == 1].sum())
    saved_fraud_amount = float(tx_amounts[(preds == 1) & (labels == 1)].sum())
    alert_overhead = float((tp + fp) * review_cost_per_alert)
    net_savings = saved_fraud_amount - alert_overhead
    cost_savings_ratio = float(net_savings / total_fraud_amount) if total_fraud_amount > 0 else 0.0

    ece = compute_expected_calibration_error(labels, probs)
    return {
        "pr_auc": pr_auc,
        "f1": f1,
        "fdr": fdr,
        "recall": recall,
        "recall_at_1pct_fpr": rec_1pct,
        "recall_at_01pct_fpr": rec_01pct,
        "cost_savings_ratio": cost_savings_ratio,
        "ece": ece,
        "threshold": float(threshold),
    }


def compute_confidence_interval(
    values: Sequence[float],
    confidence: float = 0.95,
) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(arr.mean())
    if len(arr) < 2:
        return mean_val, 0.0
    sem = float(stats.sem(arr))
    if sem == 0.0 or math.isnan(sem):
        return mean_val, 0.0
    t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=len(arr) - 1))
    return mean_val, t_crit * sem


def compute_rdp_epsilon(
    noise_multiplier: float,
    sample_rate: float,
    steps: int,
    delta: float = 1e-5,
) -> float:
    if noise_multiplier <= 0.0 or steps <= 0:
        return float("inf")
    orders = [1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 32.0, 64.0]
    best_eps = float("inf")
    q = min(max(sample_rate, 1e-6), 1.0)
    sigma = float(noise_multiplier)
    for alpha in orders:
        if q >= 1.0:
            rdp_step = alpha / (2.0 * sigma * sigma)
        else:
            rdp_step = (q * q * alpha) / (2.0 * sigma * sigma)
        total_rdp = steps * rdp_step
        eps = total_rdp + math.log(1.0 / delta) / (alpha - 1.0)
        if eps < best_eps:
            best_eps = eps
    return float(best_eps)


def calibrate_noise_multiplier(
    target_epsilon: float,
    sample_rate: float,
    steps: int,
    delta: float = 1e-5,
) -> float:
    if math.isinf(target_epsilon):
        return 0.0
    low, high = 0.05, 50.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        eps = compute_rdp_epsilon(mid, sample_rate, steps, delta)
        if eps > target_epsilon:
            low = mid
        else:
            high = mid
    return float(high)


def run_shadow_mia_attack(
    member_probs: np.ndarray,
    non_member_probs: np.ndarray,
    member_labels: np.ndarray,
    non_member_labels: np.ndarray,
    seed: int = 42,
) -> float:
    rng = np.random.default_rng(seed)
    n_pair = min(len(member_probs), len(non_member_probs), 4000)
    if n_pair < 20:
        return 0.5

    m_idx = rng.choice(len(member_probs), size=n_pair, replace=False)
    nm_idx = rng.choice(len(non_member_probs), size=n_pair, replace=False)

    def extract_attack_features(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-7, 1.0 - 1e-7)
        y = labels.astype(np.float64)
        loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        conf = np.abs(p - 0.5)
        correct_prob = y * p + (1.0 - y) * (1.0 - p)
        return np.column_stack([loss, conf, correct_prob, y])

    x_m = extract_attack_features(member_probs[m_idx], member_labels[m_idx])
    x_nm = extract_attack_features(non_member_probs[nm_idx], non_member_labels[nm_idx])

    x_all = np.vstack([x_m, x_nm])
    y_mia = np.concatenate([np.ones(n_pair, dtype=np.int64), np.zeros(n_pair, dtype=np.int64)])

    perm = rng.permutation(len(y_mia))
    split = int(0.6 * len(y_mia))
    train_p, test_p = perm[:split], perm[split:]

    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(x_all[train_p], y_mia[train_p])
    mia_scores = clf.predict_proba(x_all[test_p])[:, 1]
    return float(roc_auc_score(y_mia[test_p], mia_scores))


def _logit_confidence_score(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(labels, dtype=np.float64)
    p_true = y * p + (1.0 - y) * (1.0 - p)
    p_true = np.clip(p_true, 1e-6, 1.0 - 1e-6)
    return np.log(p_true / (1.0 - p_true))


def tpr_at_fixed_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def run_calibrated_lira_attack(
    target_member_probs: np.ndarray,
    target_non_member_probs: np.ndarray,
    member_labels: np.ndarray,
    non_member_labels: np.ndarray,
    shadow_out_member_probs: Sequence[np.ndarray],
    shadow_out_non_member_probs: Sequence[np.ndarray],
) -> Dict[str, float]:
    target_in_conf = _logit_confidence_score(target_member_probs, member_labels)
    target_out_conf = _logit_confidence_score(target_non_member_probs, non_member_labels)

    shadow_in_mat = np.vstack(
        [_logit_confidence_score(p, member_labels) for p in shadow_out_member_probs]
    )
    shadow_out_mat = np.vstack(
        [_logit_confidence_score(p, non_member_labels) for p in shadow_out_non_member_probs]
    )

    mu_in = shadow_in_mat.mean(axis=0)
    sd_in = np.maximum(shadow_in_mat.std(axis=0, ddof=1) if len(shadow_in_mat) > 1 else np.ones_like(mu_in), 1e-3)
    mu_out = shadow_out_mat.mean(axis=0)
    sd_out = np.maximum(shadow_out_mat.std(axis=0, ddof=1) if len(shadow_out_mat) > 1 else np.ones_like(mu_out), 1e-3)

    z_members = (target_in_conf - mu_in) / sd_in
    z_non_members = (target_out_conf - mu_out) / sd_out

    scores = np.concatenate([z_members, z_non_members])
    y_mia = np.concatenate([np.ones(len(z_members), dtype=np.int64), np.zeros(len(z_non_members), dtype=np.int64)])

    return {
        "lira_roc_auc": float(roc_auc_score(y_mia, scores)),
        "lira_tpr_at_1pct_fpr": tpr_at_fixed_fpr(y_mia, scores, 0.01),
        "lira_tpr_at_01pct_fpr": tpr_at_fixed_fpr(y_mia, scores, 0.001),
    }


def run_gradient_inversion_update_audit(
    model_fn: Callable[[], object],
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    clip_norm: float = 1.0,
    dp_noise_multiplier: float = 0.0,
    steps: int = 120,
    lr: float = 0.1,
    seed: int = 42,
) -> Dict[str, float]:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    model = model_fn()
    model.eval()
    bx = torch.from_numpy(x_batch.astype(np.float32))
    by = torch.from_numpy(y_batch.astype(np.float32))
    batch_n = float(len(bx))

    params = [p for p in model.parameters() if p.requires_grad]
    per_sample_grads: List[List[torch.Tensor]] = []
    for idx in range(len(bx)):
        model.zero_grad()
        logit = model(bx[idx : idx + 1])
        loss_i = F.binary_cross_entropy_with_logits(logit, by[idx : idx + 1])
        grads_i = torch.autograd.grad(loss_i, params, create_graph=False)
        if dp_noise_multiplier > 0.0:
            norm_i = torch.sqrt(sum(g.pow(2).sum() for g in grads_i)).clamp(min=1e-8)
            scale_i = min(1.0, clip_norm / float(norm_i.item()))
            grads_i = tuple(g * scale_i for g in grads_i)
        per_sample_grads.append([g.detach() for g in grads_i])

    true_update: List[torch.Tensor] = []
    gen = torch.Generator().manual_seed(seed + 101)
    signal_power = 0.0
    noise_power = 0.0
    for p_idx in range(len(params)):
        avg_g = torch.stack([sg[p_idx] for sg in per_sample_grads], dim=0).mean(dim=0)
        signal_power += float(avg_g.pow(2).sum().item())
        if dp_noise_multiplier > 0.0:
            noise_std = (dp_noise_multiplier * clip_norm) / batch_n
            noise = torch.randn(avg_g.shape, generator=gen, dtype=avg_g.dtype) * noise_std
            noise_power += float(noise.pow(2).sum().item())
            avg_g = avg_g + noise
        true_update.append(avg_g)

    dummy_x = torch.randn_like(bx, requires_grad=True)
    opt = torch.optim.Adam([dummy_x], lr=lr)
    flat_target = torch.cat([g.reshape(-1) for g in true_update])

    for _ in range(steps):
        opt.zero_grad()
        dummy_logits = model(dummy_x)
        dummy_loss = F.binary_cross_entropy_with_logits(dummy_logits, by)
        dummy_grads = torch.autograd.grad(dummy_loss, params, create_graph=True)
        flat_dummy = torch.cat([g.reshape(-1) for g in dummy_grads])
        cos_loss = 1.0 - F.cosine_similarity(flat_dummy.unsqueeze(0), flat_target.unsqueeze(0)).mean()
        reg_loss = 1e-4 * dummy_x.pow(2).mean()
        total_loss = cos_loss + reg_loss
        total_loss.backward()
        opt.step()

    rec_np = dummy_x.detach().numpy()
    orig_np = x_batch.astype(np.float32)
    mse = float(np.mean((rec_np - orig_np) ** 2))
    orig_flat = orig_np.reshape(-1)
    rec_flat = rec_np.reshape(-1)
    denom = float(np.linalg.norm(orig_flat) * np.linalg.norm(rec_flat))
    feature_cosine = float(np.dot(orig_flat, rec_flat) / max(denom, 1e-8))
    snr = float(signal_power / max(noise_power, 1e-12)) if dp_noise_multiplier > 0.0 else float("inf")
    return {
        "reconstruction_mse": mse,
        "feature_cosine": feature_cosine,
        "update_snr": snr,
        "batch_size": int(len(bx)),
        "dp_sigma": float(dp_noise_multiplier),
    }


def fit_local_temperature_calibration(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    test_probs: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    def probs_to_logits(p: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped))

    val_logits = probs_to_logits(val_probs)
    test_logits = probs_to_logits(test_probs)
    y_v = np.asarray(y_val, dtype=np.float64)

    def nll(temp: float) -> float:
        scaled = 1.0 / (1.0 + np.exp(-np.clip(val_logits / temp, -40.0, 40.0)))
        scaled = np.clip(scaled, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_v * np.log(scaled) + (1.0 - y_v) * np.log(1.0 - scaled)))

    opt_res = optimize.minimize_scalar(nll, bounds=(0.1, 15.0), method="bounded")
    best_temp = float(opt_res.x)
    cal_val = 1.0 / (1.0 + np.exp(-np.clip(val_logits / best_temp, -40.0, 40.0)))
    cal_test = 1.0 / (1.0 + np.exp(-np.clip(test_logits / best_temp, -40.0, 40.0)))
    return best_temp, cal_val, cal_test


def fit_local_isotonic_calibration(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    test_probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
    iso.fit(np.asarray(val_probs, dtype=np.float64), np.asarray(y_val, dtype=np.float64))
    cal_val = iso.transform(np.asarray(val_probs, dtype=np.float64))
    cal_test = iso.transform(np.asarray(test_probs, dtype=np.float64))
    return cal_val, cal_test


def run_paired_significance_tests(
    method_scores: Dict[str, Sequence[float]],
    reference_method: str,
) -> Dict[str, object]:
    ref_vals = np.asarray(method_scores[reference_method], dtype=np.float64)
    wilcoxon_results: Dict[str, Dict[str, float]] = {}
    for name, vals in method_scores.items():
        if name == reference_method:
            continue
        other = np.asarray(vals, dtype=np.float64)
        diff = ref_vals - other
        if np.allclose(diff, 0.0):
            stat_val, p_val = 0.0, 1.0
        else:
            res = stats.wilcoxon(ref_vals, other, zero_method="wilcox", alternative="two-sided")
            stat_val, p_val = float(res.statistic), float(res.pvalue)
        wilcoxon_results[name] = {
            "mean_diff": float(np.mean(diff)),
            "statistic": stat_val,
            "p_value": p_val,
        }

    names = list(method_scores.keys())
    arrays = [np.asarray(method_scores[n], dtype=np.float64) for n in names]
    if len(arrays) >= 3 and len(arrays[0]) >= 3:
        fr_stat, fr_p = stats.friedmanchisquare(*arrays)
        friedman = {"statistic": float(fr_stat), "p_value": float(fr_p), "num_methods": len(arrays), "num_seeds": len(arrays[0])}
    else:
        friedman = {"statistic": 0.0, "p_value": 1.0, "num_methods": len(arrays), "num_seeds": len(arrays[0]) if arrays else 0}
    return {"reference": reference_method, "wilcoxon": wilcoxon_results, "friedman": friedman}
