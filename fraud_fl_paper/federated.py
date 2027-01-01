import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from fraud_fl_paper.data_pipeline import ClientDataSplit
from fraud_fl_paper.metrics_and_privacy import (
    calibrate_noise_multiplier,
    compute_fraud_metrics,
    compute_rdp_epsilon,
    run_shadow_mia_attack,
    select_local_threshold,
)
from fraud_fl_paper.models import FraudMLP, SmoothedFocalLoss


@dataclass
class FederatedConfig:
    algorithm: str = "fedprox"
    rounds: int = 20
    local_epochs: int = 3
    batch_size: int = 128
    learning_rate: float = 1e-3
    mu: float = 0.01
    gamma: float = 2.0
    use_focal: bool = True
    amount_weighted: bool = False
    normalized_alpha: bool = False
    target_epsilon: float = float("inf")
    delta: float = 1e-5
    clip_norm: float = 1.0
    ditto_lambda: float = 0.05
    seed: int = 42
    use_batchnorm: Optional[bool] = None
    dropout: Optional[float] = None
    fedbn_local_bn: bool = False
    clip_without_noise: bool = False
    scaffold_lr: float = 0.15
    scaffold_optimizer: str = "sgd"


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_probabilities(model: FraudMLP, x_array: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    batch_size = 2048
    with torch.no_grad():
        for start in range(0, len(x_array), batch_size):
            batch = torch.from_numpy(x_array[start:start + batch_size]).to(device)
            logits = model(batch)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0) if probs else np.array([], dtype=np.float32)


def clone_float_state(model: FraudMLP) -> Dict[str, torch.Tensor]:
    return {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if v.is_floating_point()
    }


def compute_communication_mb_per_round(model: FraudMLP, num_clients: int, algorithm: str) -> float:
    param_bytes = sum(p.numel() * 4 for p in model.parameters())
    multiplier = 4.0 if algorithm == "scaffold" else 2.0
    return float((param_bytes * num_clients * multiplier) / (1024.0 * 1024.0))


def train_local_client_epoch(
    model: FraudMLP,
    global_params: Dict[str, torch.Tensor],
    split: ClientDataSplit,
    config: FederatedConfig,
    device: torch.device,
    server_control: Optional[Dict[str, torch.Tensor]] = None,
    client_control: Optional[Dict[str, torch.Tensor]] = None,
    proximal_strength: float = 0.0,
    dp_noise_multiplier: float = 0.0,
    dp_generator: Optional[torch.Generator] = None,
    dp_batch_size: Optional[int] = None,
) -> Tuple[int, float]:
    model.train()
    x_tensor = torch.from_numpy(split.x_train).to(device)
    y_tensor = torch.from_numpy(split.y_train).to(device)
    amt_tensor = torch.from_numpy(split.amt_train).to(device)
    n_samples = x_tensor.shape[0]

    pos_count = int(split.y_train.sum())
    criterion = SmoothedFocalLoss(
        pos_count=pos_count,
        total_count=len(split.y_train),
        gamma=config.gamma,
        use_focal=config.use_focal,
        amount_weighted=config.amount_weighted,
        normalized_alpha=config.normalized_alpha,
    )
    is_scaffold = server_control is not None and client_control is not None
    use_sgd = is_scaffold and config.scaffold_optimizer == "sgd"
    effective_lr = config.scaffold_lr if is_scaffold else config.learning_rate
    if use_sgd:
        optimizer = torch.optim.SGD(model.parameters(), lr=effective_lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=effective_lr)

    use_per_sample_clip = dp_noise_multiplier > 0.0 or config.clip_without_noise
    active_batch_size = dp_batch_size if (use_per_sample_clip and dp_batch_size is not None) else config.batch_size
    linears = [mod for mod in model.modules() if isinstance(mod, torch.nn.Linear)]
    acts: Dict[int, torch.Tensor] = {}
    grads: Dict[int, torch.Tensor] = {}
    hooks = []
    if use_per_sample_clip:
        for li, layer in enumerate(linears):
            hooks.append(layer.register_forward_hook(lambda mod, inp, out, idx=li: acts.__setitem__(idx, inp[0].detach())))
            hooks.append(layer.register_full_backward_hook(lambda mod, gi, go, idx=li: grads.__setitem__(idx, go[0].detach())))

    steps = 0
    try:
        for _ in range(config.local_epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, active_batch_size):
                batch_idx = perm[start:start + active_batch_size]
                if batch_idx.numel() < 2:
                    continue
                bx = x_tensor[batch_idx]
                by = y_tensor[batch_idx]
                bamt = amt_tensor[batch_idx]

                if use_per_sample_clip:
                    optimizer.zero_grad()
                    logits = model(bx)
                    per_sample = criterion.per_sample_loss(logits, by, bamt)
                    per_sample.sum().backward()

                    batch_n = float(len(bx))
                    sq_norms = torch.zeros(len(bx), device=device)
                    for li in range(len(linears)):
                        a_t = acts[li]
                        g_t = grads[li]
                        sq_norms = sq_norms + (a_t.pow(2).sum(dim=1) + 1.0) * g_t.pow(2).sum(dim=1)
                    clip_scales = (config.clip_norm / sq_norms.sqrt().clamp(min=1e-8)).clamp(max=1.0)
                    noise_std = (dp_noise_multiplier * config.clip_norm) / batch_n if dp_noise_multiplier > 0.0 else 0.0

                    for li, layer in enumerate(linears):
                        g_scaled = grads[li] * clip_scales.unsqueeze(1)
                        w_grad = (g_scaled.T @ acts[li]) / batch_n
                        b_grad = g_scaled.sum(dim=0) / batch_n
                        if noise_std > 0.0:
                            if dp_generator is not None:
                                w_noise = torch.randn(w_grad.shape, generator=dp_generator, dtype=w_grad.dtype).to(device) * noise_std
                                b_noise = torch.randn(b_grad.shape, generator=dp_generator, dtype=b_grad.dtype).to(device) * noise_std
                            else:
                                w_noise = torch.randn_like(w_grad) * noise_std
                                b_noise = torch.randn_like(b_grad) * noise_std
                            layer.weight.grad = w_grad + w_noise
                            layer.bias.grad = b_grad + b_noise
                        else:
                            layer.weight.grad = w_grad
                            layer.bias.grad = b_grad

                    if proximal_strength > 0.0:
                        with torch.no_grad():
                            for name, param in model.named_parameters():
                                if param.grad is not None:
                                    param.grad.add_(proximal_strength * (param.detach() - global_params[name].to(device)))
                    optimizer.step()
                    steps += 1
                    continue

                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by, bamt)

                if proximal_strength > 0.0:
                    prox_term = torch.tensor(0.0, device=device)
                    for name, param in model.named_parameters():
                        prox_term = prox_term + torch.sum((param - global_params[name].to(device)) ** 2)
                    loss = loss + 0.5 * proximal_strength * prox_term

                loss.backward()

                if is_scaffold and server_control is not None and client_control is not None:
                    with torch.no_grad():
                        for name, param in model.named_parameters():
                            if param.grad is not None:
                                param.grad.add_(server_control[name].to(device) - client_control[name].to(device))
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

                optimizer.step()
                steps += 1
    finally:
        for h in hooks:
            h.remove()
    return max(steps, 1), effective_lr


def evaluate_federated_models(
    models_per_client: List[FraudMLP],
    client_splits: List[ClientDataSplit],
    device: torch.device,
    seed: int,
) -> Tuple[Dict[str, float], float]:
    per_client_metrics: List[Dict[str, float]] = []
    member_probs_all = []
    member_labels_all = []
    non_member_probs_all = []
    non_member_labels_all = []

    for model, split in zip(models_per_client, client_splits):
        val_probs = predict_probabilities(model, split.x_val, device)
        local_thresh = select_local_threshold(split.y_val, val_probs, mode="f1")
        test_probs = predict_probabilities(model, split.x_test, device)
        metrics = compute_fraud_metrics(split.y_test, test_probs, split.amt_test, local_thresh)
        per_client_metrics.append(metrics)

        train_probs = predict_probabilities(model, split.x_train, device)
        member_probs_all.append(train_probs)
        member_labels_all.append(split.y_train)
        non_member_probs_all.append(test_probs)
        non_member_labels_all.append(split.y_test)

    aggregated: Dict[str, float] = {}
    for key in per_client_metrics[0].keys():
        aggregated[key] = float(np.mean([m[key] for m in per_client_metrics]))

    mia_auc = run_shadow_mia_attack(
        np.concatenate(member_probs_all),
        np.concatenate(non_member_probs_all),
        np.concatenate(member_labels_all),
        np.concatenate(non_member_labels_all),
        seed=seed,
    )
    return aggregated, mia_auc


def run_centralized_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    amt_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    amt_test: np.ndarray,
    config: FederatedConfig,
    device: torch.device,
) -> Tuple[FraudMLP, Dict[str, float]]:
    set_deterministic_seed(config.seed)
    model = FraudMLP(input_dim=x_train.shape[1]).to(device)
    x_tensor = torch.from_numpy(x_train).to(device)
    y_tensor = torch.from_numpy(y_train).to(device)
    amt_tensor = torch.from_numpy(amt_train).to(device)
    n_samples = x_tensor.shape[0]
    criterion = SmoothedFocalLoss(
        pos_count=int(y_train.sum()),
        total_count=len(y_train),
        gamma=config.gamma,
        use_focal=config.use_focal,
        amount_weighted=config.amount_weighted,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    total_epochs = max(10, min(config.rounds * config.local_epochs, 40))

    model.train()
    for _ in range(total_epochs):
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, config.batch_size):
            batch_idx = perm[start:start + config.batch_size]
            if batch_idx.numel() < 2:
                continue
            optimizer.zero_grad()
            loss = criterion(model(x_tensor[batch_idx]), y_tensor[batch_idx], amt_tensor[batch_idx])
            loss.backward()
            optimizer.step()

    val_probs = predict_probabilities(model, x_val, device)
    thresh = select_local_threshold(y_val, val_probs, mode="f1")
    test_probs = predict_probabilities(model, x_test, device)
    metrics = compute_fraud_metrics(y_test, test_probs, amt_test, thresh)
    metrics["comm_mb_per_round"] = 0.0
    metrics["mia_roc_auc"] = run_shadow_mia_attack(
        predict_probabilities(model, x_train, device),
        test_probs,
        y_train,
        y_test,
        seed=config.seed,
    )
    return model, metrics


def run_isolated_clients_mlp(
    client_splits: List[ClientDataSplit],
    config: FederatedConfig,
    device: torch.device,
) -> Tuple[List[FraudMLP], Dict[str, float]]:
    set_deterministic_seed(config.seed)
    models = []
    for split in client_splits:
        model = FraudMLP(input_dim=split.x_train.shape[1]).to(device)
        global_params = clone_float_state(model)
        local_cfg = copy.deepcopy(config)
        local_cfg.local_epochs = max(6, min(config.rounds * config.local_epochs, 30))
        train_local_client_epoch(model, global_params, split, local_cfg, device, proximal_strength=0.0)
        models.append(model)

    metrics, mia_auc = evaluate_federated_models(models, client_splits, device, config.seed)
    metrics["comm_mb_per_round"] = 0.0
    metrics["mia_roc_auc"] = mia_auc
    return models, metrics


def evaluate_per_client_models(
    models_per_client: List[FraudMLP],
    client_splits: List[ClientDataSplit],
    device: torch.device,
) -> List[Dict[str, float]]:
    results: List[Dict[str, float]] = []
    for model, split in zip(models_per_client, client_splits):
        val_probs = predict_probabilities(model, split.x_val, device)
        local_thresh = select_local_threshold(split.y_val, val_probs, mode="f1")
        test_probs = predict_probabilities(model, split.x_test, device)
        m = compute_fraud_metrics(split.y_test, test_probs, split.amt_test, local_thresh)
        m["client_id"] = int(split.client_id)
        m["train_rows"] = int(len(split.y_train))
        m["train_frauds"] = int(split.y_train.sum())
        results.append(m)
    return results


def compute_per_client_dp_accounting(
    client_splits: List[ClientDataSplit],
    config: FederatedConfig,
) -> List[Dict[str, float]]:
    dp_batch_size = min(config.batch_size, 512)
    is_dp = config.algorithm == "dp_fedprox" and not np.isinf(config.target_epsilon)
    rows: List[Dict[str, float]] = []
    for sp in client_splits:
        n_k = max(len(sp.y_train), 1)
        q_k = min(1.0, float(dp_batch_size) / float(n_k))
        steps_per_round = max(1, int(np.ceil(n_k / float(dp_batch_size)))) * config.local_epochs
        total_steps = max(1, config.rounds * steps_per_round)
        if is_dp:
            sig_k = calibrate_noise_multiplier(
                target_epsilon=config.target_epsilon,
                sample_rate=q_k,
                steps=total_steps,
                delta=config.delta,
            )
            eps_k = compute_rdp_epsilon(sig_k, q_k, total_steps, config.delta)
        else:
            sig_k = 0.0
            eps_k = float("inf")
        rows.append(
            {
                "client_id": int(sp.client_id),
                "n_train": int(n_k),
                "batch_size": int(dp_batch_size),
                "sample_rate_q": float(q_k),
                "total_steps": int(total_steps),
                "sigma_k": float(sig_k),
                "achieved_epsilon": float(eps_k),
                "delta": float(config.delta),
            }
        )
    return rows


def run_federated_training(
    client_splits: List[ClientDataSplit],
    config: FederatedConfig,
    device: torch.device,
) -> Tuple[FraudMLP, List[FraudMLP], Dict[str, float]]:
    set_deterministic_seed(config.seed)
    input_dim = client_splits[0].x_train.shape[1]
    is_dp = config.algorithm == "dp_fedprox"
    use_bn = (not is_dp) if config.use_batchnorm is None else bool(config.use_batchnorm)
    drop_rate = (0.0 if is_dp else 0.2) if config.dropout is None else float(config.dropout)
    global_model = FraudMLP(
        input_dim=input_dim,
        dropout=drop_rate,
        use_batchnorm=use_bn,
    ).to(device)
    num_clients = len(client_splits)

    dp_batch_size = min(config.batch_size, 512)
    per_client_sigmas: List[float] = []
    per_client_epsilons: List[float] = []
    for sp in client_splits:
        n_k = max(len(sp.y_train), 1)
        q_k = min(1.0, float(dp_batch_size) / float(n_k))
        steps_k = max(1, config.rounds * max(1, int(np.ceil(n_k / float(dp_batch_size)))) * config.local_epochs)
        if is_dp:
            sig_k = calibrate_noise_multiplier(
                target_epsilon=config.target_epsilon,
                sample_rate=q_k,
                steps=steps_k,
                delta=config.delta,
            )
            eps_k = compute_rdp_epsilon(sig_k, q_k, steps_k, config.delta)
        else:
            sig_k = 0.0
            eps_k = float("inf")
        per_client_sigmas.append(sig_k)
        per_client_epsilons.append(eps_k)

    dp_generator = torch.Generator().manual_seed(config.seed + 777)

    server_control = None
    client_controls = None
    if config.algorithm == "scaffold":
        server_control = {name: torch.zeros_like(p.detach().cpu()) for name, p in global_model.named_parameters()}
        client_controls = [
            {name: torch.zeros_like(p.detach().cpu()) for name, p in global_model.named_parameters()}
            for _ in range(num_clients)
        ]

    bn_module_prefixes = tuple(
        f"{name}." for name, mod in global_model.named_modules() if isinstance(mod, torch.nn.BatchNorm1d)
    )
    client_bn_states: Optional[List[Dict[str, torch.Tensor]]] = None
    if config.fedbn_local_bn and bn_module_prefixes:
        init_bn = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items() if k.startswith(bn_module_prefixes)}
        client_bn_states = [copy.deepcopy(init_bn) for _ in range(num_clients)]

    personalized_models = [copy.deepcopy(global_model) for _ in range(num_clients)] if config.algorithm == "ditto" else None
    client_weights = np.array([len(s.y_train) for s in client_splits], dtype=np.float64)
    client_weights = client_weights / client_weights.sum()

    param_names = {name for name, _ in global_model.named_parameters()}
    prox_mu = config.mu if config.algorithm in ("fedprox", "dp_fedprox") else 0.0

    for _ in range(config.rounds):
        global_float_state = clone_float_state(global_model)
        global_params_cpu = {name: p.detach().cpu().clone() for name, p in global_model.named_parameters()}
        aggregated_deltas = {k: torch.zeros_like(v.cpu()) for k, v in global_float_state.items()}
        scaffold_control_delta = (
            {name: torch.zeros_like(t) for name, t in server_control.items()}
            if server_control is not None
            else None
        )

        for cid, split in enumerate(client_splits):
            local_model = copy.deepcopy(global_model).to(device)
            if client_bn_states is not None:
                cur_sd = local_model.state_dict()
                for bk, bv in client_bn_states[cid].items():
                    cur_sd[bk] = bv.to(device)
                local_model.load_state_dict(cur_sd)

            steps, used_lr = train_local_client_epoch(
                model=local_model,
                global_params=global_params_cpu,
                split=split,
                config=config,
                device=device,
                server_control=server_control,
                client_control=client_controls[cid] if client_controls is not None else None,
                proximal_strength=prox_mu,
                dp_noise_multiplier=per_client_sigmas[cid] if is_dp else 0.0,
                dp_generator=dp_generator if is_dp else None,
                dp_batch_size=dp_batch_size if (is_dp or config.clip_without_noise) else None,
            )

            if client_bn_states is not None:
                local_sd = local_model.state_dict()
                for bk in client_bn_states[cid]:
                    client_bn_states[cid][bk] = local_sd[bk].detach().cpu().clone()

            local_float_state = clone_float_state(local_model)
            delta_state = {}
            for k in global_float_state:
                if (is_dp and k not in param_names) or (client_bn_states is not None and k.startswith(bn_module_prefixes)):
                    delta_state[k] = torch.zeros_like(global_float_state[k].cpu())
                else:
                    delta_state[k] = local_float_state[k].cpu() - global_float_state[k].cpu()

            weight = float(client_weights[cid])
            for k in aggregated_deltas:
                aggregated_deltas[k] = aggregated_deltas[k] + weight * delta_state[k]

            if config.algorithm == "scaffold" and server_control is not None and client_controls is not None and scaffold_control_delta is not None:
                local_params_cpu = {name: p.detach().cpu() for name, p in local_model.named_parameters()}
                inv_step_lr = 1.0 / max(steps * used_lr, 1e-8)
                for name in server_control:
                    new_ci = client_controls[cid][name] - server_control[name] + inv_step_lr * (
                        global_params_cpu[name] - local_params_cpu[name]
                    )
                    new_ci = torch.clamp(new_ci, -5.0, 5.0)
                    scaffold_control_delta[name] = scaffold_control_delta[name] + (new_ci - client_controls[cid][name]) / num_clients
                    client_controls[cid][name] = new_ci

            if config.algorithm == "ditto" and personalized_models is not None:
                train_local_client_epoch(
                    model=personalized_models[cid],
                    global_params=global_params_cpu,
                    split=split,
                    config=config,
                    device=device,
                    proximal_strength=config.ditto_lambda,
                )

        updated_full_state = global_model.state_dict()
        for k in aggregated_deltas:
            updated_tensor = (global_float_state[k].cpu() + aggregated_deltas[k]).to(device)
            if k.endswith("running_var"):
                updated_tensor = torch.clamp(updated_tensor, min=1e-5)
            updated_full_state[k] = updated_tensor
        global_model.load_state_dict(updated_full_state)

        if config.algorithm == "scaffold" and server_control is not None and scaffold_control_delta is not None:
            for name in server_control:
                server_control[name] = torch.clamp(server_control[name] + scaffold_control_delta[name], -5.0, 5.0)

    if config.algorithm == "ditto" and personalized_models is not None:
        eval_models = personalized_models
    elif client_bn_states is not None:
        eval_models = []
        for cid in range(num_clients):
            cm = copy.deepcopy(global_model).to(device)
            sd = cm.state_dict()
            for bk, bv in client_bn_states[cid].items():
                sd[bk] = bv.to(device)
            cm.load_state_dict(sd)
            eval_models.append(cm)
    else:
        eval_models = [global_model] * num_clients

    metrics, mia_auc = evaluate_federated_models(eval_models, client_splits, device, config.seed)
    metrics["comm_mb_per_round"] = compute_communication_mb_per_round(global_model, num_clients, config.algorithm)
    metrics["mia_roc_auc"] = mia_auc
    metrics["achieved_epsilon"] = float(max(per_client_epsilons)) if is_dp else float("inf")
    metrics["noise_multiplier"] = float(np.mean(per_client_sigmas)) if is_dp else 0.0
    return global_model, eval_models, metrics
