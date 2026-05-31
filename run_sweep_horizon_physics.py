import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchdiffeq
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import FuncFormatter

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.append(str(REPO_DIR))
from plot_boundary_utils import extract_boundary_polygon, truncated_cmap
# from nys_newton_cg import NysNewtonCG

REGIME_NAMES = {1: "I", 2: "II", 3: "III"}
REGIME_LABEL_STYLE = {"fontsize": 20, "fontweight": "normal", "color": "white", "family": "serif"}
TEXT_PATH_EFFECTS = [PathEffects.withStroke(linewidth=2.5, foreground="black")]
REGIME_POSITION_FRAC_DEFAULT = {1: (0.2, 0.8), 2: (0.8, 0.8), 3: (0.5, 0.08)}


def build_regime_overlay_from_shape(shape, pos_frac=None):
    if not shape or len(shape) != 2:
        return None
    n_rows, n_cols = shape
    pos_frac = pos_frac or REGIME_POSITION_FRAC_DEFAULT
    labels = {}
    for regime_id, (fx, fy) in pos_frac.items():
        x = fx * (n_cols - 1 if n_cols > 1 else 0)
        y = fy * (n_rows - 1 if n_rows > 1 else 0)
        labels[regime_id] = (x, y)
    return {"labels": labels, "lines": []}


def set_seed(seed: int = 0) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def pendulum(t, x, b=0.0, k=0.0, drag=0.0):
    theta, velocity = x
    theta_dot = velocity
    velocity_dot = -b * velocity - np.sin(theta) + drag * np.cos(k * t)
    return theta_dot, velocity_dot


def spherical_pendulum(v):
    x = np.sin(v[0]) * np.cos(v[1])
    y = np.sin(v[0]) * np.sin(v[1])
    z = -np.cos(v[0])
    return np.vstack((x, y, z))


def shallow(in_dim, hidden, out_dim, Act=torch.nn.Tanh):
    return torch.nn.Sequential(
        torch.nn.Linear(in_dim, hidden),
        Act(),
        torch.nn.Linear(hidden, hidden),
        Act(),
        torch.nn.Linear(hidden, hidden),
        Act(),
        torch.nn.Linear(hidden, out_dim),
    )


class ShallowODE(torch.nn.Module):
    def __init__(self, in_dim, out_dim, hidden=10, Act=torch.nn.Tanh):
        super().__init__()
        self.net = shallow(in_dim, hidden, out_dim, Act=Act)

    def forward(self, t, x):
        return self.net(x)


def numpy_to_torch(array, dtype=None, device=None):
    try:
        tensor = torch.from_numpy(array)
        if dtype is not None:
            tensor = tensor.to(dtype=dtype)
        if device is not None:
            tensor = tensor.to(device=device)
        return tensor
    except RuntimeError as exc:
        if "Numpy is not available" not in str(exc):
            raise
        return torch.tensor(array.tolist(), dtype=dtype, device=device)


def build_data(b, dt, dt_test, tmax, train_theta, test_theta, representation="embedded"):
    grid = np.arange(0, tmax, dt)
    grid_test = np.arange(0, tmax, dt_test)

    xtrain = solve_ivp(
        pendulum,
        (0, tmax),
        y0=np.array([train_theta, 0.0]),
        args=(b, 0.0),
        t_eval=grid,
    )
    xtest = solve_ivp(
        pendulum,
        (0, tmax),
        y0=np.array([test_theta, 0.0]),
        args=(b, 0.0),
        t_eval=grid_test,
    )

    dt_train = (xtrain.t[1:] - xtrain.t[:-1]).reshape(-1, 1)
    dt_test = (xtest.t[1:] - xtest.t[:-1]).reshape(-1, 1)

    if representation == "embedded":
        xtrain = spherical_pendulum(xtrain.y)
        xtest = spherical_pendulum(xtest.y)
    elif representation == "state":
        xtrain = xtrain.y
        xtest = xtest.y
    else:
        raise ValueError(f"Unsupported representation: {representation}")

    return xtrain, xtest, dt_train, dt_test


def build_loader(xtrain, dt_train, batch_size):
    inputs_train = numpy_to_torch(xtrain[:, 0:-1].T, dtype=torch.float32)
    targets_train = numpy_to_torch(xtrain[:, 1:].T, dtype=torch.float32)
    idx = numpy_to_torch(np.arange(inputs_train.shape[0]), dtype=torch.long)
    dt_train = numpy_to_torch(dt_train, dtype=torch.float32)

    train_data = torch.utils.data.TensorDataset(
        *(inputs_train, targets_train, dt_train, idx)
    )
    train_loader = torch.utils.data.DataLoader(
        dataset=train_data, batch_size=batch_size, shuffle=False
    )
    return train_loader


def freeze_region_noise(inputs, sample_count, effective_radius):
    if effective_radius <= 0.0 or sample_count <= 1:
        return None
    return torch.empty(
        (sample_count - 1, *inputs.shape), dtype=inputs.dtype, device=inputs.device
    ).uniform_(-effective_radius, effective_radius)


def compute_batch_losses(
    model,
    inputs,
    targets,
    batch_idx,
    dt_step,
    method,
    physics_mode,
    damp_b,
    lamb,
    rho,
    region_samples,
    region_max_radius,
    region_gradient_variance,
    constraint_method="penalty",
    alm_dual_batch=None,
    alm_penalty=1.0,
    region_noise=None,
):
    preds = torchdiffeq.odeint(
        model,
        inputs,
        torch.tensor([0.0, dt_step], dtype=inputs.dtype, device=inputs.device),
        method=method,
    )[-1, :, :]
    loss_fn = torch.nn.MSELoss().to(inputs.device)
    L1 = loss_fn(targets, preds)

    if physics_mode == "none":
        L2 = torch.zeros((), dtype=preds.dtype, device=preds.device)
        L3 = torch.zeros((), dtype=preds.dtype, device=preds.device)
    elif physics_mode == "sphere":
        g = preds[:, 0] ** 2 + preds[:, 1] ** 2 + preds[:, 2] ** 2 - 1.0
        L2 = torch.mean(torch.abs(g))
        L3 = torch.mean(g**2)
    elif physics_mode in {"pinn", "pinn_region"}:
        if inputs.shape[1] != 2:
            raise ValueError(
                f"physics_mode='{physics_mode}' expects state representation with inputs=[theta, omega]."
            )

        if physics_mode == "pinn_region":
            sample_count = max(1, int(region_samples))
            effective_radius = float(
                np.clip(
                    rho / max(region_gradient_variance, 1e-6),
                    a_min=0.0,
                    a_max=region_max_radius,
                )
            )
            if region_noise is None:
                region_noise = freeze_region_noise(inputs, sample_count, effective_radius)
            if region_noise is not None:
                sampled_inputs = [inputs]
                for sample_noise in region_noise:
                    sampled_inputs.append(inputs + sample_noise)
                region_inputs = torch.cat(sampled_inputs, dim=0)
            else:
                region_inputs = inputs
        else:
            region_inputs = inputs

        theta = region_inputs[:, 0]
        omega = region_inputs[:, 1]
        f_pred = model(torch.tensor(0.0, dtype=inputs.dtype, device=inputs.device), region_inputs)
        residual_theta = f_pred[:, 0] - omega
        residual_omega = f_pred[:, 1] + damp_b * omega + torch.sin(theta)
        residual = torch.stack((residual_theta, residual_omega), dim=1)
        L2 = torch.mean(torch.abs(residual))
        L3 = (dt_step**2) * torch.mean(residual**2)
    else:
        raise ValueError(f"Unsupported physics_mode: {physics_mode}")

    print('loss :', L1, L3)
    if constraint_method == "penalty":
        if lamb != 0.0 and physics_mode != "none":
            L = L1 + lamb * L3
        else:
            L = L1
    elif constraint_method == "alm":
        if physics_mode != "sphere":
            raise ValueError("constraint_method='alm' is currently supported only for physics_mode='sphere'.")
        if alm_dual_batch is None:
            raise ValueError("constraint_method='alm' requires alm_dual_batch for physics_mode='sphere'.")
        dual_term = torch.mean(alm_dual_batch * g)
        L = L1 + dual_term + 0.5 * alm_penalty * L3
    else:
        raise ValueError(f"Unsupported constraint_method: {constraint_method}")

    return L1, L2, L3, L, g if physics_mode == "sphere" else None


def loader_to_full_batch(data):
    inputs_all = []
    targets_all = []
    dt_all = []
    idx_all = []
    for inputs, targets, dt, idx in data:
        inputs_all.append(inputs)
        targets_all.append(targets)
        dt_all.append(dt)
        idx_all.append(idx)
    return (
        torch.cat(inputs_all, dim=0),
        torch.cat(targets_all, dim=0),
        torch.cat(dt_all, dim=0),
        torch.cat(idx_all, dim=0),
    )


def train_odenet(
    data,
    model,
    method="euler",
    learning_rate=1e-3,
    weight_decay=0.0,
    epochs=400,
    opti="Adam",
    lamb=0.0,
    rho=0.0,
    physics_mode="sphere",
    damp_b=0.0,
    optimizer_name="Adam",
    updates_per_epoch=None,
    region_samples=4,
    region_history=10,
    region_max_radius=0.05,
    nncg_rank=10,
    nncg_mu=1e-2,
    nncg_cg_tol=1e-5,
    nncg_cg_max_iters=100,
    nncg_precond_update_freq=1,
    nncg_switch_epoch=None,
    constraint_method="penalty",
    alm_penalty=1.0,
    alm_penalty_growth=1.0,
):
    def build_nncg():
        return NysNewtonCG(
            model.parameters(),
            lr=learning_rate,
            rank=nncg_rank,
            mu=nncg_mu,
            cg_tol=nncg_cg_tol,
            cg_max_iters=nncg_cg_max_iters,
            line_search_fn="armijo",
        )

    if optimizer_name == "Adam":
        optim = torch.optim.Adam(model.parameters(), learning_rate, weight_decay=weight_decay)
        current_optimizer_name = "Adam"
    elif optimizer_name == "SGD":
        optim = torch.optim.SGD(model.parameters(), learning_rate, weight_decay=weight_decay)
        current_optimizer_name = "SGD"
    elif optimizer_name == "NNCG":
        optim = build_nncg()
        current_optimizer_name = "NNCG"
    elif optimizer_name == "Adam_NNCG":
        optim = torch.optim.Adam(model.parameters(), learning_rate, weight_decay=weight_decay)
        current_optimizer_name = "Adam"
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    losses1 = []
    losses2 = []
    losses3 = []
    total_losses = []

    lr_scheduler = None
    if current_optimizer_name in {"Adam", "SGD"}:
        lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optim, gamma=0.995)

    if updates_per_epoch is None:
        updates_per_epoch = len(data)
    updates_per_epoch = max(1, int(updates_per_epoch))
    region_gradient_history = []
    region_gradient_variance = 1.0
    full_batch = loader_to_full_batch(data) if optimizer_name in {"NNCG", "Adam_NNCG"} else None
    if constraint_method == "alm" and physics_mode != "sphere":
        raise ValueError("constraint_method='alm' is currently supported only for physics_mode='sphere'.")
    full_batch_size = len(data.dataset)
    alm_dual_state = (
        torch.zeros(full_batch_size, dtype=torch.float32)
        if constraint_method == "alm" and physics_mode == "sphere"
        else None
    )
    switch_epoch = None
    if optimizer_name == "Adam_NNCG":
        if nncg_switch_epoch is None:
            switch_epoch = max(1, epochs // 2)
        else:
            switch_epoch = max(0, int(nncg_switch_epoch))

    for epoch_idx in range(epochs):
        epoch_l1 = 0.0
        epoch_l2 = 0.0
        epoch_l3 = 0.0
        epoch_l = 0.0
        history_size = max(1, int(region_history))

        if optimizer_name == "Adam_NNCG" and current_optimizer_name == "Adam" and epoch_idx >= switch_epoch:
            optim = build_nncg()
            current_optimizer_name = "NNCG"
            lr_scheduler = None

        if current_optimizer_name == "NNCG":
            inputs, targets, dt, _idx = full_batch
            model.train()
            dt_step = float(dt[0].item())
            batch_idx = _idx.long()
            region_noise = None
            if physics_mode == "pinn_region":
                effective_radius = float(
                    np.clip(
                        rho / max(region_gradient_variance, 1e-6),
                        a_min=0.0,
                        a_max=region_max_radius,
                    )
                )
                region_noise = freeze_region_noise(inputs, max(1, int(region_samples)), effective_radius)

            def closure():
                optim.zero_grad()
                L1, L2, L3, L, _g = compute_batch_losses(
                    model=model,
                    inputs=inputs,
                    targets=targets,
                    batch_idx=batch_idx,
                    dt_step=dt_step,
                    method=method,
                    physics_mode=physics_mode,
                    damp_b=damp_b,
                    lamb=lamb,
                    rho=rho,
                    region_samples=region_samples,
                    region_max_radius=region_max_radius,
                    region_gradient_variance=region_gradient_variance,
                    constraint_method=constraint_method,
                    alm_dual_batch=(
                        alm_dual_state[batch_idx].to(device=inputs.device, dtype=inputs.dtype)
                        if alm_dual_state is not None
                        else None
                    ),
                    alm_penalty=alm_penalty,
                    region_noise=region_noise,
                )
                grad_tuple = torch.autograd.grad(L, model.parameters(), create_graph=True)
                return L, grad_tuple

            if (epoch_idx % max(1, int(nncg_precond_update_freq))) == 0:
                _, grad_tuple = closure()
                optim.update_preconditioner(grad_tuple)

            loss_tensor, flat_grad = optim.step(closure)
            with torch.no_grad():
                L1, L2, L3, L, g = compute_batch_losses(
                    model=model,
                    inputs=inputs,
                    targets=targets,
                    batch_idx=batch_idx,
                    dt_step=dt_step,
                    method=method,
                    physics_mode=physics_mode,
                    damp_b=damp_b,
                    lamb=lamb,
                    rho=rho,
                    region_samples=region_samples,
                    region_max_radius=region_max_radius,
                    region_gradient_variance=region_gradient_variance,
                    constraint_method=constraint_method,
                    alm_dual_batch=(
                        alm_dual_state[batch_idx].to(device=inputs.device, dtype=inputs.dtype)
                        if alm_dual_state is not None
                        else None
                    ),
                    alm_penalty=alm_penalty,
                    region_noise=region_noise,
                )
            if alm_dual_state is not None and g is not None:
                alm_dual_state[batch_idx] = (
                    alm_dual_state[batch_idx] + alm_penalty * g.detach().cpu().float()
                )
            if physics_mode == "pinn_region":
                flat_grad_np = flat_grad.cpu().numpy()
                region_gradient_history.append(flat_grad_np)
                region_gradient_history = region_gradient_history[-history_size:]
                grad_hist = np.array(region_gradient_history)
                region_gradient_variance = float(
                    (np.std(grad_hist, axis=0) / (np.mean(np.abs(grad_hist), axis=0) + 1e-6)).mean()
                )
                if not np.isfinite(region_gradient_variance) or region_gradient_variance <= 0.0:
                    region_gradient_variance = 1.0

            epoch_l1 = float(L1.detach().cpu().item())
            epoch_l2 = float(L2.detach().cpu().item())
            epoch_l3 = float(L3.detach().cpu().item())
            epoch_l = float(L.detach().cpu().item())
        else:
            data_iter = iter(data)
            for _step in range(updates_per_epoch):
                try:
                    inputs, targets, dt, _idx = next(data_iter)
                except StopIteration:
                    data_iter = iter(data)
                    inputs, targets, dt, _idx = next(data_iter)

                model.train()
                dt_step = float(dt[0].item())
                batch_idx = _idx.long()
                optim.zero_grad()
                L1, L2, L3, L, g = compute_batch_losses(
                    model=model,
                    inputs=inputs,
                    targets=targets,
                    batch_idx=batch_idx,
                    dt_step=dt_step,
                    method=method,
                    physics_mode=physics_mode,
                    damp_b=damp_b,
                    lamb=lamb,
                    rho=rho,
                    region_samples=region_samples,
                    region_max_radius=region_max_radius,
                    region_gradient_variance=region_gradient_variance,
                    constraint_method=constraint_method,
                    alm_dual_batch=(
                        alm_dual_state[batch_idx].to(device=inputs.device, dtype=inputs.dtype)
                        if alm_dual_state is not None
                        else None
                    ),
                    alm_penalty=alm_penalty,
                )
                L.backward()

                if physics_mode == "pinn_region":
                    grad_parts = []
                    for p in model.parameters():
                        if p.grad is not None:
                            grad_parts.append(p.grad.detach().reshape(-1))
                    if grad_parts:
                        flat_grad = torch.cat(grad_parts).cpu().numpy()
                        region_gradient_history.append(flat_grad)
                        region_gradient_history = region_gradient_history[-history_size:]
                        grad_hist = np.array(region_gradient_history)
                        region_gradient_variance = float(
                            (
                                np.std(grad_hist, axis=0)
                                / (np.mean(np.abs(grad_hist), axis=0) + 1e-6)
                            ).mean()
                        )
                        if not np.isfinite(region_gradient_variance) or region_gradient_variance <= 0.0:
                            region_gradient_variance = 1.0

                optim.step()
                if alm_dual_state is not None and g is not None:
                    alm_dual_state[batch_idx] = (
                        alm_dual_state[batch_idx] + alm_penalty * g.detach().cpu().float()
                    )
                epoch_l1 += float(L1.detach().cpu().item())
                epoch_l2 += float(L2.detach().cpu().item())
                epoch_l3 += float(L3.detach().cpu().item())
                epoch_l += float(L.detach().cpu().item())

            epoch_l1 /= updates_per_epoch
            epoch_l2 /= updates_per_epoch
            epoch_l3 /= updates_per_epoch
            epoch_l /= updates_per_epoch
            if lr_scheduler is not None:
                lr_scheduler.step()

        if alm_dual_state is not None:
            alm_penalty *= alm_penalty_growth

        losses1.append(epoch_l1)
        losses2.append(epoch_l2)
        losses3.append(epoch_l3)
        total_losses.append(epoch_l)

    return (
        model,
        np.array(losses1, dtype=float),
        np.array(losses2, dtype=float),
        np.array(losses3, dtype=float),
        np.array(total_losses, dtype=float),
    )


def trajectory_metrics(data, model, dt, method="euler"):
    loss_fn = torch.nn.MSELoss(reduction="mean").to("cpu")
    with torch.no_grad():
        dt_step = float(dt[0].item()) if torch.is_tensor(dt) else float(dt[0])
        preds = torchdiffeq.odeint(
            model,
            data.T[:-1, :],
            torch.tensor([0.0, dt_step], dtype=data.dtype, device=data.device),
            method=method,
        )[-1, :, :]
        targets = data.T[1:, :]
        mse = loss_fn(targets, preds)
        sse = torch.sum((targets - preds) ** 2)
        per_step = torch.norm(preds - targets, dim=1) / torch.clamp(
            torch.norm(targets, dim=1), min=1e-12
        )
    return float(mse.item()), float(sse.item()), per_step.cpu().numpy()


def rollout_metrics(data, model, dt, method="euler"):
    loss_fn = torch.nn.MSELoss(reduction="mean").to("cpu")
    with torch.no_grad():
        dt_step = float(dt[0].item()) if torch.is_tensor(dt) else float(dt[0])
        pred_states = [data[:, 0]]
        time_grid = torch.tensor([0.0, dt_step], dtype=data.dtype, device=data.device)

        for _ in range(data.shape[1] - 1):
            next_state = torchdiffeq.odeint(
                model,
                pred_states[-1].unsqueeze(0),
                time_grid,
                method=method,
            )[-1, 0, :]
            pred_states.append(next_state)

        preds = torch.stack(pred_states, dim=1)
        error = preds[:, 1:] - data[:, 1:]
        mse = loss_fn(preds[:, 1:].T, data[:, 1:].T)
        sse = torch.sum(error**2)
        per_step = torch.norm(error.T, dim=1) / torch.clamp(
            torch.norm(data[:, 1:].T, dim=1), min=1e-12
        )
    return float(mse.item()), float(sse.item()), per_step.cpu().numpy()


def plot_heatmap(
    matrix,
    x_values,
    y_values,
    title,
    out_path,
    x_label,
    y_label,
    boundary_data=None,
    regime_overlay=None,
    show_y_axis=True,
    boundary_percentile=70.0,
):
    fig, ax = plt.subplots(figsize=(5, 4))
    mat = np.array(matrix, dtype=float)
    x_idx, y_idx = np.meshgrid(np.arange(len(x_values)), np.arange(len(y_values)))

    mat_filled = np.ma.filled(np.ma.masked_invalid(mat), np.nan)
    if mat_filled.shape[0] > 5 and mat_filled.shape[1] > 5:
        mat_smooth = gaussian_filter(mat_filled, sigma=0.1)
    else:
        mat_smooth = mat_filled
    mat_smooth = np.ma.array(mat_smooth, mask=np.isnan(mat_filled))

    vmin = np.nanmin(mat_filled)
    vmax = np.nanmax(mat_filled)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin = 0.0 if not np.isfinite(vmin) else vmin
        vmax = vmin + 1e-8

    cmap = truncated_cmap("viridis_r", minval=0.0, maxval=0.8)
    levels = np.linspace(vmin, vmax, 100)
    pos = ax.contourf(
        x_idx,
        y_idx,
        mat_smooth,
        levels=levels,
        cmap=cmap,
        extend="both",
        antialiased=False,
    )
    collections = getattr(pos, "collections", None)
    if collections:
        for collection in collections:
            collection.set_rasterized(True)
    else:
        pos.set_rasterized(True)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(len(x_values)))
    ax.set_yticks(np.arange(len(y_values)))

    def fmt_tick(v):
        return f"{v:.1f}".rstrip("0").rstrip(".")

    def build_value_ticks(values, base_step=10.0, max_ticks=8):
        values_arr = np.array(values, dtype=float)
        if values_arr.size == 0 or not np.all(np.isfinite(values_arr)):
            return None, None
        if values_arr.size == 1:
            return np.array([0.0]), [fmt_tick(values_arr[0])]

        tick_min = np.ceil(values_arr.min() / base_step) * base_step
        tick_max = np.floor(values_arr.max() / base_step) * base_step
        if tick_min > tick_max:
            return None, None

        tick_values = np.arange(tick_min, tick_max + 0.5 * base_step, base_step)
        if tick_values.size == 0:
            return None, None

        if tick_values.size > max_ticks:
            stride = int(np.ceil(tick_values.size / max_ticks))
            tick_values = tick_values[::stride]

        tick_positions = np.interp(
            tick_values,
            values_arr,
            np.arange(values_arr.size, dtype=float),
        )
        tick_labels = [str(int(round(v))) for v in tick_values]
        return tick_positions, tick_labels

    x_labels = [fmt_tick(v) for v in x_values]
    if len(x_labels) > 10:
        step = int(np.ceil(len(x_labels) / 10))
        x_tick_idx = np.arange(0, len(x_labels), step)
        ax.set_xticks(x_tick_idx)
        ax.set_xticklabels([x_labels[i] for i in x_tick_idx])
    else:
        ax.set_xticklabels(x_labels)

    y_tick_positions, y_tick_labels = build_value_ticks(y_values, base_step=10.0, max_ticks=8)
    if y_tick_positions is not None and y_tick_labels is not None:
        ax.set_yticks(y_tick_positions)
        ax.set_yticklabels(y_tick_labels)
    else:
        y_values_arr = np.array(y_values, dtype=float)
        y_is_int = np.allclose(y_values_arr, np.round(y_values_arr), atol=1e-6)
        if y_is_int:
            y_labels = [str(int(round(v))) for v in y_values_arr]
        else:
            y_labels = [fmt_tick(v) for v in y_values_arr]

        if len(y_labels) > 8:
            step = int(np.ceil(len(y_labels) / 8))
            tick_idx = np.arange(0, len(y_labels), step)
            ax.set_yticks(tick_idx)
            ax.set_yticklabels([y_labels[i] for i in tick_idx])
        else:
            ax.set_yticklabels(y_labels)
    ax.set_xlabel(x_label, fontsize=15)
    if show_y_axis:
        ax.set_ylabel(y_label, fontsize=15)
    else:
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=False)
    ax.set_title(title, fontsize=15)
    ax.tick_params(axis="both", labelsize=12)
    ax.tick_params(which="both", width=0)
    # Keep axes increasing left->right and bottom->top for interpretability.

    if boundary_data and "training_loss" in boundary_data and "test_error" in boundary_data:
        train_raw = np.array(boundary_data["training_loss"], dtype=float)
        test_raw = np.array(boundary_data["test_error"], dtype=float)
        smooth_sigma = 0.7
        train_smooth = gaussian_filter(train_raw, sigma=smooth_sigma)
        test_smooth = gaussian_filter(test_raw, sigma=smooth_sigma)

        q = float(np.clip(boundary_percentile, 0.0, 100.0))
        train_thresh = np.nanpercentile(train_smooth, q)
        test_thresh = np.nanpercentile(test_smooth, q)
        train_buffer = 0.0
        test_buffer = 0.0

        if np.isfinite(test_thresh) and test_thresh > 0:
            test_masked = np.ma.masked_where(
                train_smooth > (train_thresh + train_buffer), test_smooth
            )
            ax.contour(
                x_idx,
                y_idx,
                test_masked,
                levels=[test_thresh],
                colors="white",
                linewidths=2.5,
                linestyles="dashed",
                alpha=0.9,
            )
        if np.isfinite(train_thresh) and train_thresh > 0:
            ax.contour(
                x_idx,
                y_idx,
                train_smooth,
                levels=[train_thresh],
                colors="white",
                linewidths=2.5,
                linestyles="solid",
                alpha=0.9,
            )
    else:
        boundary = extract_boundary_polygon(
            mat,
            smoothing_sigma=1.0,
            threshold_ratio=float(np.clip(100.0 - boundary_percentile, 0.0, 100.0)) / 100.0,
            use_binary_mask=False,
        )
        if boundary and boundary.get("polygon") is not None:
            poly = boundary["polygon"]
            ax.plot(poly[:, 1], poly[:, 0], color="white", linewidth=2.5, alpha=0.9)
            if boundary.get("start_point") is not None:
                peak_x, peak_y = boundary["start_point"]
                ax.plot(
                    peak_x,
                    peak_y,
                    marker="D",
                    markersize=6,
                    markerfacecolor="none",
                    markeredgecolor="white",
                    markeredgewidth=1.4,
                    linestyle="None",
                )

    if regime_overlay:
        for regime_id, (x_pos, y_pos) in regime_overlay.get("labels", {}).items():
            name = REGIME_NAMES.get(regime_id)
            if not name:
                continue
            txt = ax.text(x_pos, y_pos, name, ha="center", va="center", **REGIME_LABEL_STYLE)
            txt.set_path_effects(TEXT_PATH_EFFECTS)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.1)
    cbar = fig.colorbar(pos, cax=cax)
    max_abs = np.nanmax(np.abs([vmin, vmax]))
    if not np.isfinite(max_abs) or max_abs == 0:
        exponent = 0
    else:
        exponent = int(np.floor(np.log10(max_abs)))
    scale = 10**exponent

    def cb_formatter(val, _pos=None):
        if not np.isfinite(val):
            return ""
        return f"{val / scale:.1f}"

    cbar.formatter = FuncFormatter(cb_formatter)
    cbar.update_ticks()
    cbar.ax.set_title(f"e{exponent:+d}", fontsize=12, pad=2)
    cbar.ax.tick_params(labelsize=12)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fmt_tag(val: float) -> str:
    return f"{val:.3f}".rstrip("0").rstrip(".")


def main():
    parser = argparse.ArgumentParser(
        description="Sweep b vs training horizon for nonlinear pendulum with physics loss."
    )
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--optimizer",
        type=str,
        default="Adam",
        choices=["Adam", "SGD", "NNCG", "Adam_NNCG"],
        help="Optimizer to use. NNCG runs full-batch on the current loss; Adam_NNCG switches from Adam to NNCG.",
    )
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--out-dir", type=str, default="sweep_horizon_physics_outputs")
    parser.add_argument(
        "--lamb",
        type=float,
        default=1.0,
        help="Physics penalty multiplier (lambda). Set 0.0 to disable physics loss.",
    )
    parser.add_argument(
        "--constraint-method",
        type=str,
        default="penalty",
        choices=["penalty", "alm"],
        help="Constraint handling for sphere physics. Default 'penalty' preserves prior experiment behavior.",
    )
    parser.add_argument(
        "--alm-penalty",
        type=float,
        default=1.0,
        help="Initial quadratic penalty used by ALM when constraint_method='alm'.",
    )
    parser.add_argument(
        "--alm-penalty-growth",
        type=float,
        default=1.0,
        help="Per-epoch multiplier for the ALM quadratic penalty. Use 1.0 to keep it fixed.",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=1.0,
        help="Base region radius for physics_mode='pinn_region'. Effective radius is trust-calibrated and clipped.",
    )
    parser.add_argument(
        "--physics-mode",
        type=str,
        default="pinn",
        choices=["none", "sphere", "pinn", "pinn_region"],
        help="Physics regularizer: none, sphere constraint, pointwise PINN residual, or region-averaged PINN residual.",
    )
    parser.add_argument(
        "--region-samples",
        type=int,
        default=4,
        help="Monte Carlo samples per training state for physics_mode='pinn_region' (includes the original point).",
    )
    parser.add_argument(
        "--region-history",
        type=int,
        default=10,
        help="Number of recent gradient vectors used for trust-region calibration in physics_mode='pinn_region'.",
    )
    parser.add_argument(
        "--region-max-radius",
        type=float,
        default=0.05,
        help="Maximum perturbation radius for physics_mode='pinn_region'.",
    )
    parser.add_argument("--fixed-dt", type=float, default=0.05)
    parser.add_argument("--nncg-rank", type=int, default=10)
    parser.add_argument("--nncg-mu", type=float, default=1e-2)
    parser.add_argument("--nncg-cg-tol", type=float, default=1e-5)
    parser.add_argument("--nncg-cg-max-iters", type=int, default=100)
    parser.add_argument("--nncg-precond-update-freq", type=int, default=1)
    parser.add_argument(
        "--nncg-switch-epoch",
        type=int,
        default=-1,
        help="Epoch at which Adam_NNCG switches from Adam to NNCG. If < 0, uses half the total epochs.",
    )
    parser.add_argument(
        "--updates-per-epoch",
        type=int,
        default=0,
        help=(
            "Optimizer steps per epoch for first-order methods. "
            "If <= 0, uses the maximum batches-per-epoch across the sweep so low-sample cases are not undertrained."
        ),
    )
    parser.add_argument("--test-horizon", type=float, default=20.0)
    parser.add_argument("--fixed-test-dt", type=float, default=0.5)
    parser.add_argument(
        "--boundary-percentile",
        type=float,
        default=75.0,
        help="Boundary contour percentile (0-100) used for plotting overlays.",
    )
    parser.add_argument(
        "--load-results",
        type=str,
        default="",
        help="Path to a sweep_results.json to skip training and only plot.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_label = "Number of Samples"
    state_representation = "state" if args.physics_mode in {"pinn", "pinn_region"} else "embedded"
    state_dim = 2 if state_representation == "state" else 3
    if args.constraint_method == "alm" and args.physics_mode != "sphere":
        raise ValueError("constraint_method='alm' is currently supported only for physics_mode='sphere'.")

    if args.load_results:
        with Path(args.load_results).open("r") as f:
            loaded = json.load(f)
        b_values = loaded["b_values"]
        horizon_values = loaded["horizon_values"]
        train_loss_matrix = np.array(loaded["train_loss_matrix"], dtype=float)
        test_error_matrix = np.array(loaded["test_error_matrix"], dtype=float)
        train_sse_matrix = np.array(loaded["train_sse_matrix"], dtype=float)
        test_sse_matrix = np.array(loaded["test_sse_matrix"], dtype=float)
        train_data_loss_matrix = np.array(
            loaded.get("train_data_loss_matrix", train_loss_matrix), dtype=float
        )
        train_physics_loss_matrix = np.array(
            loaded.get("train_physics_loss_matrix", np.zeros_like(train_loss_matrix)), dtype=float
        )
        train_total_loss_matrix = np.array(
            loaded.get("train_total_loss_matrix", train_loss_matrix), dtype=float
        )
        test_rollout_error_matrix = np.array(
            loaded.get("test_rollout_error_matrix", test_error_matrix), dtype=float
        )
        test_rollout_sse_matrix = np.array(
            loaded.get("test_rollout_sse_matrix", test_sse_matrix), dtype=float
        )
        dt = float(loaded.get("fixed_dt", args.fixed_dt))
        args.physics_mode = loaded.get("physics_mode", args.physics_mode)
        args.constraint_method = loaded.get("constraint_method", args.constraint_method)
        args.alm_penalty = float(loaded.get("alm_penalty", args.alm_penalty))
        args.alm_penalty_growth = float(loaded.get("alm_penalty_growth", args.alm_penalty_growth))
        if args.constraint_method == "alm" and args.physics_mode != "sphere":
            raise ValueError("Loaded results request constraint_method='alm' with unsupported physics_mode.")
    else:
        b_values = np.linspace(1.0, 0.1, 12).tolist()
        horizon_values = np.linspace(1.0, 20.0, 12).tolist()

        train_loss_matrix = np.zeros((len(horizon_values), len(b_values)))
        test_error_matrix = np.zeros((len(horizon_values), len(b_values)))
        train_sse_matrix = np.zeros((len(horizon_values), len(b_values)))
        test_sse_matrix = np.zeros((len(horizon_values), len(b_values)))
        train_data_loss_matrix = np.zeros((len(horizon_values), len(b_values)))
        train_physics_loss_matrix = np.zeros((len(horizon_values), len(b_values)))
        train_total_loss_matrix = np.zeros((len(horizon_values), len(b_values)))
        test_rollout_error_matrix = np.zeros((len(horizon_values), len(b_values)))
        test_rollout_sse_matrix = np.zeros((len(horizon_values), len(b_values)))

        max_pairs = max(1, len(np.arange(0, max(horizon_values), args.fixed_dt)) - 1)
        max_batches_per_epoch = int(np.ceil(max_pairs / args.batch_size))
        default_updates_per_epoch = max(1, max_batches_per_epoch)
        sweep_updates_per_epoch = (
            int(args.updates_per_epoch)
            if int(args.updates_per_epoch) > 0
            else default_updates_per_epoch
        )
        print(f"Using updates_per_epoch={sweep_updates_per_epoch}")

        for i, horizon in enumerate(horizon_values):
            for j, b in enumerate(b_values):
                dt = args.fixed_dt
                tmax_train = horizon
                tmax_test = args.test_horizon
                print(
                    f"Running b={b}, T_train={tmax_train}, dt={dt}, "
                    f"lamb={args.lamb}, rho={args.rho}, physics_mode={args.physics_mode}, optimizer={args.optimizer}"
                )

                set_seed(args.seed)

                xtrain, _, dt_train, _ = build_data(
                    b=b,
                    dt=dt,
                    dt_test=args.fixed_test_dt,
                    tmax=tmax_train,
                    train_theta=1.7,
                    test_theta=2.8,
                    representation=state_representation,
                )
                _, xtest, _, dt_test = build_data(
                    b=b,
                    dt=dt,
                    dt_test=args.fixed_test_dt,
                    tmax=tmax_test,
                    train_theta=1.7,
                    test_theta=2.8,
                    representation=state_representation,
                )
                train_loader = build_loader(xtrain, dt_train, args.batch_size)

                net = ShallowODE(
                    in_dim=state_dim, hidden=args.hidden, out_dim=state_dim, Act=torch.nn.Tanh
                )
                net, loss_l1, _, loss_l3, loss_total = train_odenet(
                    train_loader,
                    model=net,
                    method="euler",
                    learning_rate=args.learning_rate,
                    weight_decay=0.0,
                    epochs=args.epochs,
                    optimizer_name=args.optimizer,
                    lamb=args.lamb,
                    rho=args.rho,
                    physics_mode=args.physics_mode,
                    constraint_method=args.constraint_method,
                    alm_penalty=args.alm_penalty,
                    alm_penalty_growth=args.alm_penalty_growth,
                    damp_b=b,
                    updates_per_epoch=sweep_updates_per_epoch,
                    region_samples=args.region_samples,
                    region_history=args.region_history,
                    region_max_radius=args.region_max_radius,
                    nncg_rank=args.nncg_rank,
                    nncg_mu=args.nncg_mu,
                    nncg_cg_tol=args.nncg_cg_tol,
                    nncg_cg_max_iters=args.nncg_cg_max_iters,
                    nncg_precond_update_freq=args.nncg_precond_update_freq,
                    nncg_switch_epoch=None if args.nncg_switch_epoch < 0 else args.nncg_switch_epoch,
                )
                train_data_loss_matrix[i, j] = loss_l1[-1]
                train_physics_loss_matrix[i, j] = loss_l3[-1]
                train_total_loss_matrix[i, j] = loss_total[-1]

                inputs_train_torch = numpy_to_torch(xtrain, dtype=torch.float32, device="cpu")
                train_mse, train_sse, _ = trajectory_metrics(
                    inputs_train_torch, model=net, dt=dt_train, method="euler"
                )
                train_loss_matrix[i, j] = train_mse
                train_sse_matrix[i, j] = train_sse

                inputs_test_torch = numpy_to_torch(xtest, dtype=torch.float32, device="cpu")
                test_mse, test_sse, _ = trajectory_metrics(
                    inputs_test_torch, model=net, dt=dt_test, method="euler"
                )
                test_rollout_mse, test_rollout_sse, _ = rollout_metrics(
                    inputs_test_torch, model=net, dt=dt_test, method="euler"
                )
                test_error_matrix[i, j] = test_mse
                test_sse_matrix[i, j] = test_sse
                test_rollout_error_matrix[i, j] = test_rollout_mse
                test_rollout_sse_matrix[i, j] = test_rollout_sse

                metrics = {
                    "b": b,
                    "train_horizon": tmax_train,
                    "test_horizon": tmax_test,
                    "fixed_dt": dt,
                    "lamb": args.lamb,
                    "constraint_method": args.constraint_method,
                    "alm_penalty": args.alm_penalty,
                    "alm_penalty_growth": args.alm_penalty_growth,
                    "rho": args.rho,
                    "physics_mode": args.physics_mode,
                    "optimizer": args.optimizer,
                    "nncg_switch_epoch": None if args.nncg_switch_epoch < 0 else args.nncg_switch_epoch,
                    "num_steps": int(xtrain.shape[1] - 1),
                    "train_data_loss": float(loss_l1[-1]),
                    "train_physics_loss": float(loss_l3[-1]),
                    "train_total_loss": float(loss_total[-1]),
                    "train_mse": train_mse,
                    "train_sse": train_sse,
                    "test_mse": test_mse,
                    "test_sse": test_sse,
                    "test_rollout_mse": test_rollout_mse,
                    "test_rollout_sse": test_rollout_sse,
                }
                case_name = f"b{fmt_tag(b)}_hor{fmt_tag(tmax_train)}.json"
                with (out_dir / case_name).open("w") as f:
                    json.dump(metrics, f, indent=2)

    dt = args.fixed_dt
    nt_values = [t / dt for t in horizon_values]

    inv_b_values = 1.0 / np.array(b_values, dtype=float)
    x_order = np.argsort(inv_b_values)
    inv_b_sorted = inv_b_values[x_order].tolist()
    train_loss_plot = train_loss_matrix[:, x_order]
    test_error_plot = test_error_matrix[:, x_order]
    train_sse_plot = train_sse_matrix[:, x_order]
    test_sse_plot = test_sse_matrix[:, x_order]
    train_data_loss_plot = train_data_loss_matrix[:, x_order]
    train_physics_loss_plot = train_physics_loss_matrix[:, x_order]
    train_total_loss_plot = train_total_loss_matrix[:, x_order]
    test_rollout_error_plot = test_rollout_error_matrix[:, x_order]
    test_rollout_sse_plot = test_rollout_sse_matrix[:, x_order]

    x_label = "1/b"
    regime_overlay = build_regime_overlay_from_shape(train_loss_plot.shape)

    plot_heatmap(
        train_loss_plot,
        inv_b_sorted,
        nt_values,
        "Training Loss",
        out_dir / "train_loss_heatmap.png",
        x_label,
        y_label,
        boundary_data={"training_loss": train_loss_plot, "test_error": test_error_plot},
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        train_data_loss_plot,
        inv_b_sorted,
        nt_values,
        "Train Data Loss (L1)",
        out_dir / "train_data_loss_heatmap.png",
        x_label,
        y_label,
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        train_physics_loss_plot,
        inv_b_sorted,
        nt_values,
        "Train Physics Loss (L_phys)",
        out_dir / "train_physics_loss_heatmap.png",
        x_label,
        y_label,
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        train_total_loss_plot,
        inv_b_sorted,
        nt_values,
        "Train Total Loss",
        out_dir / "train_total_loss_heatmap.png",
        x_label,
        y_label,
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        test_error_plot,
        inv_b_sorted,
        nt_values,
        "Test Error",
        out_dir / "test_error_heatmap.png",
        x_label,
        y_label,
        boundary_data={"training_loss": train_loss_plot, "test_error": test_error_plot},
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        test_rollout_error_plot,
        inv_b_sorted,
        nt_values,
        "Test Rollout MSE",
        out_dir / "test_rollout_error_heatmap.png",
        x_label,
        y_label,
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        train_sse_plot,
        inv_b_sorted,
        nt_values,
        "Training error (SSE)",
        out_dir / "train_sse_heatmap.png",
        x_label,
        y_label,
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        test_sse_plot,
        inv_b_sorted,
        nt_values,
        "Test error (SSE)",
        out_dir / "test_sse_heatmap.png",
        x_label,
        y_label,
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        test_rollout_sse_plot,
        inv_b_sorted,
        nt_values,
        "Test Rollout Error (SSE)",
        out_dir / "test_rollout_sse_heatmap.png",
        x_label,
        y_label,
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )

    np.save(out_dir / "train_loss_matrix.npy", train_loss_matrix)
    np.save(out_dir / "test_error_matrix.npy", test_error_matrix)
    np.save(out_dir / "train_sse_matrix.npy", train_sse_matrix)
    np.save(out_dir / "test_sse_matrix.npy", test_sse_matrix)
    np.save(out_dir / "train_data_loss_matrix.npy", train_data_loss_matrix)
    np.save(out_dir / "train_physics_loss_matrix.npy", train_physics_loss_matrix)
    np.save(out_dir / "train_total_loss_matrix.npy", train_total_loss_matrix)
    np.save(out_dir / "test_rollout_error_matrix.npy", test_rollout_error_matrix)
    np.save(out_dir / "test_rollout_sse_matrix.npy", test_rollout_sse_matrix)

    with (out_dir / "sweep_results.json").open("w") as f:
        json.dump(
            {
                "b_values": b_values,
                "horizon_values": horizon_values,
                "fixed_dt": args.fixed_dt,
                "test_horizon": args.test_horizon,
                "lamb": args.lamb,
                "constraint_method": args.constraint_method,
                "alm_penalty": args.alm_penalty,
                "alm_penalty_growth": args.alm_penalty_growth,
                "rho": args.rho,
                "physics_mode": args.physics_mode,
                "optimizer": args.optimizer,
                "nncg_switch_epoch": None if args.nncg_switch_epoch < 0 else args.nncg_switch_epoch,
                "train_loss_matrix": train_loss_matrix.tolist(),
                "test_error_matrix": test_error_matrix.tolist(),
                "train_sse_matrix": train_sse_matrix.tolist(),
                "test_sse_matrix": test_sse_matrix.tolist(),
                "train_data_loss_matrix": train_data_loss_matrix.tolist(),
                "train_physics_loss_matrix": train_physics_loss_matrix.tolist(),
                "train_total_loss_matrix": train_total_loss_matrix.tolist(),
                "test_rollout_error_matrix": test_rollout_error_matrix.tolist(),
                "test_rollout_sse_matrix": test_rollout_sse_matrix.tolist(),
            },
            f,
            indent=2,
        )

    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
