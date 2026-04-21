import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.reshape(-1, y_true.shape[-1])
    y_pred = y_pred.reshape(-1, y_pred.shape[-1])
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean(axis=0, keepdims=True)) ** 2).sum()
    return float(1.0 - ss_res / (ss_tot + 1e-12))

@dataclass
class TrainResult:
    best_val_r2:   float
    test_r2:       float
    test_pred:     np.ndarray            # (n_test, T, 2) un-normalized
    history:       dict                  # per-epoch logs
    n_params:      int
    best_state:    dict                  # state dict of best model (CPU)
    train_time_s:  float
    meta:          dict = field(default_factory=dict)

def _lr_at(step, total_steps, base_lr, warmup_steps):
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(1.0, p)))


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    vel_mean: np.ndarray,
    vel_std:  np.ndarray,
    *,
    epochs: int = 150,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 5,
    patience: int = 25,
    device: str = "cuda",
    grad_clip: float = 1.0,
    aux_weight: float = 0.05,            # NDT auxiliary reconstruction weight
    verbose: bool = True,
) -> TrainResult:
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr, weight_decay=weight_decay,
    )

    vel_mean_t = torch.as_tensor(vel_mean, device=device).float()
    vel_std_t  = torch.as_tensor(vel_std,  device=device).float()

    total_steps = epochs * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)

    best_val_r2  = -np.inf
    best_state   = None
    history = {"train_loss": [], "val_r2": [], "lr": []}
    patience_left = patience
    step = 0
    t0 = time.time()

    uses_aux = hasattr(model, "recon")

    for epoch in range(epochs):
        model.train()
        epoch_loss_sum, n_batches = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total_steps, lr, warmup_steps)

            opt.zero_grad(set_to_none=True)
            if uses_aux:
                y_hat, recon, mask = model(x, return_aux=True)
                loss_main = F.mse_loss(y_hat, y)
                if mask is not None and aux_weight > 0:
                    loss_aux = ((recon - x) ** 2 * mask).sum() \
                               / (mask.sum() + 1e-8)
                    loss = loss_main + aux_weight * loss_aux
                else:
                    loss = loss_main
            else:
                y_hat = model(x)
                loss = F.mse_loss(y_hat, y)

            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
            opt.step()
            epoch_loss_sum += loss.item()
            n_batches += 1
            step += 1

        val_pred, val_true = [], []
        model.eval()
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device); y = y.to(device)
                yh = model(x)
                if isinstance(yh, tuple):
                    yh = yh[0]
                val_pred.append((yh * vel_std_t + vel_mean_t).cpu().numpy())
                val_true.append((y * vel_std_t + vel_mean_t).cpu().numpy())
        val_pred_np = np.concatenate(val_pred, axis=0)
        val_true_np = np.concatenate(val_true, axis=0)
        vr2 = r2_score(val_true_np, val_pred_np)

        history["train_loss"].append(epoch_loss_sum / max(1, n_batches))
        history["val_r2"].append(vr2)
        history["lr"].append(opt.param_groups[0]["lr"])

        improved = vr2 > best_val_r2 + 1e-5
        if improved:
            best_val_r2 = vr2
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1

        if verbose and (epoch % 10 == 0 or improved):
            print(f"  epoch {epoch:3d}  loss={history['train_loss'][-1]:.4f}  "
                  f"val_R2={vr2:.4f}  best={best_val_r2:.4f}  "
                  f"lr={history['lr'][-1]:.2e}"
                  + ("  (*)" if improved else ""))

        if patience_left <= 0:
            if verbose: print(f"  early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    model.eval()
    test_pred, test_true = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device); y = y.to(device)
            yh = model(x)
            if isinstance(yh, tuple):
                yh = yh[0]
            test_pred.append((yh * vel_std_t + vel_mean_t).cpu().numpy())
            test_true.append((y * vel_std_t + vel_mean_t).cpu().numpy())
    tpred = np.concatenate(test_pred, axis=0)
    ttrue = np.concatenate(test_true, axis=0)
    test_r2 = r2_score(ttrue, tpred)

    n_params = sum(p.numel() for p in model.parameters())

    return TrainResult(
        best_val_r2=best_val_r2,
        test_r2=test_r2,
        test_pred=tpred,
        history=history,
        n_params=n_params,
        best_state={k: v.cpu() for k, v in best_state.items()},
        train_time_s=time.time() - t0,
    )
