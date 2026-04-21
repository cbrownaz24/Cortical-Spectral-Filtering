import os
from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

def _gaussian_causal_kernel(sigma_bins: float, cutoff: float = 3.0) -> np.ndarray:
    L = int(np.ceil(cutoff * sigma_bins))
    t = np.arange(L + 1)
    k = np.exp(-0.5 * (t / sigma_bins) ** 2)
    k /= k.sum()
    return k[::-1]  # so that convolution with origin at the end is causal


def causal_smooth(x: np.ndarray, sigma_bins: float) -> np.ndarray:
    k = _gaussian_causal_kernel(sigma_bins)
    L = len(k)
    pad = np.zeros((x.shape[0], L - 1, x.shape[2]), dtype=x.dtype)
    xp = np.concatenate([pad, x], axis=1)
    out = np.empty_like(x)
    for t in range(x.shape[1]):
        out[:, t, :] = np.einsum("btn,b->tn",
                                 xp[:, t:t + L, :][None, ...][0],
                                 k).reshape(x.shape[0], x.shape[2]) \
            if False else (xp[:, t:t + L, :] * k[None, :, None]).sum(axis=1)
    return out


@dataclass
class MCMazeData:
    spikes_train: np.ndarray   # (n_train, T, n_neurons)  z-scored
    spikes_val:   np.ndarray
    spikes_test:  np.ndarray
    vel_train:    np.ndarray   # (n_train, T, 2) normalized
    vel_val:      np.ndarray
    vel_test:     np.ndarray
    vel_mean:     np.ndarray   # (2,)  for un-normalizing
    vel_std:      np.ndarray
    n_neurons:    int
    T_trial:      int
    dt:           float = 0.005
    spikes_train_raw: np.ndarray | None = None   # for DMD sector calibration


def load_mc_maze(
    data_dir: str = "./data",
    bin_ms: int = 5,
    trial_ms: int = 700,
    sigma_ms: float = 25.0,
    split: tuple[float, float, float] = (0.85, 0.05, 0.10),
    seed: int = 42,
    shuffle_trials: bool = True,
) -> MCMazeData:
    from dandi.dandiapi import DandiAPIClient
    from nlb_tools.nwb_interface import NWBDataset
    import pandas as pd

    os.makedirs(data_dir, exist_ok=True)
    client = DandiAPIClient()
    ds = client.get_dandiset("000128")
    nwb_path = None
    for asset in ds.get_assets():
        if "train_behavior+ecephys.nwb" in asset.path:
            nwb_path = os.path.join(data_dir, asset.path)
            os.makedirs(os.path.dirname(nwb_path), exist_ok=True)
            if not os.path.exists(nwb_path):
                print(f"  downloading {asset.path}...")
                asset.download(nwb_path)
            break
    if nwb_path is None:
        raise RuntimeError("Could not find MC_Maze training NWB file on DANDI.")

    dataset = NWBDataset(nwb_path)
    dataset.resample(bin_ms)
    spike_cols = [c for c in dataset.data.columns if "spikes" in c[0]]
    vel_cols   = [c for c in dataset.data.columns
                  if "hand_vel" in c[0] or "finger_vel" in c[0]]

    T_trial = trial_ms // bin_ms
    spikes_list, vel_list = [], []
    for _, trial in dataset.trial_info.iterrows():
        t0 = trial["start_time"]
        sl = dataset.data.loc[t0: t0 + pd.Timedelta(milliseconds=trial_ms)]
        if len(sl) >= T_trial:
            spikes_list.append(sl[spike_cols].values[:T_trial])
            vel_list.append(sl[vel_cols].values[:T_trial])
    spikes = np.array(spikes_list, dtype=np.float32)
    vels   = np.array(vel_list,    dtype=np.float32)

    if shuffle_trials:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(spikes))
        spikes, vels = spikes[idx], vels[idx]

    n_total = len(spikes)
    n_tr = int(split[0] * n_total)
    n_va = int(split[1] * n_total)
    sp_tr, sp_va, sp_te = np.split(spikes, [n_tr, n_tr + n_va])
    v_tr,  v_va,  v_te  = np.split(vels,   [n_tr, n_tr + n_va])

    # preprocessing — sqrt + causal Gaussian smoothing
    sigma_bins = sigma_ms / bin_ms
    def _prep_spikes(x):
        return causal_smooth(np.sqrt(x + 3 / 8), sigma_bins)
    sp_tr_s = _prep_spikes(sp_tr)
    sp_va_s = _prep_spikes(sp_va)
    sp_te_s = _prep_spikes(sp_te)

    # Z-score using training stats only
    m = sp_tr_s.reshape(-1, sp_tr_s.shape[-1]).mean(0)
    s = sp_tr_s.reshape(-1, sp_tr_s.shape[-1]).std(0) + 1e-8
    sp_tr_s = (sp_tr_s - m) / s
    sp_va_s = (sp_va_s - m) / s
    sp_te_s = (sp_te_s - m) / s

    # normalize velocity
    vm = v_tr.mean(axis=(0, 1))
    vs = v_tr.std(axis=(0, 1)) + 1e-8
    v_tr_n = (v_tr - vm) / vs
    v_va_n = (v_va - vm) / vs
    v_te_n = (v_te - vm) / vs

    return MCMazeData(
        spikes_train=sp_tr_s.astype(np.float32),
        spikes_val=sp_va_s.astype(np.float32),
        spikes_test=sp_te_s.astype(np.float32),
        vel_train=v_tr_n.astype(np.float32),
        vel_val=v_va_n.astype(np.float32),
        vel_test=v_te_n.astype(np.float32),
        vel_mean=vm.astype(np.float32),
        vel_std=vs.astype(np.float32),
        n_neurons=sp_tr.shape[-1],
        T_trial=T_trial,
        dt=bin_ms / 1000.0,
        spikes_train_raw=sp_tr_s.astype(np.float32),  # use smoothed+zscored for DMD
    )


def make_loaders(data: MCMazeData, batch_size: int = 64, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    ds_tr = TensorDataset(torch.from_numpy(data.spikes_train),
                          torch.from_numpy(data.vel_train))
    ds_va = TensorDataset(torch.from_numpy(data.spikes_val),
                          torch.from_numpy(data.vel_val))
    ds_te = TensorDataset(torch.from_numpy(data.spikes_test),
                          torch.from_numpy(data.vel_test))
    return (
        DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(ds_va, batch_size=batch_size, shuffle=False),
        DataLoader(ds_te, batch_size=batch_size, shuffle=False),
    )
