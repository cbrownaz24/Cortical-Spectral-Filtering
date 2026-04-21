import argparse
import json
import os
import pickle
from dataclasses import asdict

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
})

from cortical_filters import (
    CorticalSector, cortical_spectral_filters, cortical_information_matrix,
    calibrate_sector_from_trials, predicted_effective_dimension,
    hankel_filters, dft_lowpass_filters, quantum_spectral_filters,
)
from model import SpeLDS
from baselines import (
    GRUDecoder, LSTMDecoder, TransformerDecoder, NDTDecoder, LinearDecoder,
    FilterBankSpeLDS,
)
from data import load_mc_maze, make_loaders
from train import train_model, r2_score


def exp_filter_visualization(out_dir="figs"):
    os.makedirs(out_dir, exist_ok=True)
    W = 100
    sector = CorticalSector(
        r_min=0.95, r_max=0.995,
        theta_min=2 * np.pi * 1.0 * 0.005,
        theta_max=2 * np.pi * 3.0 * 0.005,
        dt=0.005,
    )
    kstar = sector.kstar(W)
    print(f"[filter_vis] W={W}, k*_cortex={kstar}")

    M = cortical_information_matrix(W, sector.r_min, sector.r_max,
                                    sector.theta_min, sector.theta_max)
    evals, filters = cortical_spectral_filters(sector, W, k=20,
                                               scale_by_eigval=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))

    ax = axes[0]
    ax.semilogy(range(1, 21), evals / evals[0], "o-", color="#1f77b4", lw=1.5,
                markersize=4)
    ax.axvline(kstar, color="#d62728", ls="--", lw=1.2,
               label=f"$k^*_{{\\mathrm{{cortex}}}}$ = {kstar}")
    ax.set_xlabel("Index $k$")
    ax.set_ylabel(r"$\sigma_k(\mathbf{M}_W) \,/\, \sigma_1$")
    ax.set_title("(a) CIM spectrum: sharp cutoff at $k^*_{\\mathrm{cortex}}$")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    t = np.arange(W) * sector.dt * 1000  # ms
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, kstar))
    for i in range(kstar):
        ax.plot(t, filters[i], color=cols[i], lw=1.2, label=f"$\\phi_{i+1}$")
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Filter value")
    ax.set_title("(b) Cortical spectral filters (top $k^*_{\\mathrm{cortex}}$)")
    ax.legend(fontsize=8, loc="upper right", ncol=2); ax.grid(alpha=0.3)

    ax = axes[2]
    freqs = np.fft.rfftfreq(W, d=sector.dt)
    for i in range(kstar):
        P = np.abs(np.fft.rfft(filters[i])) ** 2
        ax.plot(freqs, P / P.max(), color=cols[i], lw=1.2, label=f"$\\phi_{i+1}$")
    ax.axvspan(sector.freq_min_hz, sector.freq_max_hz, color="#d62728",
               alpha=0.10, label="Motor band")
    ax.set_xlim([0, 10])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized PSD")
    ax.set_title("(c) Filters concentrate at motor frequencies")
    ax.legend(fontsize=8, loc="upper right", ncol=2); ax.grid(alpha=0.3)

    plt.tight_layout()
    outpath = os.path.join(out_dir, "fig1_filters.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[filter_vis] wrote {outpath}")
    return outpath


def exp_phase_transition(data, sector, out_dir="figs", n_trials_repeat=3,
                         device="cuda"):
    os.makedirs(out_dir, exist_ok=True)
    W = data.T_trial  # use full-trial window
    kstar = sector.kstar(W)

    ks = list(range(1, 16))
    results = {k: [] for k in ks}

    for k in ks:
        _, filters = cortical_spectral_filters(sector, W, k=k)
        for rep in range(n_trials_repeat):
            torch.manual_seed(1000 + rep)
            np.random.seed(1000 + rep)
            model = SpeLDS(n_neurons=data.n_neurons, filters=filters,
                           d=32, n_layers=1, dropout=0.2)
            loaders = make_loaders(data, batch_size=64, seed=1000 + rep)
            res = train_model(
                model, *loaders,
                vel_mean=data.vel_mean, vel_std=data.vel_std,
                epochs=80, patience=15, verbose=False, device=device,
            )
            results[k].append(res.test_r2)
            print(f"[phase] k={k:2d} rep={rep}  "
                  f"params={res.n_params:5d}  test R^2={res.test_r2:.4f}")

    means = np.array([np.mean(results[k]) for k in ks])
    stds  = np.array([np.std (results[k]) for k in ks])

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.errorbar(ks, means, yerr=stds, fmt="o-", color="#1f77b4",
                lw=1.6, capsize=3, markersize=5, label="SpeLDS")
    ax.axvline(kstar, color="#d62728", ls="--", lw=1.2,
               label=f"$k^*_{{\\mathrm{{cortex}}}}$ = {kstar}")
    ax.set_xlabel("Number of cortical spectral filters $k$")
    ax.set_ylabel("Test $R^2$ (velocity)")
    ax.set_title(f"Phase transition in learnability at $k^*_{{\\mathrm{{cortex}}}}$")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    outpath = os.path.join(out_dir, "fig2_phase_transition.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(out_dir, "phase_transition.json"), "w") as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)
    return results


def exp_main(data, sector, out_dir="figs", device="cuda"):
    os.makedirs(out_dir, exist_ok=True)
    W = data.T_trial
    kstar = sector.kstar(W)
    _, cortical_filters = cortical_spectral_filters(sector, W, k=kstar)

    factories = {
        "Linear":      lambda: LinearDecoder(data.n_neurons, lag=20),
        "GRU":         lambda: GRUDecoder(data.n_neurons, d=64, n_layers=2, dropout=0.3),
        "LSTM":        lambda: LSTMDecoder(data.n_neurons, d=64, n_layers=2, dropout=0.3),
        "Transformer": lambda: TransformerDecoder(data.n_neurons, d=64, n_layers=2, dropout=0.3),
        "NDT":         lambda: NDTDecoder(data.n_neurons, d=64, n_layers=2, dropout=0.3),
        "SpeLDS":      lambda: SpeLDS(data.n_neurons, cortical_filters,
                                      d=32, n_layers=1, dropout=0.2),
        "SpeLDS-2":    lambda: SpeLDS(data.n_neurons, cortical_filters,
                                      d=32, n_layers=2, dropout=0.2),
    }

    results = {}
    for name, factory in factories.items():
        print(f"\n=== training {name} ===")
        torch.manual_seed(42); np.random.seed(42)
        model = factory()
        loaders = make_loaders(data, batch_size=64, seed=42)
        res = train_model(
            model, *loaders,
            vel_mean=data.vel_mean, vel_std=data.vel_std,
            epochs=150, patience=25, verbose=True, device=device,
        )
        results[name] = res
        print(f"  -> {name}: test R^2 = {res.test_r2:.4f}   "
              f"({res.n_params:,} params, {res.train_time_s:.0f}s)")

    print("\n==== MC_Maze velocity decoding (test R^2) ====")
    print(f"{'Model':<14} {'Params':>8} {'Val R^2':>8} {'Test R^2':>9}")
    for name, r in results.items():
        print(f"{name:<14} {r.n_params:>8,d} {r.best_val_r2:>8.4f} "
              f"{r.test_r2:>9.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    names = list(results.keys())
    r2s = [results[n].test_r2 for n in names]
    params = [results[n].n_params for n in names]
    colors = ["#7f7f7f", "#9467bd", "#8c564b", "#2ca02c", "#17becf",
              "#1f77b4", "#1f77b4"]
    bars = axes[0].bar(range(len(names)), r2s, color=colors, alpha=0.85)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=20, fontsize=9)
    axes[0].set_ylabel("Test $R^2$")
    axes[0].set_title("Velocity decoding accuracy")
    for b, v in zip(bars, r2s):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                     ha="center", fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].scatter(params, r2s,
                    c=colors, s=80, edgecolor="black", lw=0.5)
    for n, p, r in zip(names, params, r2s):
        axes[1].annotate(n, (p, r), fontsize=8,
                         xytext=(5, 5), textcoords="offset points")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Parameters")
    axes[1].set_ylabel("Test $R^2$")
    axes[1].set_title("Parameter efficiency")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    outpath = os.path.join(out_dir, "fig3_main.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)

    pkl = {n: {"test_r2": r.test_r2, "val_r2": r.best_val_r2,
               "n_params": r.n_params, "history": r.history,
               "time_s": r.train_time_s}
           for n, r in results.items()}
    with open(os.path.join(out_dir, "main_results.pkl"), "wb") as f:
        pickle.dump(pkl, f)
    return results

def exp_basis_ablation(data, sector, out_dir="figs", device="cuda"):
    os.makedirs(out_dir, exist_ok=True)
    W = data.T_trial
    kstar = sector.kstar(W)

    banks = {
        "Cortical (ours)": cortical_spectral_filters(sector, W, k=kstar)[1],
        "Hankel": hankel_filters(W, k=kstar)[1],
        "Quantum sector":     quantum_spectral_filters(W, k=kstar,
                                                        beta=0.5 * np.pi)[1],
        "DFT low-pass":       dft_lowpass_filters(W, k=kstar)[1],
    }

    rng = np.random.default_rng(7)
    rnd = rng.standard_normal((kstar, W))
    Q, _ = np.linalg.qr(rnd.T); rnd = Q.T[:kstar]
    banks["Random orthogonal"] = rnd

    results = {}
    for name, F_ in banks.items():
        torch.manual_seed(42); np.random.seed(42)
        model = FilterBankSpeLDS(data.n_neurons, F_.astype(np.float32),
                                 d=32, n_layers=1, dropout=0.2)
        loaders = make_loaders(data, batch_size=64, seed=42)
        res = train_model(
            model, *loaders,
            vel_mean=data.vel_mean, vel_std=data.vel_std,
            epochs=100, patience=20, verbose=False, device=device,
        )
        print(f"[basis] {name:<24}  params={res.n_params:6,d}  "
              f"test R^2={res.test_r2:.4f}")
        results[name] = res.test_r2

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    names = list(results.keys())
    vals = [results[n] for n in names]
    cols = ["#1f77b4" if "ours" in n else "#aaaaaa" for n in names]
    bars = ax.bar(range(len(names)), vals, color=cols, alpha=0.85)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=18, fontsize=9, ha="right")
    ax.set_ylabel("Test $R^2$")
    ax.set_title(f"Basis sensitivity at $k = k^*_{{\\mathrm{{cortex}}}} = {kstar}$")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                ha="center", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    outpath = os.path.join(out_dir, "fig4_basis_ablation.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return results


def exp_cross_session(data, sector, out_dir="figs", device="cuda",
                      n_adapt_sizes=(10, 25, 50, 100, 200, 400)):
    os.makedirs(out_dir, exist_ok=True)
    W = data.T_trial
    kstar = sector.kstar(W)
    _, filters = cortical_spectral_filters(sector, W, k=kstar)

    # train source models on full train set
    print("[xsession] training source models...")
    torch.manual_seed(0); np.random.seed(0)
    spelds = SpeLDS(data.n_neurons, filters, d=32, n_layers=1, dropout=0.2)
    gru    = GRUDecoder(data.n_neurons, d=64, n_layers=2, dropout=0.3)
    loaders = make_loaders(data, batch_size=64, seed=0)
    spelds_res = train_model(spelds, *loaders, vel_mean=data.vel_mean,
                             vel_std=data.vel_std,
                             epochs=120, patience=20, verbose=False,
                             device=device)
    gru_res = train_model(gru, *loaders, vel_mean=data.vel_mean,
                          vel_std=data.vel_std,
                          epochs=120, patience=20, verbose=False, device=device)
    spelds.load_state_dict(spelds_res.best_state)
    gru.load_state_dict(gru_res.best_state)
    print(f"  source SpeLDS test R^2 = {spelds_res.test_r2:.4f}")
    print(f"  source GRU    test R^2 = {gru_res.test_r2:.4f}")

    # split test set: use first half as adapt pool, second half as target
    half = len(data.spikes_test) // 2
    sp_adapt, sp_target = data.spikes_test[:half], data.spikes_test[half:]
    vn_adapt, vn_target = data.vel_test[:half], data.vel_test[half:]

    device_t = torch.device(device if torch.cuda.is_available() else "cpu")
    vel_mean_t = torch.as_tensor(data.vel_mean, device=device_t).float()
    vel_std_t  = torch.as_tensor(data.vel_std,  device=device_t).float()

    def _readout_adapt(model, n_adapt: int, epochs: int = 200, lr=3e-3):
        model = model.to(device_t)
        # freeze all, then unfreeze only the output layer
        for p in model.parameters():
            p.requires_grad_(False)
        out_layer = None
        # find the output linear (2-dim)
        for m in model.modules():
            if isinstance(m, torch.nn.Linear) and m.out_features == 2:
                out_layer = m
        assert out_layer is not None
        for p in out_layer.parameters():
            p.requires_grad_(True)
        # re-init from scratch for fair comparison across budgets
        torch.nn.init.xavier_uniform_(out_layer.weight)
        torch.nn.init.zeros_(out_layer.bias)
        opt = torch.optim.AdamW(out_layer.parameters(), lr=lr, weight_decay=1e-4)

        x = torch.from_numpy(sp_adapt[:n_adapt]).to(device_t)
        y = torch.from_numpy(vn_adapt[:n_adapt]).to(device_t)

        for e in range(epochs):
            model.train()
            opt.zero_grad()
            yh = model(x)
            if isinstance(yh, tuple): yh = yh[0]
            loss = ((yh - y) ** 2).mean()
            loss.backward()
            opt.step()
        return model

    def _eval_target(model):
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(sp_target).to(device_t)
            yh = model(x)
            if isinstance(yh, tuple): yh = yh[0]
            yh = (yh * vel_std_t + vel_mean_t).cpu().numpy()
            yt = (torch.from_numpy(vn_target).to(device_t) * vel_std_t
                  + vel_mean_t).cpu().numpy()
        return r2_score(yt, yh)

    # sweep adapt sizes
    rows = {"SpeLDS (readout-only)": [], "GRU (readout-only)": [],
            "Linear (scratch)": []}
    for n_adapt in n_adapt_sizes:
        # SpeLDS readout adaptation
        spelds_copy = SpeLDS(data.n_neurons, filters, d=32, n_layers=1,
                             dropout=0.0)
        spelds_copy.load_state_dict(spelds_res.best_state)
        spelds_copy = _readout_adapt(spelds_copy, n_adapt)
        spelds_r2 = _eval_target(spelds_copy)
        rows["SpeLDS (readout-only)"].append(spelds_r2)

        # GRU readout adaptation
        gru_copy = GRUDecoder(data.n_neurons, d=64, n_layers=2, dropout=0.0)
        gru_copy.load_state_dict(gru_res.best_state)
        gru_copy = _readout_adapt(gru_copy, n_adapt)
        gru_r2 = _eval_target(gru_copy)
        rows["GRU (readout-only)"].append(gru_r2)

        # linear from scratch on n_adapt trials
        lin = LinearDecoder(data.n_neurons, lag=20)
        # train on adapt subset only
        opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=1e-4)
        lin = lin.to(device_t)
        x = torch.from_numpy(sp_adapt[:n_adapt]).to(device_t)
        y = torch.from_numpy(vn_adapt[:n_adapt]).to(device_t)
        for e in range(300):
            opt.zero_grad()
            loss = ((lin(x) - y) ** 2).mean()
            loss.backward(); opt.step()
        lin_r2 = _eval_target(lin)
        rows["Linear (scratch)"].append(lin_r2)

        print(f"[xsession] n_adapt={n_adapt:3d}  "
              f"SpeLDS={spelds_r2:.3f}  GRU={gru_r2:.3f}  Linear={lin_r2:.3f}")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    styles = {"SpeLDS (readout-only)": ("#1f77b4", "o-"),
              "GRU (readout-only)":    ("#2ca02c", "s-"),
              "Linear (scratch)":      ("#7f7f7f", "d--")}
    for name, vals in rows.items():
        c, style = styles[name]
        ax.plot(n_adapt_sizes, vals, style, color=c, lw=1.8,
                markersize=6, label=name)
    ax.axhline(spelds_res.test_r2, color="#1f77b4", ls=":", lw=1,
               alpha=0.6, label=f"Full-train SpeLDS")
    ax.set_xscale("log")
    ax.set_xlabel("# adaptation trials")
    ax.set_ylabel("Held-out $R^2$")
    ax.set_title("Sample efficiency of readout adaptation")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    outpath = os.path.join(out_dir, "fig5_xsession.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return rows

def exp_dmd_sector(data, out_dir="figs"):
    os.makedirs(out_dir, exist_ok=True)
    sector_data = calibrate_sector_from_trials(
        data.spikes_train, dt=data.dt, n_pcs=20,
    )
    print(f"[dmd_sector] calibrated sector:")
    print(f"   r in [{sector_data.r_min:.4f}, {sector_data.r_max:.4f}]")
    print(f"   theta in [{sector_data.theta_min:.4f}, "
          f"{sector_data.theta_max:.4f}] rad")
    print(f"   freq in [{sector_data.freq_min_hz:.2f}, "
          f"{sector_data.freq_max_hz:.2f}] Hz")
    print(f"   k*_cortex(W={data.T_trial}) = {sector_data.kstar(data.T_trial)}")

    mean_rate = data.spikes_train.mean(axis=0)
    mean_rate -= mean_rate.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(mean_rate, full_matrices=False)
    X = U[:, :20] * S[:20]
    A_fit, *_ = np.linalg.lstsq(X[:-1], X[1:], rcond=None)
    eigs = np.linalg.eigvals(A_fit)

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=0.5)
    ax.scatter(eigs.real, eigs.imag, c="#1f77b4", s=40, alpha=0.7,
               label="DMD eigenvalues")

    for sign in [+1, -1]:
        t = np.linspace(sign * sector_data.theta_min,
                        sign * sector_data.theta_max, 50)
        r_arc = np.concatenate([sector_data.r_min * np.ones_like(t),
                                sector_data.r_max * np.ones_like(t[::-1])])
        t_arc = np.concatenate([t, t[::-1]])
        ax.fill(r_arc * np.cos(t_arc), r_arc * np.sin(t_arc),
                color="#d62728", alpha=0.25,
                label=("$\\mathcal{S}_{\\mathrm{cortex}}$"
                       if sign == 1 else None))
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Re($\lambda$)"); ax.set_ylabel(r"Im($\lambda$)")
    ax.set_title("DMD eigenvalues vs. cortical sector $\\mathcal{S}_{\\mathrm{cortex}}$")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    outpath = os.path.join(out_dir, "figS1_dmd_sector.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return sector_data


def run_all(data_dir="./data", out_dir="./figs", device="cuda"):
    print("loading MC_Maze...")
    data = load_mc_maze(data_dir=data_dir)
    print(f"loaded {data.spikes_train.shape[0]} train / "
          f"{data.spikes_val.shape[0]} val / "
          f"{data.spikes_test.shape[0]} test trials, "
          f"{data.n_neurons} neurons, {data.T_trial} bins ({data.T_trial*5}ms)")

    sector = exp_dmd_sector(data, out_dir=out_dir)

    with open(os.path.join(out_dir, "sector.json"), "w") as f:
        json.dump(asdict(sector), f, indent=2)

    exp_filter_visualization(out_dir=out_dir)

    from cortical_filters import cortical_spectral_filters as _csf
    evals, filters = _csf(sector, data.T_trial, k=sector.kstar(data.T_trial))
    print(f"calibrated k*_cortex = {sector.kstar(data.T_trial)}")

    main_res = exp_main(data, sector, out_dir=out_dir, device=device)

    _ = exp_phase_transition(data, sector, out_dir=out_dir, device=device)

    _ = exp_basis_ablation(data, sector, out_dir=out_dir, device=device)

    _ = exp_cross_session(data, sector, out_dir=out_dir, device=device)

    print("\nAll experiments complete. Figures in", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=[
        "all", "filters", "phase", "main", "basis", "xsession", "dmd"
    ], default="all")
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--out_dir",  default="./figs")
    ap.add_argument("--device",   default="cuda")
    args = ap.parse_args()

    if args.exp == "all":
        run_all(args.data_dir, args.out_dir, args.device)
    elif args.exp == "filters":
        exp_filter_visualization(out_dir=args.out_dir)
    else:
        data = load_mc_maze(data_dir=args.data_dir)
        sector = calibrate_sector_from_trials(data.spikes_train, dt=data.dt) \
            if args.exp != "dmd" else None
        fn = {
            "phase":    exp_phase_transition,
            "main":     exp_main,
            "basis":    exp_basis_ablation,
            "xsession": exp_cross_session,
            "dmd":      exp_dmd_sector,
        }[args.exp]
        if args.exp == "dmd":
            fn(data, out_dir=args.out_dir)
        else:
            fn(data, sector, out_dir=args.out_dir, device=args.device)
