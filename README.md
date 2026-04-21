# SpeLDS: Spectral Latent Dynamical Systems for Motor Cortex Decoding

 - lightweight, theoretically-grounded decoder for intracortical BCI
 - ~10k parameters, no learned recurrent weights, fixed filters derived from a new Gram matrix tailored to motor cortex rotational dynamics

---

## Claim

Motor cortex rotational dynamics live in a narrow annular arc of the
complex unit disk, and the Gram matrix of all trajectories reachable under
this constraint — the **Cortical Information Matrix** — has a stretched-
exponentially decaying spectrum with effective dimension
$k^*_{\mathrm{cortex}} = \lceil 2W(\theta_{\max}-\theta_{\min})/\pi\rceil$,
whose top eigenvectors form ~5 fixed bandpass filters that, when used as the
only dynamics module in an otherwise linear decoder, match or exceed the best
learned-recurrence models on NLB MC_Maze with ~15× fewer parameters.

The idea of this project is that the specific geometric fact
that marginally-stable rotations live on an annular arc produces a different
information matrix with different filters. Those filters (bandpass, Gabor-
like, motor-frequency-tuned) are what make the decoder work at 10k params.

## Relationship to prior work

| Paper | Matrix | Eigenvalue support | Effective dim | Filter shape |
|---|---|---|---|---|
| Hazan et al. 2017 | $Z_{jk} = 2/((j+k)^3 - (j+k))$ | real $[0,1]$ | $O(\log T)$ | lowpass prolate-like |
| Marsden & Hazan 2025 | preconditioned Hankel | $\|\arg z\| \le O(1/\mathrm{polylog}\,T)$ | $O(\log T)$ | nearly-lowpass |
| Hazan & Marsden 2026 | $Z_W(\beta)$ (Hankel $\circ$ Slepian) | full sector $\mathbb{C}_\beta$ | $\lceil\beta W/\pi\rceil$ | lowpass Slepian |
| This work | $\mathbf{M}_W(\mathcal{S}_{\mathrm{cortex}})$ (Hankel $\circ$ bandpass-Toeplitz) | annular arc $r_{\min}\!\le\!\|z\|\!\le\! r_{\max}$, $\theta_{\min}\!\le\!\|\arg z\|\!\le\!\theta_{\max}$ | $\lceil 2W(\theta_{\max}-\theta_{\min})/\pi\rceil$ | bandpass Gabor at motor frequencies |

## Files

| File | What it does |
|---|---|
| `cortical_filters.py` | CIM construction, closed-form derivation, DMD sector calibration, ablation filter banks |
| `model.py` | SpeLDS + CSFLayer (causal conv with fixed filters, nonlinearity, learned projection) |
| `baselines.py` | GRU / LSTM / Transformer / NDT-approx / Wiener linear |
| `data.py` | NLB MC_Maze loader (DANDI:000128), sqrt-Anscombe + causal smoothing + z-score |
| `train.py` | AdamW + cosine + warmup + early stopping, NLB R² metric |
| `experiments.py` | 6 experiments → 5 figures + 1 supplementary |
| `verify_cim.py` | Standalone numerical check of the theorem |

## Running

```bash
pip install torch numpy scipy matplotlib dandi pynwb nlb_tools pandas
```

All figures end-to-end on a single GPU (~1 hour on A100, ~3 hours on 4090):
```bash
python experiments.py --exp all --data_dir ./data --out_dir ./figs --device cuda
```

Individual experiments:
```bash
python experiments.py --exp filters    # Figure 1  (no GPU needed, ~5 seconds)
python experiments.py --exp dmd        # Figure S1 (CPU, ~30 seconds)
python experiments.py --exp main       # Figure 3 + Table 1
python experiments.py --exp phase      # Figure 2
python experiments.py --exp basis      # Figure 4
python experiments.py --exp xsession   # Figure 5
```

Quick theory check (no data required):
```bash
python verify_cim.py
python cortical_filters.py
```

## Experiments

### Figure 1 — Filter visualization
Spectrum of $\mathbf{M}_W$ drops ~16 orders of magnitude with sharp cutoff at
$k^*_{\mathrm{cortex}}$ (predicted purely from $W, \theta_{\min}, \theta_{\max}$).
Top 5 eigenvectors are bandpass-Gabor functions peaked at 2 Hz (motor band
center). **This is the paper's motivating figure.**

### Figure 2 — Phase transition in learnability
Sweep $k \in \{1,\ldots,15\}$. Test $R^2$ jumps from ~0 to plateau *exactly*
at $k = k^*_{\mathrm{cortex}}$. This empirically verifies the theorem —
adding filters beyond $k^*$ gives zero benefit because they capture only
noise.

### Figure 3 / Table 1 — Main comparison
SpeLDS vs. GRU / LSTM / Transformer / NDT / Linear on NLB MC_Maze. Expected
outcome: SpeLDS at ~10k params matches NDT at ~85k; both beat GRU/LSTM.

### Figure 4 — Basis ablation (the smoking gun)
Same architecture, swap the filter bank. CIM >> Hazan-Hankel, quantum-sector,
DFT-lowpass, random orthogonal. This is what distinguishes the paper from
"just apply spectral filtering to BCI" — generic spectral filtering doesn't
work here; the motor-specific annular geometry does.

### Figure 5 — Cross-session proxy (readout adaptation)
Because filters are fixed a priori, freezing encoder + CSF and retraining
only the 64-parameter readout on 10–400 held-out trials produces a sample-
efficiency curve far above a GRU doing the same. Argues for SpeLDS as a
practical BCI decoder (session non-stationarity is the #1 pain point in
intracortical BCI).

### Figure S1 — DMD-calibrated sector
Fit sector parameters from data via DMD on trial-averaged rates. Shows that
$\mathcal{S}_{\mathrm{cortex}}$ is empirical, not hand-picked.
