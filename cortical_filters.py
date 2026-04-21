from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh, hankel

def cortical_information_matrix(
    W: int,
    r_min: float,
    r_max: float,
    theta_min: float,
    theta_max: float,
) -> np.ndarray:
    assert 0 <= r_min < r_max <= 1, "Require 0 <= r_min < r_max <= 1"
    assert 0 <= theta_min < theta_max <= np.pi, \
        "Require 0 <= theta_min < theta_max <= pi"

    idx = np.arange(W, dtype=np.float64)
    S = idx[:, None] + idx[None, :]
    D = idx[:, None] - idx[None, :]

    # Radial Hankel factor (always positive; closed-form integral of r^{s+1})
    R = (r_max ** (S + 2) - r_min ** (S + 2)) / (S + 2)

    # Angular bandpass-Toeplitz factor
    with np.errstate(invalid="ignore", divide="ignore"):
        A = 2.0 * (np.sin(D * theta_max) - np.sin(D * theta_min)) / D
    np.fill_diagonal(A, 2.0 * (theta_max - theta_min))

    M = R * A
    M = 0.5 * (M + M.T)  # kill numerical asymmetry
    return M


def predicted_effective_dimension(
    W: int, theta_min: float, theta_max: float
) -> int:
    """k*_cortex = ceil(2 W (theta_max - theta_min) / pi)."""
    return int(np.ceil(2.0 * W * (theta_max - theta_min) / np.pi))

@dataclass
class CorticalSector:
    r_min: float
    r_max: float
    theta_min: float
    theta_max: float
    dt: float  # sampling interval (s), used for Hz <-> radians conversion

    @property
    def freq_min_hz(self) -> float:
        return self.theta_min / (2 * np.pi * self.dt)

    @property
    def freq_max_hz(self) -> float:
        return self.theta_max / (2 * np.pi * self.dt)

    def kstar(self, W: int) -> int:
        return predicted_effective_dimension(W, self.theta_min, self.theta_max)


def cortical_spectral_filters(
    sector: CorticalSector,
    W: int,
    k: int | None = None,
    scale_by_eigval: bool = True,
):
    """
    Compute the top-k eigenvectors (filters) and eigenvalues of M_W(S_cortex).

    If scale_by_eigval, the filters are returned scaled by eigval**{1/4}, which
    corresponds to the spectral-filtering regret bound of Hazan et al. 2017.
    This scaling improves numerical conditioning of downstream learning.
    """
    if k is None:
        k = sector.kstar(W)

    M = cortical_information_matrix(
        W, sector.r_min, sector.r_max, sector.theta_min, sector.theta_max
    )
    evals, evecs = eigh(M)
    # descending order
    evals = evals[::-1]
    evecs = evecs[:, ::-1]

    evals_k = np.maximum(evals[:k], 0.0)
    filters = evecs[:, :k].T  # (k, W)

    if scale_by_eigval:
        filters = filters * (evals_k ** 0.25)[:, None]

    return evals_k, filters

def calibrate_sector_from_trials(
    trial_rates: np.ndarray,
    dt: float = 0.005,
    r_clip: tuple = (0.90, 0.999),
    f_clip_hz: tuple = (0.5, 6.0),
    percentile_spread: tuple = (10.0, 90.0),
    n_pcs: int = 20,
) -> CorticalSector:
    n_trials, T, n_neurons = trial_rates.shape

    # trial-average, then PCA
    mean_rate = trial_rates.mean(axis=0)              # (T, n_neurons)
    mean_rate = mean_rate - mean_rate.mean(axis=0, keepdims=True)
    U, Sv, Vt = np.linalg.svd(mean_rate, full_matrices=False)
    n_pcs = min(n_pcs, len(Sv))
    X = U[:, :n_pcs] * Sv[:n_pcs]  # (T, n_pcs)

    # fit A such that X[1:] ~ X[:-1] @ A
    A_fit, *_ = np.linalg.lstsq(X[:-1], X[1:], rcond=None)
    eigs = np.linalg.eigvals(A_fit)

    # keep rotational-annulus eigs
    r = np.abs(eigs)
    theta = np.abs(np.angle(eigs))
    f_hz = theta / (2 * np.pi * dt)

    mask = (r > r_clip[0]) & (r < r_clip[1]) & \
           (f_hz > f_clip_hz[0]) & (f_hz < f_clip_hz[1])

    if mask.sum() < 2:
        # fall back to priors from motor-cortex literature
        return CorticalSector(
            r_min=0.95, r_max=0.995,
            theta_min=2 * np.pi * 1.0 * dt,
            theta_max=2 * np.pi * 3.0 * dt,
            dt=dt,
        )

    r_sel, theta_sel = r[mask], theta[mask]
    p_lo, p_hi = percentile_spread
    r_min = max(r_clip[0], float(np.percentile(r_sel, p_lo)))
    r_max = min(r_clip[1], float(np.percentile(r_sel, p_hi)))
    theta_min = max(1e-3, float(np.percentile(theta_sel, p_lo)))
    theta_max = min(np.pi - 1e-3, float(np.percentile(theta_sel, p_hi)))

    # ensure non-degenerate width
    if theta_max - theta_min < 0.005:
        c = 0.5 * (theta_min + theta_max)
        theta_min = max(1e-3, c - 0.01)
        theta_max = c + 0.01

    return CorticalSector(
        r_min=r_min, r_max=r_max,
        theta_min=theta_min, theta_max=theta_max,
        dt=dt,
    )

def hankel_filters(W: int, k: int, scale_by_eigval: bool = True):
    idx = np.arange(1, W + 1, dtype=np.float64)
    S = idx[:, None] + idx[None, :]
    Z = 2.0 / (S ** 3 - S)
    evals, evecs = eigh(Z)
    evals, evecs = evals[::-1], evecs[:, ::-1]
    evals_k = np.maximum(evals[:k], 0.0)
    filters = evecs[:, :k].T
    if scale_by_eigval:
        filters = filters * (evals_k ** 0.25)[:, None]
    return evals_k, filters


def dft_lowpass_filters(W: int, k: int):
    """
    naive Fourier ablation: global Fourier modes, no time
    localization, no motor-band targeting.
    """
    idx = np.arange(W, dtype=np.float64)
    filters = []
    # DC + (cos, sin) pairs at frequencies 1, 2, ...
    filters.append(np.ones(W) / np.sqrt(W))
    j = 1
    while len(filters) < k:
        filters.append(np.sqrt(2 / W) * np.cos(2 * np.pi * j * idx / W))
        if len(filters) < k:
            filters.append(np.sqrt(2 / W) * np.sin(2 * np.pi * j * idx / W))
        j += 1
    return np.ones(k), np.stack(filters[:k])


def quantum_spectral_filters(W: int, k: int, beta: float = 0.5 * np.pi,
                             scale_by_eigval: bool = True):
    idx = np.arange(W, dtype=np.float64)
    S = idx[:, None] + idx[None, :]
    D = idx[:, None] - idx[None, :]
    # radial factor: integral_0^1 r^{s+1} dr = 1/(s+2)
    R = 1.0 / (S + 2)
    # angular factor: integral_{-beta}^{beta} e^{i n theta} dtheta
    with np.errstate(invalid="ignore", divide="ignore"):
        A = 2.0 * np.sin(D * beta) / D
    np.fill_diagonal(A, 2.0 * beta)
    Z = R * A
    Z = 0.5 * (Z + Z.T)
    evals, evecs = eigh(Z)
    evals, evecs = evals[::-1], evecs[:, ::-1]
    evals_k = np.maximum(evals[:k], 0.0)
    filters = evecs[:, :k].T
    if scale_by_eigval:
        filters = filters * (evals_k ** 0.25)[:, None]
    return evals_k, filters

if __name__ == "__main__":
    W = 100
    sector = CorticalSector(
        r_min=0.95, r_max=0.995,
        theta_min=2 * np.pi * 1.0 * 0.005,
        theta_max=2 * np.pi * 3.0 * 0.005,
        dt=0.005,
    )
    print(f"Sector: {sector.freq_min_hz:.2f}-{sector.freq_max_hz:.2f} Hz, "
          f"|z| in [{sector.r_min}, {sector.r_max}]")
    print(f"k*_cortex(W={W}) = {sector.kstar(W)}")

    evals, filters = cortical_spectral_filters(sector, W, k=8)
    print(f"Top eigenvalues: {evals[:6]}")
    print(f"Filter shape: {filters.shape}")
    print(f"Filter energies: {(filters**2).sum(axis=1)}")
