import numpy as np
from scipy.linalg import eigh

def build_cim(W, r_min, r_max, theta_min, theta_max):
    idx = np.arange(W, dtype=np.float64)
    S = idx[:, None] + idx[None, :]                      # (W, W) of j+k
    D = idx[:, None] - idx[None, :]                      # (W, W) of j-k

    R = (r_max**(S + 2) - r_min**(S + 2)) / (S + 2)

    with np.errstate(invalid='ignore', divide='ignore'):
        A = 2.0 * (np.sin(D * theta_max) - np.sin(D * theta_min)) / D
    np.fill_diagonal(A, 2.0 * (theta_max - theta_min))

    M = R * A  # Hadamard product
    M = 0.5 * (M + M.T)
    return M, R, A


def k_star_cortex(W, theta_min, theta_max):
    return int(np.ceil(2.0 * W * (theta_max - theta_min) / np.pi))

dt = 0.005  # 5 ms bins
f_s = 1.0 / dt
f_min, f_max = 1.0, 3.0
theta_min = 2 * np.pi * f_min / f_s
theta_max = 2 * np.pi * f_max / f_s

r_min, r_max = 0.95, 0.995

W = 100

print(f"MC_Maze sector:")
print(f"  theta in [{theta_min:.4f}, {theta_max:.4f}] rad  ({f_min}-{f_max} Hz)")
print(f"  r in [{r_min}, {r_max}]  (decoherence ~ {-dt*1000/np.log(r_min):.0f} ms)")
print(f"  W = {W} bins = {W*dt*1000:.0f} ms")
print()

M, R, A = build_cim(W, r_min, r_max, theta_min, theta_max)


assert np.allclose(M, M.T), "M must be symmetric"
eigvals_M = np.linalg.eigvalsh(M)[::-1]
assert eigvals_M[-1] > -1e-12, f"M must be PSD, min eig = {eigvals_M[-1]}"
print(f"Matrix checks: symmetric={np.allclose(M, M.T)}, PSD (min eig = {max(0, eigvals_M[-1]):.2e})")

kstar = k_star_cortex(W, theta_min, theta_max)
print(f"\nPredicted k*_cortex = ceil(2W(theta_max-theta_min)/pi) = {kstar}")

top = eigvals_M[0]
cutoff_empirical = np.argmax(eigvals_M < 0.01 * top)
print(f"Empirical 99% energy cutoff: {cutoff_empirical} eigenvalues")
print(f"Empirical 99.9% energy cutoff: {np.argmax(eigvals_M < 0.001 * top)}")

energy_at_k = np.cumsum(eigvals_M) / eigvals_M.sum()
print(f"\nEnergy captured by top k eigenvalues:")
for k in [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]:
    print(f"  k={k:3d}: {100*energy_at_k[k-1]:.4f}%  (singular val ratio: {eigvals_M[k-1]/top:.2e})")

eigvals, eigvecs = eigh(M)
eigvals = eigvals[::-1]
eigvecs = eigvecs[:, ::-1]

print("\nTop eigenvectors: peak frequency (Hz) and passband concentration:")
for k in range(6):
    v = eigvecs[:, k]
    Vf = np.abs(np.fft.rfft(v))**2
    freqs = np.fft.rfftfreq(W, d=dt)
    peak_freq = freqs[np.argmax(Vf)]
    motor_band_mask = (freqs >= f_min - 0.5) & (freqs <= f_max + 0.5)
    band_energy_frac = Vf[motor_band_mask].sum() / Vf.sum()
    print(f"  eig {k}: peak_freq = {peak_freq:.2f} Hz, "
          f"energy in [{f_min-0.5},{f_max+0.5}]Hz = {100*band_energy_frac:.1f}%, "
          f"eigenvalue = {eigvals[k]:.3e}")
