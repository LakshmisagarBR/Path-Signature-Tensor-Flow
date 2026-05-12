"""
MODULE 2 — Signature engine.
All iterated-integral primitives implemented from scratch with numpy.
No external signature libraries used.
"""

import numpy as np
from config import CONFIG


def reduce_to_pc(window_returns, n_pc=5):
    """
    PCA dimensionality reduction of a returns window.

    The net displacement of principal component i over the window.
    High |S^1| for PC1 (market factor): strong directional momentum.
    Low |S^1| for all PCs: market is mean-reverting (no clear direction).

    Parameters
    ----------
    window_returns : np.ndarray (W, N)
    n_pc : int

    Returns
    -------
    pc_path : np.ndarray (W+1, n_pc)
    loadings : np.ndarray (n_pc, N)
    var_explained : float
    """
    centered = window_returns - window_returns.mean(axis=0)
    U, s, Vt = np.linalg.svd(centered, full_matrices=False)
    total_var = np.sum(s ** 2)
    var_explained = np.sum(s[:n_pc] ** 2) / total_var if total_var > 0 else 0.0
    pc_scores = U[:, :n_pc] * s[:n_pc]
    pc_path = np.vstack([np.zeros((1, n_pc)), np.cumsum(pc_scores, axis=0)])
    return pc_path, Vt[:n_pc], var_explained


def compute_signature_level1(path):
    """
    Level-1 signature: net displacement of each dimension.
    S^i = X^i(T) - X^i(0)
    """
    return path[-1] - path[0]


def compute_signature_level2(path):
    """
    Level-2 signature matrix via discrete left-endpoint recurrence.
    S^{i,j} = Σ_t X^i(t) · dX^j(t)
    """
    dx = np.diff(path, axis=0)
    cum1 = path[:-1]
    S2 = np.sum(cum1[:, :, None] * dx[:, None, :], axis=0)
    return S2


def compute_signature_level3(path):
    """
    Level-3 signature tensor via discrete recurrence on level-2 running sums.
    S^{i,j,k} = Σ_t cumS2^{i,j}(t) · dX^k(t)
    """
    dx = np.diff(path, axis=0)
    cum1 = path[:-1]
    dS2 = cum1[:, :, None] * dx[:, None, :]
    cumS2 = np.cumsum(dS2, axis=0)
    cumS2_before = np.zeros_like(cumS2)
    cumS2_before[1:] = cumS2[:-1]
    S3 = np.sum(cumS2_before[:, :, :, None] * dx[:, None, None, :], axis=0)
    return S3


def compute_log_signature(S1, S2):
    """
    Log-signature up to level 2.
    log S^i      = S^i
    log S^{i,j}  = S^{i,j} - S^i · S^j / 2
    """
    S1_log = S1.copy()
    S2_log = S2 - np.outer(S1, S1) / 2.0
    return S1_log, S2_log


def compute_levy_area(S2):
    """
    Anti-symmetric part of level-2 signature — the Lévy area.
    L^{i,j} = S^{i,j} - S^{j,i}
    """
    return S2 - S2.T


def verify_chen_identity(path_full):
    """
    Verify the Chen identity at level 2 for a path split at its midpoint.
    S_full^{i,j} = S_first^{i,j} + S_first^i · S_second^j + S_second^{i,j}
    """
    W = path_full.shape[0]
    m = W // 2

    S1_full = compute_signature_level1(path_full)
    S2_full = compute_signature_level2(path_full)

    path_first = path_full[:m + 1] - path_full[0]
    S1_first = compute_signature_level1(path_first)
    S2_first = compute_signature_level2(path_first)

    path_second = path_full[m:] - path_full[m]
    S1_second = compute_signature_level1(path_second)
    S2_second = compute_signature_level2(path_second)

    chen_pred = S2_first + np.outer(S1_first, S1_second) + S2_second
    return np.max(np.abs(S2_full - chen_pred))


def _make_component_labels(d=5, depth=3):
    labels = ["1"]
    for i in range(1, d + 1):
        labels.append(f"S^{i}")
    for i in range(1, d + 1):
        for j in range(1, d + 1):
            labels.append(f"S^{{{i},{j}}}")
    for i in range(1, d + 1):
        for j in range(1, d + 1):
            for k in range(1, d + 1):
                labels.append(f"S^{{{i},{j},{k}}}")
    return labels


def compute_signature_surface(returns_array, config=CONFIG):
    """
    Master function: compute the rolling signature tensor field.
    """
    T = config["T_DAYS"]
    N = config["N_ASSETS"]
    d = config["N_PC"]
    W = config["WINDOW"]
    step = config["STEP"]
    n_sub = config["SUBSAMPLE"]
    depth = config["SIG_DEPTH"]

    all_starts = np.arange(0, T - W + 1, step)
    n_total = len(all_starts)
    sub_idx = np.linspace(0, n_total - 1, n_sub, dtype=int)

    n_sig = 1 + d + d * d + d ** 3
    assert n_sig == config["GRID_N"], f"Expected {config['GRID_N']}, got {n_sig}"

    raw_flat = np.zeros((n_sig, n_sub))
    sig_norms = np.zeros(n_sub)
    levy_norms = np.zeros(n_sub)
    levy_matrices = np.zeros((d, d, n_sub))
    chen_errors = np.zeros(n_sub)
    l1_power = np.zeros(n_sub)
    l2_power = np.zeros(n_sub)
    l3_power = np.zeros(n_sub)
    pc_loadings_arr = np.zeros((d, N, n_sub))
    var_explained_arr = np.zeros(n_sub)
    time_days = np.zeros(n_sub, dtype=int)

    for si, wi in enumerate(sub_idx):
        start_day = all_starts[wi]
        time_days[si] = start_day + W - 1
        win = returns_array[start_day:start_day + W]

        pc_path, loadings, ve = reduce_to_pc(win, n_pc=d)
        pc_loadings_arr[:, :, si] = loadings
        var_explained_arr[si] = ve

        S1 = compute_signature_level1(pc_path)
        S2 = compute_signature_level2(pc_path)
        S3 = compute_signature_level3(pc_path)

        S1_log, S2_log = compute_log_signature(S1, S2)
        L = compute_levy_area(S2)

        chen_errors[si] = verify_chen_identity(pc_path)

        n1_sq = np.sum(S1_log ** 2)
        n2_sq = np.sum(S2_log ** 2)
        n3_sq = np.sum(S3 ** 2)
        total_sq = n1_sq + n2_sq + n3_sq
        sig_norms[si] = np.sqrt(1.0 + total_sq)

        if total_sq > 1e-30:
            l1_power[si] = n1_sq / total_sq
            l2_power[si] = n2_sq / total_sq
            l3_power[si] = n3_sq / total_sq

        levy_norms[si] = np.linalg.norm(L, "fro")
        levy_matrices[:, :, si] = L

        vec = np.zeros(n_sig)
        idx = 1
        for i in range(d):
            vec[idx] = abs(S1_log[i])
            idx += 1
        for i in range(d):
            for j in range(d):
                vec[idx] = abs(S2_log[i, j])
                idx += 1
        for i in range(d):
            for j in range(d):
                for k in range(d):
                    vec[idx] = abs(S3[i, j, k])
                    idx += 1
        raw_flat[:, si] = vec

    bnd_l2 = 1 + d
    bnd_l3 = 1 + d + d * d
    level_slices = [
        (0, bnd_l2),
        (bnd_l2, bnd_l3),
        (bnd_l3, n_sig),
    ]
    sig_surface = raw_flat.copy()
    for lo, hi in level_slices:
        mx = sig_surface[lo:hi, :].max()
        if mx > 1e-30:
            sig_surface[lo:hi, :] /= mx

    SIG_mesh, T_mesh = np.meshgrid(np.arange(n_sig), np.arange(n_sub), indexing="ij")

    print(f"[ENGINE] PCA: {d} components explain ~{var_explained_arr.mean()*100:.0f}% variance (window {W}d)")
    print(f"[ENGINE] Signature depth: D={depth}, components: {n_sig} (1 + {d} + {d*d} + {d**3})")
    print(f"[ENGINE] Chen identity max residual: {chen_errors.max():.2e} (all windows)")
    print(f"[ENGINE] Max sig norm: {sig_norms.max():.2f} (spikes during crashes)")
    print(f"[ENGINE] Lévy area peak: {levy_norms.max():.2f} (large during recoveries)")

    crash_mask = np.zeros(n_sub, dtype=bool)
    for s_start, s_end, _ in config["STRESS"]:
        crash_mask |= (time_days >= s_start) & (time_days <= s_end)
    if crash_mask.any():
        cp = crash_mask
        print(f"[ENGINE] Level power @ crash peak: L1~{l1_power[cp].mean()*100:.0f}%, "
              f"L2~{l2_power[cp].mean()*100:.0f}%, L3~{l3_power[cp].mean()*100:.0f}%")
    calm_mask = ~crash_mask
    if calm_mask.any():
        print(f"[ENGINE] Level power @ calm: L1~{l1_power[calm_mask].mean()*100:.0f}%, "
              f"L2~{l2_power[calm_mask].mean()*100:.0f}%, L3~{l3_power[calm_mask].mean()*100:.0f}%")

    return {
        "sig_surface":      sig_surface,
        "sig_norm":         sig_norms,
        "levy_norm":        levy_norms,
        "levy_matrix":      levy_matrices,
        "chen_error":       chen_errors,
        "level1_power":     l1_power,
        "level2_power":     l2_power,
        "level3_power":     l3_power,
        "pc_loadings":      pc_loadings_arr,
        "component_labels": _make_component_labels(d, depth),
        "level_boundaries": (bnd_l2, bnd_l3),
        "time_idx":         np.arange(n_sub),
        "time_days":        time_days,
        "N_t":              n_sub,
        "N_sig":            n_sig,
        "SIG_mesh":         SIG_mesh,
        "T_mesh":           T_mesh,
        "crash_mask":       crash_mask,
    }