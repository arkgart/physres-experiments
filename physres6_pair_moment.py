#!/usr/bin/env python3
"""
PHYSRES6 -- Protocol 10.1 (pair-moment position of the honest law).

Runs locally against the PHYSRES1 residual cache. Emits a small
results JSON (a few KB) and one PNG. Upload those, not the cache.

Two loaders are supported; pick with --format.

  npz      : one .npz with arrays
               residuals : float array [n_img, H, W]   (PRNU residual per image)
               device    : array [n_img] of device ids (str or int)
               split     : array [n_img] of 'enroll' | 'test'
  manifest : a CSV with columns image_id, device, split, path
             where path points to a .npy residual [H, W] per image.

Per device d, R_d = mean of enrollment residuals. For each test image the
verdict per cell is sign agreement of the block-mean residual with R_d
(chance = 1/2 by construction). K = number of agreeing cells. The verifier
draws B uniform n-subsets with a private seed and records H.

Outputs, per (N, n):
  same-device and cross-device points (x, y) on the pair-moment plane,
  depth delta = x^2 - y from the draws and from the closed form
  (pq - N Var P_K)/(N-1), Phi_2 sign statistic, device-bootstrap CIs,
  TV between the two H laws (= max_tau |TPR - FPR|), and the exact
  finite de Finetti distance d(K, n, N) at the modal honest K with its
  revealing band and nearest coin.

Usage:
  python physres6_pair_moment.py --format npz --input residual_cache.npz --out physres6
  python physres6_pair_moment.py --format manifest --input manifest.csv --out physres6
Optional: --Ns 16,32,64,128  --fracs 0.25,0.5,0.75  --draws 200  --boot 500  --seed 0
"""
import argparse, json, os, sys, hashlib
import numpy as np
from math import comb, log

# ----------------------------------------------------------------- loading
def load_npz(path):
    z = np.load(path, allow_pickle=True)
    R = np.asarray(z["residuals"], dtype=np.float32)
    dev = np.asarray(z["device"]).astype(str)
    split = np.asarray(z["split"]).astype(str)
    return R, dev, split

def load_manifest(path):
    import csv
    rows = list(csv.DictReader(open(path)))
    R = np.stack([np.load(r["path"]).astype(np.float32) for r in rows])
    dev = np.array([str(r["device"]) for r in rows])
    split = np.array([str(r["split"]) for r in rows])
    return R, dev, split

# ----------------------------------------------------------------- cells
def grid_for(N):
    # rows x cols with rows*cols == N, as square as possible
    best = None
    for r in range(1, int(N**0.5) + 1):
        if N % r == 0:
            best = (r, N // r)
    return best

def block_means(img, rows, cols):
    H, W = img.shape
    h, w = H // rows, W // cols
    img = img[: h * rows, : w * cols]
    return img.reshape(rows, h, cols, w).mean(axis=(1, 3))

# ----------------------------------------------------------------- finite de Finetti pieces
def hyp_pmf(N, K, n):
    ks = np.arange(n + 1)
    denom = comb(N, n)
    return np.array([comb(K, k) * comb(N - K, n - k) / denom if k <= K and n - k <= N - K else 0.0 for k in ks])

def bin_pmf(n, a):
    ks = np.arange(n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.array([comb(n, k) for k in ks], dtype=float)
    return lp * (a ** ks) * ((1 - a) ** (n - ks))

def tv(p, q):
    return 0.5 * np.abs(p - q).sum()

def nearest_coin(N, K, n):
    """min_a TV(Hyp(N,K,n), Bin(n,a)); single coin is the nearest mixture (coin paper Thm 4.4)."""
    h = hyp_pmf(N, K, n)
    grid = np.linspace(1e-6, 1 - 1e-6, 20001)
    vals = np.array([tv(h, bin_pmf(n, a)) for a in grid])
    i = int(vals.argmin())
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    # golden refine
    for _ in range(80):
        m1 = lo + 0.382 * (hi - lo); m2 = lo + 0.618 * (hi - lo)
        if tv(h, bin_pmf(n, m1)) < tv(h, bin_pmf(n, m2)): hi = m2
        else: lo = m1
    a = 0.5 * (lo + hi)
    b = bin_pmf(n, a)
    resid = h - b
    band = [int(k) for k in np.where(resid > 1e-12)[0]]
    return {"a_star": float(a), "d_KnN": float(tv(h, b)), "band": band,
            "band_is_consecutive": bool(band == list(range(band[0], band[-1] + 1))) if band else None}

def phi2(H, n, p):
    q = 1 - p
    c2 = comb(n, 2)
    return (H * (H - 1) / 2 - p * (n - 1) * H + c2 * p * p) / (p * q * np.sqrt(c2))

def tv_from_scores(h1, h0):
    """Empirical TV between two integer-valued score laws = max_tau |TPR - FPR|."""
    ks = np.arange(max(h1.max(), h0.max()) + 1)
    p1 = np.bincount(h1, minlength=len(ks)) / len(h1)
    p0 = np.bincount(h0, minlength=len(ks)) / len(h0)
    return float(0.5 * np.abs(p1 - p0).sum())

# ----------------------------------------------------------------- main protocol
def run(R, dev, split, Ns, fracs, draws, boot, seed, out):
    rng = np.random.default_rng(seed)
    devices = sorted(set(dev))
    enroll = {d: R[(dev == d) & (split == "enroll")] for d in devices}
    test_idx = {d: np.where((dev == d) & (split == "test"))[0] for d in devices}
    refs = {d: enroll[d].mean(axis=0) for d in devices if len(enroll[d]) > 0}
    devices = [d for d in devices if d in refs and len(test_idx[d]) > 0]
    results = {"devices": devices, "n_test": {d: int(len(test_idx[d])) for d in devices},
               "n_enroll": {d: int(len(enroll[d])) for d in devices}, "cells": []}

    for N in Ns:
        rows, cols = grid_for(N)
        ref_bm = {d: block_means(refs[d], rows, cols).ravel() for d in devices}
        # agreement vectors: same-device and cross-device (each test image vs one other device's reference, rotating)
        A_same, A_cross, dev_same = [], [], []
        for d in devices:
            others = [o for o in devices if o != d]
            for j, i in enumerate(test_idx[d]):
                bm = block_means(R[i], rows, cols).ravel()
                A_same.append((np.sign(bm) == np.sign(ref_bm[d])).astype(np.int8))
                o = others[j % len(others)]
                A_cross.append((np.sign(bm) == np.sign(ref_bm[o])).astype(np.int8))
                dev_same.append(d)
        A_same, A_cross, dev_same = np.array(A_same), np.array(A_cross), np.array(dev_same)
        K_same, K_cross = A_same.sum(1), A_cross.sum(1)

        for f in fracs:
            n = max(2, int(round(f * N)))
            # verifier's private draws
            def draw_H(A):
                Hs = np.empty((len(A), draws), dtype=np.int32)
                for b in range(draws):
                    S = rng.choice(N, size=n, replace=False)
                    Hs[:, b] = A[:, S].sum(1)
                return Hs
            H_same, H_cross = draw_H(A_same), draw_H(A_cross)

            def moments(H):
                x = float(np.mean(H / n)); y = float(np.mean(H * (H - 1) / (n * (n - 1))))
                return x, y, x * x - y

            def closed_depth(K):
                P = K / N; p = P.mean(); return float((p * (1 - p) - N * P.var()) / (N - 1)), float(p), float(N * P.var())

            xs, ys, ds = moments(H_same); xc, yc, dc = moments(H_cross)
            cd_same, p_same, NVar_same = closed_depth(K_same)
            cd_cross, p_cross, NVar_cross = closed_depth(K_cross)

            # device bootstrap of depth (resample devices, then images within)
            def boot_depth(A, K, labels):
                vals = []
                for _ in range(boot):
                    bd = rng.choice(devices, size=len(devices), replace=True)
                    idx = np.concatenate([rng.choice(np.where(labels == d)[0], size=(labels == d).sum(), replace=True) for d in bd])
                    P = K[idx] / N; p = P.mean()
                    vals.append((p * (1 - p) - N * P.var()) / (N - 1))
                return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
            ci_same = boot_depth(A_same, K_same, dev_same); ci_cross = boot_depth(A_cross, K_cross, dev_same)

            # Phi_2 at each law's own mean
            phi_same = float(np.mean(phi2(H_same.astype(float), n, xs)))
            phi_cross = float(np.mean(phi2(H_cross.astype(float), n, xc)))

            # TV between H laws
            tv_hat = tv_from_scores(H_same.ravel(), H_cross.ravel())

            # exact finite de Finetti distance at modal honest K
            K_mode = int(np.bincount(K_same).argmax())
            fd = nearest_coin(N, K_mode, n) if 0 < K_mode < N else {"a_star": None, "d_KnN": 0.0, "band": [], "band_is_consecutive": None}

            # per-device stability check N Var(P_K) vs pq
            per_dev = {}
            for d in devices:
                Kd = K_same[dev_same == d]; P = Kd / N; p = P.mean()
                per_dev[d] = {"pbar": float(p), "N_Var_PK": float(N * P.var()), "pq": float(p * (1 - p)),
                              "below": bool(N * P.var() < p * (1 - p))}

            results["cells"].append({
                "N": N, "grid": [rows, cols], "n": n, "frac": f, "draws": draws,
                "same": {"x": xs, "y": ys, "depth_draws": ds, "depth_closed": cd_same, "depth_ci95_device_boot": ci_same,
                         "pbar": p_same, "N_Var_PK": NVar_same, "Phi2": phi_same, "K_mode": K_mode},
                "cross": {"x": xc, "y": yc, "depth_draws": dc, "depth_closed": cd_cross, "depth_ci95_device_boot": ci_cross,
                          "pbar": p_cross, "N_Var_PK": NVar_cross, "Phi2": phi_cross},
                "coin_reference": {"x": xs, "y": xs * xs},
                "TV_same_vs_cross": tv_hat,
                "finite_definetti_at_mode": fd,
                "lower_bound_thm5_9": float(max(abs(xs - xc), (ds - dc) / (1 + 1 / (2 * n)))),
                "per_device_stability": per_dev,
                "prediction_same_below": bool(ds > 0),
                "prediction_cross_on_or_above": bool(dc <= 0 or abs(dc) < 3 * (ci_cross[1] - ci_cross[0]) / 3.92),
            })
            print(f"N={N:4d} n={n:4d}  same: x={xs:.4f} depth={ds:+.5f} [{ci_same[0]:+.5f},{ci_same[1]:+.5f}] Phi2={phi_same:+.3f} | "
                  f"cross: x={xc:.4f} depth={dc:+.5f} Phi2={phi_cross:+.3f} | TV={tv_hat:.3f} | d(K*,n,N)={fd['d_KnN']:.4f} band={fd['band']}")

    os.makedirs(out, exist_ok=True)
    jp = os.path.join(out, "physres6_results.json")
    json.dump(results, open(jp, "w"), indent=1)
    print("wrote", jp, "sha256", hashlib.sha256(open(jp, "rb").read()).hexdigest()[:16])
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(Ns), figsize=(4.2 * len(Ns), 4), sharey=False)
        axes = np.atleast_1d(axes)
        for ax, N in zip(axes, Ns):
            xx = np.linspace(0, 1, 200); ax.plot(xx, xx * xx, "k-", lw=1, label="coins $y=x^2$")
            for c in results["cells"]:
                if c["N"] != N: continue
                ax.plot(c["same"]["x"], c["same"]["y"], "o", color="C0", label=f"same n={c['n']}")
                ax.plot(c["cross"]["x"], c["cross"]["y"], "s", color="C3", label=f"cross n={c['n']}")
            ax.set_title(f"N={N}"); ax.set_xlabel("x = E[H/n]"); ax.set_ylabel("y = E[H(H-1)]/n(n-1)")
            ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(out, "physres6_pair_moment.png"), dpi=150)
        print("wrote figure")
    except Exception as e:
        print("figure skipped:", e)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["npz", "manifest"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="physres6")
    ap.add_argument("--Ns", default="16,32,64,128")
    ap.add_argument("--fracs", default="0.25,0.5,0.75")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    R, dev, split = load_npz(a.input) if a.format == "npz" else load_manifest(a.input)
    run(R, dev, split, [int(s) for s in a.Ns.split(",")], [float(s) for s in a.fracs.split(",")],
        a.draws, a.boot, a.seed, a.out)
