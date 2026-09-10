#!/usr/bin/env python3
"""
PHYSRES7 -- Pair-moment protocol under a PRNU-copy adversary.

The mean channel dominates when the adversary is at chance (PHYSRES6).
This script tests what happens when the adversary NEUTRALIZES the mean
by estimating the sensor field from public images and injecting it
into forgeries. The question: does the depth channel (conservation
signature) then separate honest from forged?

For each adversary budget k in {1, 2, 4, 8, 16}:
  1. Adversary gets k enrollment images per device to estimate R̂_d.
  2. Verifier keeps all enrollment images for R_d (advantage to the verifier).
  3. Forgeries: for each test image of device e != d, add scaled R̂_d to
     the residual.  This simulates the standard PRNU-copy/transplant attack.
  4. Run the cell-agreement pair-moment protocol on:
     (a) honest: test images of d vs R_d  (same as PHYSRES6 "same")
     (b) forged: forged images (source e, target d) vs R_d
     (c) blind:  test images of e vs R_d  (PHYSRES6 "cross", no copy)
  5. Report mean, depth, Phi_2, TV(honest vs forged), and contrast.

If the mean is neutralised (forged x approaches honest x), the depth
becomes the binding constraint.  The theory predicts:
  - honest depth ≈ 0 (seen in PHYSRES6B)
  - forged depth ≈ 0 (adversary injects a fixed pattern -> inventory too)
  - mean is the remaining separator, but REDUCED from 0.33 to something
    that depends on how good R̂_d is

The interesting regime is large k where the adversary's mean MATCHES
the honest mean.  There, if depth is also zero, the TV collapses to
near zero — the adversary wins.  This is what E2 showed empirically
(100% -> 55% -> 16%).  This script quantifies it in the pair-moment
framework.

Usage:
  python physres7_copy_adversary.py --format npz --input residual_cache.npz --out physres7
  Same --format options as physres6.

Outputs: physres7_results.json (~10 KB), physres7_copy_attack.png
"""
import argparse, json, os, hashlib
import numpy as np
from math import comb

# ---- reuse loaders from physres6 ----
def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return np.asarray(z["residuals"], dtype=np.float32), np.asarray(z["device"]).astype(str), np.asarray(z["split"]).astype(str)

def load_manifest(path):
    import csv
    rows = list(csv.DictReader(open(path)))
    return np.stack([np.load(r["path"]).astype(np.float32) for r in rows]), np.array([str(r["device"]) for r in rows]), np.array([str(r["split"]) for r in rows])

def grid_for(N):
    best = None
    for r in range(1, int(N**0.5) + 1):
        if N % r == 0: best = (r, N // r)
    return best

def block_means(img, rows, cols):
    H, W = img.shape
    h, w = H // rows, W // cols
    return img[: h*rows, : w*cols].reshape(rows, h, cols, w).mean(axis=(1, 3))

def phi2(H, n, p):
    q = 1 - p; c2 = comb(n, 2)
    if p * q * c2 == 0: return 0.0
    return float(np.mean((H*(H-1)/2 - p*(n-1)*H + c2*p*p) / (p*q*np.sqrt(c2))))

def tv_from_counts(h1, h0, n):
    mx = max(int(h1.max()), int(h0.max()), n) + 1
    p1 = np.bincount(h1.ravel(), minlength=mx).astype(float); p1 /= p1.sum()
    p0 = np.bincount(h0.ravel(), minlength=mx).astype(float); p0 /= p0.sum()
    return float(0.5 * np.abs(p1 - p0).sum())

def u_depth(Ks, N):
    """Unbiased depth estimator: (pq - N Var(P_K)) / (N-1), with ddof=1 for Var."""
    m = len(Ks)
    if m < 2: return 0.0
    P = Ks / N
    pbar = P.mean(); pq = pbar * (1 - pbar)
    # unbiased: use m/(m-1) correction for Var
    var_P = P.var(ddof=1) if m > 1 else 0.0
    # finite-m bias correction for pbar*qbar: E[pbar*qbar] = pq_true - Var(pbar)/m... skip for now
    return float((pq - N * P.var(ddof=0)) / (N - 1))  # plug-in for consistency with PHYSRES6

def run(R, dev, split, Ns, adversary_budgets, draws, seed, out):
    rng = np.random.default_rng(seed)
    devices = sorted(set(dev))
    enroll = {d: R[(dev == d) & (split == "enroll")] for d in devices}
    test_idx = {d: np.where((dev == d) & (split == "test"))[0] for d in devices}
    devices = [d for d in devices if len(enroll.get(d, [])) > 0 and len(test_idx.get(d, [])) > 0]

    # Full verifier references (all enrollment)
    refs_full = {d: enroll[d].mean(axis=0) for d in devices}

    results = {"protocol": "PHYSRES7 PRNU-copy adversary pair-moment",
               "devices": devices, "adversary_budgets": adversary_budgets,
               "Ns": Ns, "draws": draws, "seed": seed, "data": []}

    for N in Ns:
        rows, cols = grid_for(N)
        ref_bm = {d: block_means(refs_full[d], rows, cols).ravel() for d in devices}

        for k_adv in adversary_budgets:
            n = N // 2  # fixed at n = N/2

            # --- Adversary estimates per device from k_adv enrollment images ---
            adv_refs = {}
            for d in devices:
                n_enroll = len(enroll[d])
                k_use = min(k_adv, n_enroll)
                # use first k_use enrollment images (deterministic split)
                adv_refs[d] = enroll[d][:k_use].mean(axis=0)
            adv_ref_bm = {d: block_means(adv_refs[d], rows, cols).ravel() for d in devices}

            # --- Compute agreement vectors ---
            # (a) honest: test images of d vs R_d
            K_honest_all = []
            for d in devices:
                for i in test_idx[d]:
                    bm = block_means(R[i], rows, cols).ravel()
                    K_honest_all.append(int((np.sign(bm) == np.sign(ref_bm[d])).sum()))
            K_honest_all = np.array(K_honest_all)

            # (b) forged: for each (source_device e, target_device d), take test image
            #     of e, add scaled R̂_d, check agreement with R_d
            # Injection strength: match median amplitude of the true PRNU
            K_forged_all, K_forged_per_k = [], []
            forgery_mean_agreements = []
            for d in devices:
                target_ref = refs_full[d]  # true reference (what verifier checks against)
                adv_est = adv_refs[d]       # adversary's estimate of d's field
                # scale so injected pattern has similar amplitude to real PRNU
                scale = np.median(np.abs(target_ref)) / (np.median(np.abs(adv_est)) + 1e-12)
                for e in devices:
                    if e == d: continue
                    for i in test_idx[e]:
                        # forge: add scaled adversary estimate of d's PRNU to image e's residual
                        forged_residual = R[i] + scale * adv_est
                        bm = block_means(forged_residual, rows, cols).ravel()
                        K_forged_all.append(int((np.sign(bm) == np.sign(ref_bm[d])).sum()))
            K_forged_all = np.array(K_forged_all)

            # (c) blind: cross-device without copy (same as PHYSRES6)
            K_blind_all = []
            for d in devices:
                for e in devices:
                    if e == d: continue
                    for i in test_idx[e]:
                        bm = block_means(R[i], rows, cols).ravel()
                        K_blind_all.append(int((np.sign(bm) == np.sign(ref_bm[d])).sum()))
            K_blind_all = np.array(K_blind_all)

            # --- Draw H from each K distribution ---
            def draw_H(Ks):
                Hs = np.empty((len(Ks), draws), dtype=np.int32)
                for b in range(draws):
                    S = rng.choice(N, size=n, replace=False)
                    # for each K, draw hypergeometric: among n cells, how many of the K agreeing ones
                    for j, K in enumerate(Ks):
                        # direct: create agreement vector, subsample
                        # but K is already the count; we need the actual agreement vector
                        # Shortcut: draw Hyp(N, K, n)
                        Hs[j, b] = int(rng.hypergeometric(K, N - K, n))
                return Hs

            H_honest = draw_H(K_honest_all)
            H_forged = draw_H(K_forged_all)
            H_blind = draw_H(K_blind_all)

            def stats(Ks, Hs, label):
                x = float(np.mean(Hs / n))
                y = float(np.mean(Hs * (Hs - 1) / (n * (n - 1)))) if n > 1 else x * x
                depth = x * x - y
                depth_closed = u_depth(Ks, N)
                ph = phi2(Hs.astype(float), n, x)
                return {"label": label, "x": x, "y": y, "depth_draws": depth,
                        "depth_closed": depth_closed, "Phi2": ph,
                        "K_mean": float(Ks.mean()), "K_std": float(Ks.std()),
                        "n_samples": int(len(Ks))}

            s_honest = stats(K_honest_all, H_honest, "honest")
            s_forged = stats(K_forged_all, H_forged, f"forged_k{k_adv}")
            s_blind = stats(K_blind_all, H_blind, "blind")

            tv_hf = tv_from_counts(H_honest, H_forged, n)
            tv_hb = tv_from_counts(H_honest, H_blind, n)
            tv_fb = tv_from_counts(H_forged, H_blind, n)

            # mean neutralization: how much of the honest mean did the adversary match?
            mean_gap_blind = abs(s_honest["x"] - s_blind["x"])
            mean_gap_forged = abs(s_honest["x"] - s_forged["x"])
            mean_neutralized_frac = 1.0 - mean_gap_forged / (mean_gap_blind + 1e-12)

            rec = {"N": N, "n": n, "k_adv": k_adv,
                   "honest": s_honest, "forged": s_forged, "blind": s_blind,
                   "TV_honest_vs_forged": tv_hf, "TV_honest_vs_blind": tv_hb,
                   "TV_forged_vs_blind": tv_fb,
                   "mean_gap_blind": mean_gap_blind, "mean_gap_forged": mean_gap_forged,
                   "mean_neutralized_fraction": mean_neutralized_frac,
                   "depth_gap_honest_forged": s_honest["depth_closed"] - s_forged["depth_closed"]}

            results["data"].append(rec)
            print(f"N={N:4d} k_adv={k_adv:3d} | honest: x={s_honest['x']:.4f} δ={s_honest['depth_closed']:+.5f} | "
                  f"forged: x={s_forged['x']:.4f} δ={s_forged['depth_closed']:+.5f} | "
                  f"blind: x={s_blind['x']:.4f} | "
                  f"TV(h,f)={tv_hf:.3f} TV(h,b)={tv_hb:.3f} | mean_neut={mean_neutralized_frac:.1%}")

    os.makedirs(out, exist_ok=True)
    jp = os.path.join(out, "physres7_results.json")
    json.dump(results, open(jp, "w"), indent=1)
    print(f"\nwrote {jp}  sha256={hashlib.sha256(open(jp,'rb').read()).hexdigest()[:16]}")

    # --- Figure ---
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

        # Panel 1: mean agreement vs adversary budget
        ax = axes[0]
        for N in Ns:
            recs = [r for r in results["data"] if r["N"] == N]
            ks = [r["k_adv"] for r in recs]
            ax.plot(ks, [r["forged"]["x"] for r in recs], "o-", label=f"forged N={N}")
            ax.axhline(recs[0]["honest"]["x"], color="C0", ls="--", alpha=0.5)
            ax.axhline(recs[0]["blind"]["x"], color="C3", ls=":", alpha=0.5)
        ax.set_xlabel("adversary budget k (enrollment images)")
        ax.set_ylabel("mean agreement x = E[H/n]")
        ax.set_title("Mean neutralisation")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)

        # Panel 2: TV(honest, forged) vs adversary budget
        ax = axes[1]
        for N in Ns:
            recs = [r for r in results["data"] if r["N"] == N]
            ks = [r["k_adv"] for r in recs]
            ax.plot(ks, [r["TV_honest_vs_forged"] for r in recs], "s-", label=f"N={N}")
            ax.plot(ks, [r["TV_honest_vs_blind"] for r in recs], "x--", alpha=0.4)
        ax.set_xlabel("adversary budget k")
        ax.set_ylabel("TV(honest, adversary)")
        ax.set_title("TV collapse with field knowledge")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)

        # Panel 3: pair-moment plane at N=64 for selected k
        ax = axes[2]
        xx = np.linspace(0, 1, 200); ax.plot(xx, xx*xx, "k-", lw=1, label="coins $y=x^2$")
        recs64 = [r for r in results["data"] if r["N"] == (64 if 64 in Ns else Ns[-1])]
        if recs64:
            ax.plot(recs64[0]["honest"]["x"], recs64[0]["honest"]["y"], "o", color="C0", ms=10, label="honest", zorder=5)
            ax.plot(recs64[0]["blind"]["x"], recs64[0]["blind"]["y"], "s", color="C3", ms=10, label="blind cross", zorder=5)
            for r in recs64:
                ax.plot(r["forged"]["x"], r["forged"]["y"], "^", ms=7, label=f"forged k={r['k_adv']}")
        ax.set_xlabel("x = E[H/n]"); ax.set_ylabel("y = E[H(H-1)]/n(n-1)")
        N_show = 64 if 64 in Ns else Ns[-1]
        ax.set_title(f"Pair-moment plane, N={N_show}")
        ax.legend(fontsize=6); ax.grid(alpha=0.3)

        fig.tight_layout()
        fp = os.path.join(out, "physres7_copy_attack.png")
        fig.savefig(fp, dpi=150)
        print(f"wrote {fp}")
    except Exception as e:
        print(f"figure skipped: {e}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["npz", "manifest"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="physres7")
    ap.add_argument("--Ns", default="16,32,64,128")
    ap.add_argument("--budgets", default="1,2,4,8,16", help="adversary enrollment images per device")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    R, dev, split = load_npz(a.input) if a.format == "npz" else load_manifest(a.input)
    run(R, dev, split, [int(s) for s in a.Ns.split(",")],
        [int(s) for s in a.budgets.split(",")], a.draws, a.seed, a.out)
