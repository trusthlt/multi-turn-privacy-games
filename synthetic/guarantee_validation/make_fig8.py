# Figure 8: empirical Bayes error of capped randomized response against the two guarantees.
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Serif / Computer-Modern fonts to match the LaTeX body. Curves are told apart
# by line style (no markers) so the figure stays readable in grayscale.
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "axes.linewidth": 0.8, "font.size": 11,
                     "xtick.direction": "out", "ytick.direction": "out"})
# Embed TrueType (Type 42) fonts instead of Type 3.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

from cpg_validation import cpg_certificate, D_M           # odds form
from counts_bound_exact import all_le_table, counts_exact
from counts_final import op_rollout                       # vectorized capped rollout

K_GRID = [10, 20]
EPS_GRID = [0.25, 0.5, 1.0]
T = 50
M = 100_000    # rollouts of the capped mechanism (paper setting); see --rollouts
SEED = 7

def main():
    ap = argparse.ArgumentParser(description="Figure 8: empirical Bayes error of capped randomized response against the two guarantees.")
    ap.add_argument("--out", default="figures",
                    help="output directory (default: figures/)")
    ap.add_argument("--rollouts", type=int, default=M,
                    help="number of simulated trajectories for D^emp "
                         "(default: %(default)s, the paper setting)")
    args = ap.parse_args()
    M_run = args.rollouts
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(SEED); t_axis = np.arange(1, T + 1)
    Atab = {K: all_le_table(K, T) for K in K_GRID}
    fig, axes = plt.subplots(len(K_GRID), len(EPS_GRID),
                             figsize=(3.4 * len(EPS_GRID), 2.6 * len(K_GRID)),
                             sharex=True, sharey=True)
    curves = {}                       # (K,eps) -> (emp,cnt,cpg); computed once,
                                      # reused by the validity table below.
    for i, K in enumerate(K_GRID):
        for j, eps in enumerate(EPS_GRID):
            emp = op_rollout(K, eps, D_M, T, M_run, rng)
            cpg = cpg_certificate(K, eps, D_M, T)
            cnt = counts_exact(K, eps, Atab[K], D_M, T)
            curves[(K, eps)] = (emp, cnt, cpg)
            ax = axes[i, j]
            # Empirical = solid black, the two guarantees = dashed (C3)
            # and dotted (C1).
            ax.plot(t_axis, emp, ls="-", color="black", lw=1.5,
                    label=r"$D^{\mathrm{emp}}$")
            ax.plot(t_axis, cnt, ls="--", color="C3", lw=1.5,
                    label=r"$D^{\mathrm{cnt}}$ (Cor. 3)")
            ax.plot(t_axis, cpg, ls=":", color="C1", lw=1.8,
                    label=r"$D^{\mathrm{CPG}}$ (Thm. 1)")
            ax.axhline(D_M, ls=":", color="0.7", lw=0.8)
            ax.set_ylim(-0.02, 1.0); ax.grid(alpha=0.25, lw=0.5)
            ax.set_title(rf"$K={K},\ \varepsilon={eps}$", fontsize=9)
            if j == 0:
                ax.set_ylabel("adversary error")
            if i == len(K_GRID) - 1:
                ax.set_xlabel(r"turn $t$")
            if i == 0 and j == len(EPS_GRID) - 1:   # legend in the top-right panel
                ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    fig.tight_layout()
    local = os.path.join(args.out, "fig8_guarantee_validation.pdf")
    fig.savefig(local, bbox_inches="tight")
    fig.savefig(os.path.join(args.out, "fig8_guarantee_validation.png"), dpi=160,
                bbox_inches="tight")   # PNG preview
    plt.close(fig)
    print(f"rollouts N = {M_run}")
    print("validity (D^emp >= both certificates) and final-turn values:")
    print(f"  {'K':>2} {'eps':>4} | {'D^emp':>6} {'D^cnt':>6} {'D^CPG':>6} | valid")
    for K in K_GRID:
        for eps in EPS_GRID:
            emp, cnt, cpg = curves[(K, eps)]      # reuse (no recompute)
            ok = bool(np.all(emp + 6e-3 >= cnt) and np.all(emp + 6e-3 >= cpg))
            print(f"  {K:2d} {eps:4.2f} | {emp[-1]:6.3f} {cnt[-1]:6.3f} {cpg[-1]:6.3f} | {ok}")
    print(f"\nSaved {local}")

if __name__ == "__main__":
    main()
