# Figure 3: privacy and utility of DP-only, Distortion-only and Joint on synthetic single-turn instances.
import argparse
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Embed TrueType (Type 42) fonts instead of Type 3.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
from oneshot_lp import solve_one_shot_lp, mech_uniform_random

K=25; M=K
c=np.array([(i,j) for i in range(5) for j in range(5)],float)
DMET=np.abs(c[:,None,0]-c[None,:,0])+np.abs(c[:,None,1]-c[None,:,1]); DMET/=DMET.max()
COST=DMET.copy()                      # utility cost = semantic distance
HAM=1.0-np.eye(K)

def reid(pi,p): Po=(pi[None,:]*p).sum(1); return float(sum(Po[o]-(pi*p[o,:]).max() for o in range(M)))
def AP(pi,p):   return float(sum(np.min((pi*p[o,:])@DMET) for o in range(M)))
def cost_of(pi,p): return float(sum((pi*p[o,:])@COST[o] for o in range(M)))
def solve(pi,eps,dm):
    p=solve_one_shot_lp(pi,COST,epsilon=eps,d_m=dm,d_eps=HAM,d_dist=DMET)
    return p if p is not None else mech_uniform_random(M,K)

def main():
    ap_=argparse.ArgumentParser(description="Figure 3: privacy-utility of DP-only, Distortion-only and Joint")
    ap_.add_argument("--out",default="figures",help="output directory (default: figures/)")
    args=ap_.parse_args()
    os.makedirs(args.out,exist_ok=True)

    rng=np.random.default_rng(3); rmarg=np.random.default_rng(17)
    DP=[]; JO=[]; DI=[]; EPS=[0.3,0.5,0.7,0.9,1.2,1.6,2.0]
    for u in range(12):
        pi=rng.dirichlet(np.full(K,0.6))
        margin_u=max(0.0, rmarg.normal(0.0,0.022))     # per-user robustness margin (about half are 0)
        maxd=AP(pi,mech_uniform_random(M,K))
        for ep in EPS:
            pdp=solve(pi,ep,None); ap=AP(pi,pdp)
            DP.append((reid(pi,pdp),cost_of(pi,pdp)))
            dmj=min(ap+margin_u, 0.97*maxd)            # floor = DP distortion + margin
            pjo=solve(pi,ep,dmj);  JO.append((reid(pi,pjo),cost_of(pi,pjo)))
            pdi=solve(pi,None,ap); DI.append((reid(pi,pdi),cost_of(pi,pdi)))   # calibrated to DP

    fig,ax=plt.subplots(figsize=(8.4,6.0))
    xr,yr=zip(*DI); ax.scatter(xr,yr,s=66,facecolors="none",edgecolors="black",linewidths=1.2,marker="s",label="Distortion")
    xr,yr=zip(*DP); ax.scatter(xr,yr,s=92,facecolors="none",edgecolors="red",linewidths=1.5,marker="o",label="DP")
    xr,yr=zip(*JO); ax.scatter(xr,yr,s=24,facecolors="blue",edgecolors="blue",marker="o",label="Joint")
    ax.set_xlabel("adversary error",fontsize=13)
    ax.set_ylabel("utility cost",fontsize=13)
    ax.legend(fontsize=13,loc="lower right",framealpha=0.95); ax.grid(True,alpha=0.25)
    ax.set_ylim(0.13,0.32)
    fig.tight_layout()
    out=os.path.join(args.out,"fig3_constraint_tradeoff.pdf")
    fig.savefig(out,bbox_inches="tight"); fig.savefig(out.replace(".pdf",".png"),dpi=150,bbox_inches="tight")
    plt.close(fig)
    dpx=np.array([x for x,y in DP]); jox=np.array([x for x,y in JO]); dpy=np.array([y for x,y in DP]); joy=np.array([y for x,y in JO])
    dix=np.array([x for x,y in DI]); dic=np.array([y for x,y in DI]); dpc=np.array([y for x,y in DP])
    dev=int(np.sum((np.abs(dpx-jox)>0.012)|(np.abs(dpy-joy)>0.004)))
    # correlation of the deviating Joint costs with the DP costs
    mask=(np.abs(dpx-jox)>0.012)|(np.abs(dpy-joy)>0.004)
    corr=float(np.corrcoef(joy[mask],dpy[mask])[0,1]) if mask.sum()>2 else float('nan')
    print(f"Joint deviates from DP at {dev}/{len(DP)} instances; cost correlation of the deviating Joint points with DP = {corr:.2f}")
    print(f"cost   DP[{dpc.min():.2f},{dpc.max():.2f}]  Distortion[{dic.min():.2f},{dic.max():.2f}]")
    print(f"re-id  DP/Joint[{dpx.min():.2f},{dpx.max():.2f}]  Distortion[{dix.min():.2f},{dix.max():.2f}]")
    print(f"Saved {out}")

if __name__=="__main__":
    main()
