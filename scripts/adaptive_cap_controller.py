"""B: SLO-budget-spending controller (PI on the utilization cap).
Starts at the SLO-derived cap rho=0.75 (0 violations, +6% energy in the
static eval) and RAISES the cap while violations are under budget (saving
energy), LOWERS it when over. Velocity-form PI, clipped to [RHO_MIN,RHO_MAX]
(clipping = anti-windup). Gains fixed a priori, NOT tuned on these seeds.
Fresh env per run; cap set explicitly after every reset.
Energy and latency are simulator proxies.
Usage: MODEL=rl/models/intentsched_ppo_v24_bc.zip PYTHONPATH="$PWD" \
       python -u scripts/adaptive_cap_controller.py
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_controller_sim import (BUDGET, CAP_LAMBDA, ETA, LAMBDA_MAX,  # noqa
                                 PHASES, RHO_SLO, SEEDS, W0, WINDOW, blend,
                                 choose, surge_workload)
from simulator.envs.intentsched_env_v2 import (IntentSchedEnvV2,  # noqa
                                               SLO_FACTOR)

MODEL = os.environ.get("MODEL", "rl/models/intentsched_ppo_v24_bc.zip")
TAG = os.path.splitext(os.path.basename(MODEL))[0]
KP, KI = 0.3, 0.6                 # fixed a priori
RHO_MIN, RHO_MAX = 0.60, 0.95
MODES = ["static_energy", "dual_cap", "static_energy_cap", "adaptive_cap",
         "least_loaded"]
COLORS = {"static_energy": "tab:green", "dual_cap": "tab:purple",
          "static_energy_cap": "tab:orange", "adaptive_cap": "tab:blue",
          "least_loaded": "gray"}
N_PODS = sum(n for n, _, _ in PHASES)


def run(model, workload, labels, mode):
    env = IntentSchedEnvV2(num_pods=N_PODS)            # fresh env per run
    obs, info = env.reset(options={"workload": workload, "preference": W0})
    rho = RHO_SLO
    env.set_util_cap(RHO_SLO if mode in ("static_energy_cap",
                                         "adaptive_cap") else None,
                     hard=False)
    lam, e_prev, series, done, t = 0.0, 0.0, [], False, 0
    lat_i, e0, aw0, t0 = 0, 0.0, 0.0, 0
    while not done:
        obs, _, done, _, info = env.step(choose(model, env, obs, mode))
        t += 1
        if t % WINDOW == 0 or done:
            lf = np.asarray(env.latency_factors[lat_i:])
            viol = float(np.mean(lf > SLO_FACTOR)) if len(lf) else 0.0
            series.append({
                "mode": mode, "t": t, "phase": labels[t - 1],
                "lambda": lam,
                "cap": env.util_cap if env.util_cap is not None else np.nan,
                "viol_pct": 100 * viol,
                "energy": env.energy_total - e0,
                "awake": (env.awake_sum - aw0) / (t - t0),
            })
            if mode == "dual_cap":                      # original design
                lam = float(np.clip(lam + ETA * (viol - BUDGET),
                                    0.0, LAMBDA_MAX))
                env.set_preference(blend(W0, lam))
                env.set_util_cap(RHO_SLO if lam >= CAP_LAMBDA else None,
                                 hard=False)
            elif mode == "adaptive_cap":                # PI on the cap
                e = viol - BUDGET
                rho = float(np.clip(rho - (KP * (e - e_prev) + KI * e),
                                    RHO_MIN, RHO_MAX))
                e_prev = e
                env.set_util_cap(rho, hard=False)
            lat_i, e0, aw0, t0 = (len(env.latency_factors),
                                  env.energy_total, env.awake_sum, t)
    return info, series


def main():
    model = MaskablePPO.load(MODEL, device="cpu")
    summaries = {m: [] for m in MODES}
    all_series = []
    for seed in SEEDS:
        workload, labels = surge_workload(seed)
        for mode in MODES:
            info, series = run(model, workload, labels, mode)
            for row in series:
                row["seed"] = seed
            all_series += series
            surge = [r for r in series if r["phase"] == "surge"]
            caps = [r["cap"] for r in series if not np.isnan(r["cap"])]
            summaries[mode].append({
                "energy": info["energy_total"],
                "viol": info["slo_violation_rate"],
                "surge_viol": float(np.mean([r["viol_pct"] for r in surge])),
                "awake": info["mean_awake_nodes"],
                "over": 100 * np.mean([r["viol_pct"] > 100 * BUDGET
                                       for r in series]),
                "cap": float(np.mean(caps)) if caps else np.nan,
            })
        print(f"seed {seed} done")

    os.makedirs("results", exist_ok=True)
    csv_path = f"results/adaptive_cap_series_{TAG}.csv"
    png_path = f"results/adaptive_cap_timeseries_{TAG}.png"
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_series[0]))
        wr.writeheader()
        wr.writerows(all_series)

    print(f"\nSLO CONTROLLERS ({TAG}) — energy intent, budget "
          f"{100 * BUDGET:.0f}%, normal->surge->normal, {len(SEEDS)} seeds")
    print(f"{'Mode':<19}{'Energy':>15}{'SLO viol %':>13}{'Surge viol %':>15}"
          f"{'Awake':>11}{'Win>budget %':>15}{'Mean cap':>10}")
    for mode in MODES:
        s = summaries[mode]

        def ms(k):
            v = np.array([x[k] for x in s], dtype=float)
            if np.all(np.isnan(v)):
                return "-"
            return f"{np.nanmean(v):.1f}±{np.nanstd(v, ddof=1):.1f}"

        cap = np.array([x["cap"] for x in s], dtype=float)
        cap_s = "-" if np.all(np.isnan(cap)) else f"{np.nanmean(cap):.3f}"
        print(f"{mode:<19}{ms('energy'):>15}{ms('viol'):>13}"
              f"{ms('surge_viol'):>15}{ms('awake'):>11}{ms('over'):>15}"
              f"{cap_s:>10}")

    seed0 = SEEDS[0]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for mode in MODES:
        rows = [r for r in all_series
                if r["seed"] == seed0 and r["mode"] == mode]
        ts = [r["t"] for r in rows]
        axes[0].plot(ts, [r["viol_pct"] for r in rows], "o-", ms=3,
                     color=COLORS[mode], label=mode)
        axes[1].plot(ts, [r["cap"] for r in rows], "o-", ms=3,
                     color=COLORS[mode], label=mode)
        axes[2].plot(ts, [r["awake"] for r in rows], "o-", ms=3,
                     color=COLORS[mode], label=mode)
    axes[0].axhline(100 * BUDGET, color="k", ls=":", label="SLO budget")
    axes[1].axhline(RHO_SLO, color="k", ls=":", label="SLO-derived cap")
    for ax in axes:
        ax.axvspan(200, 400, color="orange", alpha=0.12)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("SLO violations (%)")
    axes[1].set_ylabel("Utilization cap")
    axes[2].set_ylabel("Awake nodes")
    axes[2].set_xlabel("Pod arrivals (shaded = surge)")
    fig.suptitle(f"Budget-spending cap controller ({TAG})")
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    print(f"\nSaved {csv_path} and {png_path}")


if __name__ == "__main__":
    main()