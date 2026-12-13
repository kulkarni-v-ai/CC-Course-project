"""
Slow-loop SLO controller in simulator v2.
Actuator 1 (preference): lambda <- clip(lambda + eta*(v - delta), 0, LMAX);
                         w = (w0 + lambda*w_lat) / (1 + lambda).
Actuator 2 (mask):       when lambda >= CAP_LAMBDA, soft utilization cap
                         rho_max = 1 - 1/SLO_FACTOR (M/M/1 inversion).
Energy and latency are simulator proxies.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sb3_contrib import MaskablePPO

from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2, SLO_FACTOR
from simulator.workload_v2 import sample_background, sample_pods

MODEL = "rl/models/intentsched_ppo_v22.zip"
SEEDS = list(range(1000, 1005))
WINDOW = 25
ETA = 2.0
LAMBDA_MAX = 9.0
CAP_LAMBDA = 3.0
RHO_SLO = 1.0 - 1.0 / SLO_FACTOR          # 0.75
W0 = np.array([0.9, 0.05, 0.05])          # energy intent (audit log v1)
BUDGET = 0.05
W_LAT = np.array([0.05, 0.9, 0.05])
PHASES = [(200, (20, 60), "normal"),
          (200, (50, 110), "surge"),
          (200, (20, 60), "normal")]
MODES = ["static_energy", "dual", "dual_cap", "static_latency",
         "least_loaded"]
COLORS = {"static_energy": "tab:green", "dual": "tab:blue",
          "dual_cap": "tab:purple", "static_latency": "tab:red",
          "least_loaded": "gray"}


def surge_workload(seed, num_nodes=5):
    rng = np.random.default_rng(seed)
    cpu, mem = sample_background(rng, num_nodes)
    pods, labels = [], []
    for n, dur, name in PHASES:
        pods += sample_pods(rng, n, dur)
        labels += [name] * n
    return (cpu, mem, pods), labels


def blend(w0, lam):
    w = (w0 + lam * W_LAT) / (1.0 + lam)
    return w / w.sum()


def choose(model, env, obs, mode):
    mask = env.action_masks()
    if mode == "least_loaded":
        cand = np.where(mask)[0]
        load = 0.7 * env.cpu_usage + 0.3 * env.mem_usage
        return int(cand[np.argmin(load[cand])])
    a, _ = model.predict(obs, action_masks=mask, deterministic=True)
    return int(a)


def run(model, env, workload, labels, mode):
    w_start = W_LAT if mode == "static_latency" else W0
    obs, info = env.reset(options={"workload": workload,
                                   "preference": w_start})
    lam, series, done, t = 0.0, [], False, 0
    lat_i, e0, aw0, t0 = 0, 0.0, 0.0, 0
    while not done:
        obs, _, done, _, info = env.step(choose(model, env, obs, mode))
        t += 1
        if t % WINDOW == 0 or done:
            lf = np.asarray(env.latency_factors[lat_i:])
            viol = float(np.mean(lf > SLO_FACTOR)) if len(lf) else 0.0
            series.append({
                "mode": mode, "t": t, "phase": labels[t - 1],
                "lambda": lam, "cap_on": int(env.util_cap is not None),
                "w_energy": float(env.preference[0]),
                "w_latency": float(env.preference[1]),
                "viol_pct": 100 * viol,
                "energy": env.energy_total - e0,
                "awake": (env.awake_sum - aw0) / (t - t0),
            })
            if mode in ("dual", "dual_cap"):
                lam = float(np.clip(lam + ETA * (viol - BUDGET),
                                    0.0, LAMBDA_MAX))
                env.set_preference(blend(W0, lam))
            if mode == "dual_cap":
                env.set_util_cap(RHO_SLO if lam >= CAP_LAMBDA else None,
                                 hard=False)
            lat_i, e0, aw0, t0 = (len(env.latency_factors),
                                  env.energy_total, env.awake_sum, t)
    return info, series


def main():
    model = MaskablePPO.load(MODEL, device="cpu")
    env = IntentSchedEnvV2(num_pods=sum(n for n, _, _ in PHASES))
    summaries = {m: [] for m in MODES}
    all_series = []

    for seed in SEEDS:
        workload, labels = surge_workload(seed)
        for mode in MODES:
            info, series = run(model, env, workload, labels, mode)
            for row in series:
                row["seed"] = seed
            all_series += series
            surge = [r for r in series if r["phase"] == "surge"]
            summaries[mode].append({
                "energy": info["energy_total"],
                "viol": info["slo_violation_rate"],
                "surge_viol": float(np.mean([r["viol_pct"]
                                             for r in surge])),
                "awake": info["mean_awake_nodes"],
                "over": 100 * np.mean([r["viol_pct"] > 100 * BUDGET
                                       for r in series]),
                "relax": info.get("cap_relaxations", 0),
            })

    os.makedirs("results", exist_ok=True)
    with open("results/dual_controller_series.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_series[0]))
        wr.writeheader()
        wr.writerows(all_series)

    print(f"\nDUAL CONTROLLER — energy intent {W0.tolist()}, SLO budget "
          f"{100*BUDGET:.0f}%, normal->surge->normal, {len(SEEDS)} seeds")
    print(f"{'Mode':<15}{'Energy':>15}{'SLO viol %':>13}"
          f"{'Surge viol %':>15}{'Awake':>11}{'Win>budget %':>15}"
          f"{'Cap relax':>12}")
    for mode in MODES:
        s = summaries[mode]

        def ms(k):
            v = np.array([x[k] for x in s], dtype=float)
            return f"{v.mean():.1f}±{v.std(ddof=1):.1f}"
        print(f"{mode:<15}{ms('energy'):>15}{ms('viol'):>13}"
              f"{ms('surge_viol'):>15}{ms('awake'):>11}{ms('over'):>15}"
              f"{ms('relax'):>12}")

    seed0 = SEEDS[0]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for mode in MODES:
        rows = [r for r in all_series
                if r["seed"] == seed0 and r["mode"] == mode]
        ts = [r["t"] for r in rows]
        axes[0].plot(ts, [r["viol_pct"] for r in rows], "o-", ms=3,
                     color=COLORS[mode], label=mode)
        axes[2].plot(ts, [r["awake"] for r in rows], "o-", ms=3,
                     color=COLORS[mode], label=mode)
        if mode in ("dual", "dual_cap"):
            axes[1].plot(ts, [r["lambda"] for r in rows], "o-", ms=3,
                         color=COLORS[mode], label=f"λ ({mode})")
    axes[0].axhline(100 * BUDGET, color="k", ls=":", label="SLO budget")
    axes[1].axhline(CAP_LAMBDA, color="k", ls=":", label="cap threshold")
    for ax in axes:
        ax.axvspan(200, 400, color="orange", alpha=0.12)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("SLO violations (%)")
    axes[1].set_ylabel("λ")
    axes[2].set_ylabel("Awake nodes")
    axes[2].set_xlabel("Pod arrivals (shaded = surge)")
    fig.suptitle("SLO controller: preference steering + utilization cap")
    fig.tight_layout()
    fig.savefig("results/dual_controller_timeseries.png", dpi=200)
    print("\nSaved results/dual_controller_series.csv and "
          "results/dual_controller_timeseries.png")


if __name__ == "__main__":
    main()