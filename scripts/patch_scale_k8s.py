"""Prepare the Kubernetes side for larger clusters. Run once from the project
folder:  python scripts/patch_scale_k8s.py

1. scheduler: adds --policy scorer (size-independent node scorer, any number
   of workers) with the same cap guardrail as PPO; the 5-node limit stays
   only for the PPO policy.
2. submitter: adds --dur-scale (pod run time multiplier; default 1.0 keeps
   old behaviour) so a bigger cluster can carry proportionally more pods.
3. analysis: K8S_DIR env var + scorer comparisons in analyze_k8s_final.py.

Every file is backed up as <file>.bak_scale; the script aborts without
writing anything if an expected line is not found.
"""
import shutil
import sys

PATCHES = {
    "kubernetes/scheduler-plugin/intentsched_scheduler.py": [
        ("NUM_MODEL_NODES = 5\n",
         "NUM_MODEL_NODES = 5\nLIMIT = {\"n\": NUM_MODEL_NODES}   "
         "# raised for the size-independent scorer\n", 1),
        ("        return nodes[:NUM_MODEL_NODES]\n",
         "        return nodes[:LIMIT[\"n\"]]\n", 2),
        ("        self.state = (CacheState(self.v1, ns) if state_mode == \"cache\"",
         "        if policy == \"scorer\":\n"
         "            import sys as _sys\n"
         "            import torch as th\n"
         "            th.set_num_threads(1)\n"
         "            _sys.path.insert(0, os.path.join(os.path.dirname(\n"
         "                os.path.abspath(__file__)), \"..\", \"..\", \"scripts\"))\n"
         "            import scalable_policy as _sp\n"
         "            self.sp = _sp\n"
         "            self.scorer = _sp.load(model_path)\n"
         "            LIMIT[\"n\"] = 10_000\n"
         "        self.state = (CacheState(self.v1, ns) if state_mode == \"cache\"", 1),
        ("        else:\n            # same 21-feature layout as IntentSchedEnvV2._get_obs()",
         "        elif self.policy == \"scorer\":\n"
         "            feats = []\n"
         "            for i in range(k):\n"
         "                feats += [cpu[i], mem[i], float(count[i] > 0)]\n"
         "            feats += [pc, pm, min(dur / 100.0, 1.0)] + pref[\"w\"].tolist()\n"
         "            obs = np.clip(np.asarray(feats, dtype=np.float32), 0.0, 1.0)\n"
         "            a = self.sp.choose(self.scorer, obs, allowed.astype(bool), k)\n"
         "        else:\n            # same 21-feature layout as IntentSchedEnvV2._get_obs()", 1),
        ("        if self.policy == \"ppo\":\n            pref = dict(pref)",
         "        if self.policy in (\"ppo\", \"scorer\"):\n            pref = dict(pref)", 1),
        ("choices=[\"ppo\", \"least_loaded\", \"best_fit\"]",
         "choices=[\"ppo\", \"scorer\", \"least_loaded\", \"best_fit\"]", 1),
    ],
    "kubernetes/workloads/submit_workload.py": [
        ("    ap.add_argument(\"--prefix\", default=\"w\")\n",
         "    ap.add_argument(\"--prefix\", default=\"w\")\n"
         "    ap.add_argument(\"--dur-scale\", type=float, default=1.0,\n"
         "                    help=\"multiply pod run time (bigger clusters)\")\n", 1),
        ("        sleep_s = max(int(round(d / args.rate)), 1)\n",
         "        d = d * args.dur_scale\n"
         "        sleep_s = max(int(round(d / args.rate)), 1)\n", 1),
    ],
    "scripts/analyze_k8s_final.py": [
        ("D = \"results/k8s_final\"\n",
         "D = os.environ.get(\"K8S_DIR\", \"results/k8s_final\")\n", 1),
        ("ORDER = [\"ppo_energy\",",
         "ORDER = [\"scorer_energy\", \"scorer_latency\", \"ppo_energy\",", 1),
        ("PAIRS = [(\"ppo_energy\", \"ppo_latency\"),",
         "PAIRS = [(\"scorer_energy\", \"scorer_latency\"),\n"
         "         (\"scorer_energy\", \"bestfit_cap\"),\n"
         "         (\"scorer_energy\", \"least_loaded\"),\n"
         "         (\"scorer_latency\", \"least_loaded\"),\n"
         "         (\"ppo_energy\", \"ppo_latency\"),", 1),
    ],
}


def main():
    staged = {}
    for path, edits in PATCHES.items():
        try:
            src = open(path).read()
        except OSError:
            sys.exit(f"ABORT: cannot read {path}")
        if path.endswith("intentsched_scheduler.py") and 'policy == "scorer"' in src:
            sys.exit(f"ABORT: {path} already patched")
        for old, new, count in edits:
            n = src.count(old)
            if n != count:
                sys.exit(f"ABORT: in {path} expected {count} match(es), "
                         f"found {n}: {old[:60]!r}")
            src = src.replace(old, new)
        staged[path] = src
    for path, src in staged.items():
        shutil.copy(path, path + ".bak_scale")
        open(path, "w").write(src)
        print(f"patched {path}  (backup: {path}.bak_scale)")
    print("OK")


if __name__ == "__main__":
    main()
