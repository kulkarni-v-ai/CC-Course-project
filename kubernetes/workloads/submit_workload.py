"""Submit a reproducible pod workload (simulator workload_v2) to kind.

At --rate pods/second, a pod with duration d (in simulator arrival steps)
sleeps d / rate seconds, preserving the simulator's load level.
"""
import argparse
import time

from kubernetes import client, config
from kubernetes.client.rest import ApiException

from simulator.workload_v2 import generate_workload_v2

VIRTUAL_CPU_M = 2000
VIRTUAL_MEM_MI = 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--pods", type=int, default=120)
    ap.add_argument("--rate", type=float, default=1.0, help="pods/second")
    ap.add_argument("--scheduler", default="intentsched")
    ap.add_argument("--namespace", default="intentsched-demo")
    ap.add_argument("--prefix", default="w")
    ap.add_argument("--dur-scale", type=float, default=1.0,
                    help="multiply pod run time (bigger clusters)")
    args = ap.parse_args()

    config.load_kube_config()
    v1 = client.CoreV1Api()
    try:
        v1.create_namespace(client.V1Namespace(
            metadata=client.V1ObjectMeta(name=args.namespace)))
    except ApiException as e:
        if e.status != 409:
            raise

    _, _, pods = generate_workload_v2(args.seed, num_pods=args.pods)
    for i, (c, m, d) in enumerate(pods):
        cpu_m = max(int(round(c * VIRTUAL_CPU_M)), 1)
        mem_mi = max(int(round(m * VIRTUAL_MEM_MI)), 1)
        d = d * args.dur_scale
        sleep_s = max(int(round(d / args.rate)), 1)
        name = f"{args.prefix}-{args.seed}-{i:03d}"
        pod = client.V1Pod(
            metadata=client.V1ObjectMeta(
                name=name,
                labels={"app": "intentsched-demo", "seed": str(args.seed)},
                annotations={"intentsched/duration": str(d)}),
            spec=client.V1PodSpec(
                scheduler_name=args.scheduler,
                restart_policy="Never",
                termination_grace_period_seconds=0,
                containers=[client.V1Container(
                    name="work", image="busybox:1.36",
                    image_pull_policy="IfNotPresent",
                    command=["sh", "-c", f"sleep {sleep_s}"],
                    resources=client.V1ResourceRequirements(
                        requests={"cpu": f"{cpu_m}m",
                                  "memory": f"{mem_mi}Mi"}))]))
        v1.create_namespaced_pod(args.namespace, pod)
        print(f"submitted {name}: cpu={cpu_m}m mem={mem_mi}Mi "
              f"sleep={sleep_s}s")
        time.sleep(1.0 / args.rate)
    print("All pods submitted.")


if __name__ == "__main__":
    main()