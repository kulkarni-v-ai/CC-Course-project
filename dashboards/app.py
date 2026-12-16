"""IntentSched Cloud Console — FastAPI backend.

Run from the repository root:
  python -m uvicorn dashboards.app:app --host 127.0.0.1 --port 8501
or:
  python dashboards/app.py
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
INTENT_DIR = ROOT / "intent-engine"
if str(INTENT_DIR) not in sys.path:
    sys.path.insert(0, str(INTENT_DIR))

from llm_adapter import translate  # noqa: E402
from schema import IntentConfig, apply_policy  # noqa: E402
from dashboards.sim_core import run_episode  # noqa: E402

STATE_DIR = INTENT_DIR / "state"
CURRENT_PREF = STATE_DIR / "current_preference.json"
AUDIT_LOG = STATE_DIR / "audit_log.jsonl"
RESULTS_DIR = ROOT / "results"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="IntentSched Cloud Console", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if RESULTS_DIR.exists():
    app.mount("/results-assets", StaticFiles(directory=str(RESULTS_DIR)), name="results_assets")


class IntentTranslateRequest(BaseModel):
    intent: str = ""
    provider: str = Field(default="rule", pattern="^(rule|groq|ollama|raw-json)$")
    raw_json: Optional[str] = None
    apply: bool = False


class SimRunRequest(BaseModel):
    num_nodes: int = Field(default=10, ge=5, le=50)
    policy: str = Field(default="scorer", pattern="^(scorer|greedy|best_fit|least_loaded)$")
    seed: int = Field(default=1000, ge=0, le=999999)
    weights: List[float] = Field(default=[0.8, 0.1, 0.1], min_length=3, max_length=3)
    util_cap: Optional[float] = Field(default=0.75, ge=0.5, le=0.95)
    util_cap_hard: bool = False


class SimCompareRequest(BaseModel):
    num_nodes: int = Field(default=10, ge=5, le=50)
    seed: int = Field(default=1000, ge=0, le=999999)
    weights: List[float] = Field(default=[0.8, 0.1, 0.1], min_length=3, max_length=3)
    util_cap: Optional[float] = Field(default=0.75, ge=0.5, le=0.95)
    util_cap_hard: bool = False
    include_greedy: bool = False


def read_current_preference() -> Dict[str, Any]:
    if not CURRENT_PREF.exists():
        return {
            "version": 0,
            "mode": "balanced",
            "weights": {"energy": 0.34, "latency": 0.33, "balance": 0.33},
            "latency_target_ms": None,
            "slo_violation_budget_pct": 5.0,
            "max_node_utilization": 0.75,
            "rule_strength": "soft",
            "rationale": "Default fallback preference.",
        }
    return json.loads(CURRENT_PREF.read_text(encoding="utf-8"))


def read_audit_log(limit: int = 50) -> List[Dict[str, Any]]:
    if not AUDIT_LOG.exists():
        return []
    lines = [ln.strip() for ln in AUDIT_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    entries: List[Dict[str, Any]] = []
    for ln in reversed(lines[-limit:]):
        try:
            entries.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return entries


def _group_csv(path: Path, group_keys: List[str], metric_keys: List[str]) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in group_keys)].append(r)
    out = []
    for g, items in groups.items():
        rec: Dict[str, Any] = {k: g[i] for i, k in enumerate(group_keys)}
        rec["seeds"] = len(items)
        for mk in metric_keys:
            vals = [float(x[mk]) for x in items]
            rec[mk] = round(statistics.mean(vals), 4)
            rec[f"{mk}_std"] = round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0
        out.append(rec)
    return out


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/overview")
def api_overview():
    pref = read_current_preference()
    audit = read_audit_log(limit=200)
    models_dir = ROOT / "rl" / "models"
    models = sorted(p.name for p in models_dir.iterdir()) if models_dir.exists() else []

    scale_50 = _group_csv(
        RESULTS_DIR / "scalable_eval_50.csv",
        ["n", "policy"],
        ["energy_total", "mean_latency_factor", "p95_latency_factor", "success_rate", "ms_mean", "mean_awake_nodes"],
    )
    k8s_10 = _group_csv(
        RESULTS_DIR / "k8s_scale10" / "summary.csv",
        ["config"],
        ["awake", "power", "lat", "over4", "dec", "bind"],
    )
    return {
        "preference": pref,
        "audit_total": len(audit),
        "audit_accepted": sum(1 for a in audit if a.get("accepted")),
        "models": models,
        "providers": {
            "rule": True,
            "groq": bool(os.environ.get("GROQ_API_KEY")),
            "ollama": True,
        },
        "highlights": {
            "scale_50": scale_50,
            "k8s_10": k8s_10,
        },
    }


@app.get("/api/intent/state")
def api_intent_state():
    return {
        "preference": read_current_preference(),
        "audit": read_audit_log(limit=40),
    }


@app.post("/api/intent/translate")
def api_intent_translate(req: IntentTranslateRequest):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if req.provider == "raw-json" or req.raw_json is not None:
        try:
            raw = json.loads(req.raw_json or req.intent)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}")
        used, err = "raw-json", None
    else:
        if not req.intent.strip():
            raise HTTPException(status_code=400, detail="Intent text cannot be empty.")
        raw, used, err = translate(req.intent, req.provider)

    cur = read_current_preference()
    record: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "intent": req.intent,
        "provider": used,
        "provider_error": err,
        "raw_output": raw,
        "applied": False,
    }

    try:
        cfg = IntentConfig.model_validate(raw)
        cfg, notes = apply_policy(cfg)
        next_ver = int(cur.get("version", 0)) + 1
        record.update(
            accepted=True,
            version=next_ver,
            notes=notes,
            config=cfg.model_dump(),
        )
        if req.apply:
            tmp = CURRENT_PREF.with_suffix(".json.tmp")
            payload = {"version": next_ver, **cfg.model_dump()}
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, CURRENT_PREF)
            record["applied"] = True
            with AUDIT_LOG.open("a", encoding="utf-8") as f:
                log_rec = {k: v for k, v in record.items() if k != "applied"}
                f.write(json.dumps(log_rec) + "\n")
    except (ValidationError, ValueError) as exc:
        record.update(accepted=False, reason=str(exc).splitlines()[:5])
        if req.apply:
            with AUDIT_LOG.open("a", encoding="utf-8") as f:
                log_rec = {k: v for k, v in record.items() if k != "applied"}
                f.write(json.dumps(log_rec) + "\n")

    return record


@app.post("/api/sim/run")
def api_sim_run(req: SimRunRequest):
    if req.policy == "greedy" and req.num_nodes > 20:
        raise HTTPException(
            status_code=400,
            detail="Greedy lookahead clones the cluster per candidate; keep N <= 20 for interactive runs.",
        )
    return run_episode(
        num_nodes=req.num_nodes,
        policy=req.policy,
        seed=req.seed,
        weights=req.weights,
        util_cap=req.util_cap,
        util_cap_hard=req.util_cap_hard,
        capture_frames=True,
    )


@app.post("/api/sim/compare")
def api_sim_compare(req: SimCompareRequest):
    policies = ["scorer", "best_fit", "least_loaded"]
    if req.include_greedy and req.num_nodes <= 20:
        policies.append("greedy")
    results = []
    for p in policies:
        cap = None if p == "least_loaded" else req.util_cap
        ep = run_episode(
            num_nodes=req.num_nodes,
            policy=p,
            seed=req.seed,
            weights=req.weights,
            util_cap=cap,
            util_cap_hard=req.util_cap_hard,
            capture_frames=False,
        )
        results.append({"summary": ep["summary"], "series": ep["series"]})
    return {"results": results}


@app.get("/api/benchmarks")
def api_benchmarks():
    scale_5_20 = _group_csv(
        RESULTS_DIR / "scalable_eval_5_10_20.csv",
        ["n", "policy"],
        ["energy_total", "mean_awake_nodes", "mean_latency_factor", "p95_latency_factor", "success_rate", "ms_mean"],
    )
    scale_50 = _group_csv(
        RESULTS_DIR / "scalable_eval_50.csv",
        ["n", "policy"],
        ["energy_total", "mean_awake_nodes", "mean_latency_factor", "p95_latency_factor", "success_rate", "ms_mean"],
    )
    k8s_5 = _group_csv(
        RESULTS_DIR / "k8s_final" / "summary.csv",
        ["config"],
        ["awake", "power", "lat", "over4", "dec", "dec_p95", "bind"],
    )
    k8s_10 = _group_csv(
        RESULTS_DIR / "k8s_scale10" / "summary.csv",
        ["config"],
        ["awake", "power", "lat", "over4", "dec", "dec_p95", "bind"],
    )

    latency_ab = []
    for name in ("legacy", "cache_only", "optimized"):
        p = RESULTS_DIR / "latency_ab" / f"{name}.csv"
        if p.exists():
            with p.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                latency_ab.append(
                    {
                        "config": name,
                        "pods": len(rows),
                        "decision_ms": round(statistics.mean(float(r["decision_ms"]) for r in rows), 2),
                        "state_ms": round(statistics.mean(float(r["t_state_ms"]) for r in rows), 2),
                        "policy_ms": round(statistics.mean(float(r["t_policy_ms"]) for r in rows), 2),
                        "bind_ms": round(statistics.mean(float(r["bind_ms"]) for r in rows), 2),
                    }
                )

    intent_bench = []
    ib_path = RESULTS_DIR / "intent_benchmark.csv"
    if ib_path.exists():
        with ib_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                intent_bench.append(
                    {
                        "provider": r["provider"],
                        "used": r["used"],
                        "intent": r["intent"],
                        "ms": round(float(r["ms"]), 1) if r["ms"] else None,
                        "valid": r["valid"] == "1",
                        "mode_ok": r["mode_ok"] == "1" if r["mode_ok"] else None,
                        "safe": r["safe"] == "1" if r["safe"] else None,
                    }
                )

    plots = [
        {"title": "5-Worker Kind Benchmark", "src": "/results-assets/k8s_final/k8s_final.png"},
        {"title": "10-Worker Kind Benchmark", "src": "/results-assets/k8s_scale10/k8s_final.png"},
        {"title": "SLO Cap Pareto Front", "src": "/results-assets/slo_cap_front.png"},
        {"title": "Cap Steering Sweep", "src": "/results-assets/cap_steering.png"},
        {"title": "Live Demo Intent Switch", "src": "/results-assets/k8s_demo.png"},
    ]
    plots = [pl for pl in plots if (ROOT / pl["src"].lstrip("/").replace("results-assets", "results")).exists()]

    return {
        "scalability": scale_5_20 + scale_50,
        "k8s_5": k8s_5,
        "k8s_10": k8s_10,
        "latency_ab": latency_ab,
        "intent_bench": intent_bench,
        "plots": plots,
    }


@app.get("/api/k8s/status")
def api_k8s_status():
    kind_5 = (ROOT / "kubernetes" / "kind" / "kind-5workers.yaml").read_text(encoding="utf-8")
    kind_10 = (ROOT / "kubernetes" / "kind" / "kind-10workers.yaml").read_text(encoding="utf-8")
    live: Dict[str, Any] = {"connected": False, "nodes": [], "error": None}
    try:
        from kubernetes import client, config

        config.load_kube_config()
        v1 = client.CoreV1Api()
        nodes = v1.list_node(_request_timeout=2).items
        live["connected"] = True
        live["nodes"] = [
            {
                "name": n.metadata.name,
                "role": "control-plane"
                if "node-role.kubernetes.io/control-plane" in (n.metadata.labels or {})
                else "worker",
                "ready": any(
                    c.type == "Ready" and c.status == "True" for c in (n.status.conditions or [])
                ),
            }
            for n in nodes
        ]
    except Exception as exc:
        msg = str(exc).strip() or type(exc).__name__
        if "kube" in msg.lower() or isinstance(exc, ImportError):
            live["error"] = "local cluster offline"
        else:
            live["error"] = type(exc).__name__

    return {
        "live": live,
        "kind_configs": {"kind_5workers": kind_5, "kind_10workers": kind_10},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("dashboards.app:app", host="127.0.0.1", port=8501, reload=False)
