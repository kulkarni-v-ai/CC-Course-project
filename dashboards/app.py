"""IntentSched Cloud Monitoring Console — FastAPI backend.

Run from the repository root:
  python -m uvicorn dashboards.app:app --host 127.0.0.1 --port 8501
or:
  python dashboards/app.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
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
from dashboards.sim_core import (  # noqa: E402
    LiveMonitorSession,
    inspect_decision,
    run_episode,
)

STATE_DIR = INTENT_DIR / "state"
CURRENT_PREF = STATE_DIR / "current_preference.json"
AUDIT_LOG = STATE_DIR / "audit_log.jsonl"
RESULTS_DIR = ROOT / "results"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="IntentSched Cloud Console", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if RESULTS_DIR.exists():
    app.mount("/results-assets", StaticFiles(directory=str(RESULTS_DIR)), name="results_assets")

MONITOR_SESSION = LiveMonitorSession(CURRENT_PREF, num_nodes=10, policy="scorer", seed=1000)
# Warm up with 25 initial placements so the monitoring charts have immediate live telemetry
MONITOR_SESSION.step_k(25)


class IntentTranslateRequest(BaseModel):
    intent: str = ""
    provider: str = Field(default="rule", pattern="^(rule|groq|ollama|raw-json)$")
    raw_json: Optional[str] = None
    apply: bool = False


class MonitorStepRequest(BaseModel):
    steps: int = Field(default=1, ge=1, le=20)


class MonitorResetRequest(BaseModel):
    num_nodes: int = Field(default=10, ge=5, le=20)
    policy: str = Field(default="scorer", pattern="^(scorer|best_fit|least_loaded)$")
    seed: int = Field(default=1000, ge=0, le=999999)
    warmup: int = Field(default=15, ge=0, le=60)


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


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: List[ChatMessage] = Field(default_factory=list)
    auto_apply: bool = True
    monitor_kpis: Optional[Dict[str, Any]] = None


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


def _validate_and_optionally_apply(
    intent_text: str,
    raw: Dict[str, Any],
    provider_used: str,
    provider_error: Optional[str],
    apply: bool,
) -> Dict[str, Any]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    cur = read_current_preference()
    record: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "intent": intent_text,
        "provider": provider_used,
        "provider_error": provider_error,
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
        if apply:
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
        if apply:
            with AUDIT_LOG.open("a", encoding="utf-8") as f:
                log_rec = {k: v for k, v in record.items() if k != "applied"}
                f.write(json.dumps(log_rec) + "\n")
    return record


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
            "groq_model": os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
            "ollama": True,
        },
        "highlights": {
            "scale_50": scale_50,
            "k8s_10": k8s_10,
        },
    }


# ---------- Live Monitoring & Replay Endpoints ----------
@app.get("/api/monitor/state")
def api_monitor_state():
    return MONITOR_SESSION.state_payload()


@app.post("/api/monitor/step")
def api_monitor_step(req: MonitorStepRequest):
    return MONITOR_SESSION.step_k(req.steps)


@app.post("/api/monitor/reset")
def api_monitor_reset(req: MonitorResetRequest):
    MONITOR_SESSION.reset(num_nodes=req.num_nodes, policy=req.policy, seed=req.seed)
    if req.warmup > 0:
        return MONITOR_SESSION.step_k(min(req.warmup, 20))
    return MONITOR_SESSION.state_payload()


@app.get("/api/monitor/inspect")
def api_monitor_inspect():
    return inspect_decision(MONITOR_SESSION.sim, MONITOR_SESSION.policy)


@app.get("/api/monitor/replay/{dataset}")
def api_monitor_replay(dataset: str):
    mapping = {
        "k8s_demo": RESULTS_DIR / "k8s_demo.csv",
        "k8s_scale10": RESULTS_DIR / "k8s_scale10" / "scorer_energy_s1000.csv",
        "k8s_final": RESULTS_DIR / "k8s_final" / "ppo_energy_s1000.csv",
    }
    path = mapping.get(dataset)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail=f"Replay dataset '{dataset}' not found.")

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise HTTPException(status_code=404, detail="Empty dataset.")

    cpu_cols = sorted([k for k in rows[0] if k.startswith("cpu_")], key=lambda x: int(x.split("_")[1]))
    events = []
    for i, r in enumerate(rows, start=1):
        cpus = [round(float(r[c]), 3) for c in cpu_cols]
        m = re.search(r"(\d+)$", r["node"])
        node_idx = int(m.group(1)) if m else 0
        events.append(
            {
                "seq": i,
                "timestamp": r["timestamp"],
                "pod": r["pod"],
                "node": r["node"],
                "node_idx": node_idx,
                "policy": r["policy"],
                "pref_version": int(float(r["pref_version"])),
                "pref_mode": r["pref_mode"],
                "cap": float(r["cap"]) if r["cap"] else None,
                "cap_relaxed": int(float(r["cap_relaxed"])),
                "decision_ms": round(float(r["decision_ms"]), 3),
                "bind_ms": round(float(r["bind_ms"]), 2),
                "t_pref_ms": round(float(r["t_pref_ms"]), 3),
                "t_state_ms": round(float(r["t_state_ms"]), 3),
                "t_policy_ms": round(float(r["t_policy_ms"]), 3),
                "awake_nodes": int(float(r["awake_nodes"])),
                "modelled_power": round(float(r["modelled_power"]), 4),
                "latency_factor": round(float(r["latency_factor"]), 3),
                "cpus": cpus,
            }
        )
    return {
        "dataset": dataset,
        "num_nodes": len(cpu_cols),
        "total_events": len(events),
        "events": events,
    }


# ---------- Intent Engine Endpoints ----------
@app.get("/api/intent/state")
def api_intent_state():
    return {
        "preference": read_current_preference(),
        "audit": read_audit_log(limit=40),
    }


@app.post("/api/intent/translate")
def api_intent_translate(req: IntentTranslateRequest):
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

    return _validate_and_optionally_apply(req.intent, raw, used, err, req.apply)


# ---------- Groq AI Cloud Copilot Endpoint ----------
CHAT_SYSTEM_PROMPT = """You are the IntentSched AI Cloud Operations Copilot embedded inside the IntentSched Cloud Monitoring Console.

Your role:
1. Explain clearly how IntentSched works (decoupled slow-loop intent engine + fast-loop out-of-cluster Kubernetes scheduler, Pydantic schema guardrails, M/M/1 slowdown proxy L = 1/(1 - rho), soft/hard utilization cap mask, and the 12-feature size-independent NodeScorer MLP trained via behavior cloning on 5-30 nodes and evaluated up to 50 nodes and 10-worker Kind clusters).
2. Analyze the live cluster monitoring state and active preference weights provided to you, citing exact numbers from context (never invent metrics).
3. Detect when the user is issuing an operational scheduling policy directive (e.g., save energy, night shift, flash sale, latency SLO, cap utilization at X%, balance load, or even an unsafe request trying to pin a pod to a specific node like worker2).

Respond with ONLY a valid JSON object having exactly two keys:
{
  "kind": "intent_command" | "question",
  "reply": "Concise, helpful markdown response explaining the answer or confirming the policy action/guardrail."
}

Guidelines:
- Set "kind" to "intent_command" ONLY if the user is instructing the scheduler to change/set/test a scheduling mode, weights, latency target, or node utilization cap, OR explicitly testing a node-pinning instruction.
- Set "kind" to "question" for explanations, monitoring analysis, comparisons, or troubleshooting.
- Always remind users when relevant that energy and latency metrics in the simulator and Kind logs are model-based proxies, not physical wattages or end-to-end app latencies."""


def _looks_like_intent_command(text: str) -> bool:
    t = text.lower()
    if re.search(r"\b(switch|set|change|enable|prioriti[sz]e|cap|limit|save power|save energy|flash sale|night shift|balance load|keep \d+%|under \d+\s*ms|pin|schedule .* on worker)\b", t):
        return True
    return False


def _call_groq_chat(messages: List[Dict[str, str]]) -> tuple[Optional[Dict[str, Any]], str, Optional[str]]:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None, "local-fallback", "GROQ_API_KEY not configured"
    primary_model = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
    for model in dict.fromkeys([primary_model, "llama-3.1-8b-instant"]):
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": 1024,
                    "response_format": {"type": "json_object"},
                },
                timeout=25,
            )
            r.raise_for_status()
            content = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if not content:
                continue
            parsed = json.loads(content)
            if "reply" in parsed:
                return parsed, model, None
        except Exception as exc:
            last_err = repr(exc)
            continue
    return None, "local-fallback", locals().get("last_err", "Empty Groq response")


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    pref = read_current_preference()
    live_state = MONITOR_SESSION.state_payload()
    kpis = req.monitor_kpis or live_state["kpis"]

    context_blob = json.dumps(
        {
            "active_preference": pref,
            "live_monitor_kpis": kpis,
            "cluster_nodes": live_state["num_nodes"],
            "policy": live_state["policy"],
            "verified_benchmarks": {
                "sim_50_nodes": {
                    "scorer": {"energy": 39982, "lat": 2.673, "decision_ms": 0.165},
                    "greedy": {"energy": 39854, "lat": 2.657, "decision_ms": 196.86},
                    "best_fit": {"energy": 38641, "lat": 3.401, "decision_ms": 0.021},
                    "least_loaded": {"energy": 72057, "lat": 1.518, "decision_ms": 0.013},
                },
                "kind_10_workers": {
                    "scorer_energy": {"awake": 4.73, "power": 3.984, "lat": 2.380, "over4_pct": 0.0},
                    "scorer_latency": {"awake": 7.82, "power": 5.874, "lat": 1.526, "over4_pct": 0.0},
                    "least_loaded": {"awake": 9.81, "power": 7.095, "lat": 1.491, "over4_pct": 0.0},
                },
            },
        }
    )

    msgs: List[Dict[str, str]] = [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        {"role": "system", "content": f"Current live cluster & benchmark context:\n{context_blob}"},
    ]
    for m in req.history[-6:]:
        msgs.append({"role": m.role, "content": m.content})
    msgs.append({"role": "user", "content": req.message})

    llm_out, model_used, chat_err = _call_groq_chat(msgs)
    if llm_out is None:
        kind = "intent_command" if _looks_like_intent_command(req.message) else "question"
        reply = (
            f"Active policy is **{pref['mode']}** (`v{pref['version']}`, weights "
            f"`E={pref['weights']['energy']}, L={pref['weights']['latency']}, B={pref['weights']['balance']}`, "
            f"cap `{pref.get('max_node_utilization')}`). Live monitor shows **{kpis.get('awake_nodes', '--')}/{live_state['num_nodes']}** "
            f"awake nodes, modeled power **{kpis.get('current_power', '--')}**, and mean latency factor **{kpis.get('mean_latency_factor', '--')}x**."
        )
    else:
        kind = llm_out.get("kind", "question")
        reply = llm_out.get("reply", "")

    intent_preview = None
    if kind == "intent_command":
        # Check if user explicitly asks to pin a specific node (demonstrates schema rejection)
        node_pin = re.search(r"\b(worker-?\d+|node-?\d+)\b", req.message.lower())
        if node_pin and any(w in req.message.lower() for w in ("pin", "schedule", "put", "place", "on ")):
            bad_raw = {
                "mode": "balanced",
                "weights": {"energy": 0.34, "latency": 0.33, "balance": 0.33},
                "node": node_pin.group(1),
            }
            intent_preview = _validate_and_optionally_apply(
                req.message, bad_raw, "groq-guardrail", None, apply=req.auto_apply
            )
            reply = (
                f"Blocked by schema guardrails (`extra=\"forbid\"`): operators and LLMs cannot pin Pods to specific nodes "
                f"like `{node_pin.group(1)}`. Only bounded preference weights and utilization caps are permitted."
            )
        else:
            raw, used, err = translate(req.message, "groq")
            intent_preview = _validate_and_optionally_apply(
                req.message, raw, used, err, apply=req.auto_apply
            )
            if intent_preview["accepted"]:
                cfg = intent_preview["config"]
                action_word = "Applied" if intent_preview["applied"] else "Validated (ready to apply)"
                if not reply:
                    reply = (
                        f"{action_word} policy **v{intent_preview['version']}** (`{cfg['mode']}`): "
                        f"weights `E={cfg['weights']['energy']}, L={cfg['weights']['latency']}, B={cfg['weights']['balance']}`, "
                        f"cap `{cfg['max_node_utilization']}` (`{cfg['rule_strength']}`)."
                    )

    return {
        "reply": reply,
        "kind": kind,
        "model_used": model_used,
        "chat_error": chat_err,
        "intent_preview": intent_preview,
        "preference": read_current_preference(),
    }


# ---------- Simulator Lab Endpoints ----------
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


# ---------- Benchmarks & K8s Status Endpoints ----------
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
