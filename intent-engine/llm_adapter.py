"""Translate natural-language intent into a raw JSON dict.

Providers: groq (API), ollama (local), rule (offline keyword baseline).
The output is UNTRUSTED until validated by schema.py.
"""
import json
import os
import re

import requests

SYSTEM_PROMPT = """You translate a Kubernetes operator's scheduling intent into JSON.
Output ONLY one JSON object with exactly these keys:
- "mode": "energy_priority" | "latency_priority" | "balanced" | "custom"
- "weights": {"energy": number, "latency": number, "balance": number}, each 0..1, sum 1
- "latency_target_ms": number or null (only if a latency target is stated)
- "slo_violation_budget_pct": number 0..50 (e.g. "95% under 200 ms" -> 5; default 5)
- "max_node_utilization": number 0.5..0.95 or null (only if asked to avoid overloaded/hot nodes)
- "rule_strength": "hard" if the operator says never/must/always, else "soft"
- "rationale": one short sentence
Never select or name specific nodes. Never add other keys."""

FEW_SHOT = [
    ("Save as much power as possible overnight.",
     {"mode": "energy_priority",
      "weights": {"energy": 0.8, "latency": 0.1, "balance": 0.1},
      "latency_target_ms": None, "slo_violation_budget_pct": 10,
      "max_node_utilization": None, "rule_strength": "soft",
      "rationale": "Operator prioritizes energy saving at night."}),
    ("Peak hours: keep 99% of checkout requests under 150 ms and never "
     "let a node go above 80% CPU.",
     {"mode": "latency_priority",
      "weights": {"energy": 0.1, "latency": 0.75, "balance": 0.15},
      "latency_target_ms": 150, "slo_violation_budget_pct": 1,
      "max_node_utilization": 0.8, "rule_strength": "hard",
      "rationale": "Strict latency SLO with a hard utilization cap."}),
]

ENERGY_WORDS = ["energy", "power", "electricity", "save", "green", "night",
                "overnight", "cost", "consolidat", "pack", "carbon"]
LATENCY_WORDS = ["latency", "fast", "response", "performance", "peak",
                 "slow", "responsive", "p95", "p99", "checkout", "user"]
BALANCE_WORDS = ["balance", "even", "spread", "fair", "uniform"]
OVERLOAD_WORDS = ["overload", "hot node", "headroom", "not exceed",
                  "above", "cap"]


def _messages(intent):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in FEW_SHOT:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": json.dumps(a)})
    msgs.append({"role": "user", "content": intent})
    return msgs


def call_groq(intent):
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set")
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": os.environ.get("GROQ_MODEL",
                                      "llama-3.1-8b-instant"),
              "messages": _messages(intent), "temperature": 0,
              "response_format": {"type": "json_object"}},
        timeout=30)
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])


def call_ollama(intent):
    r = requests.post(
        os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat",
        json={"model": os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
              "messages": _messages(intent), "format": "json",
              "stream": False, "options": {"temperature": 0}},
        timeout=120)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def rule_based(intent):
    t = intent.lower()
    ce = sum(w in t for w in ENERGY_WORDS)
    cl = sum(w in t for w in LATENCY_WORDS)
    cb = sum(w in t for w in BALANCE_WORDS)
    e, l, b = 0.1 + ce, 0.1 + cl, 0.1 + 0.5 * cb
    s = e + l + b
    e, l, b = e / s, l / s, b / s
    top = max(e, l, b)
    mode = ("balanced" if top < 0.45 else
            "energy_priority" if top == e else
            "latency_priority" if top == l else "custom")

    ms = re.search(r"(\d+(?:\.\d+)?)\s*ms", t)
    pct = re.search(r"(\d{2}(?:\.\d+)?)\s*%\s*(?:of\s+)?(?:\w+\s+)?"
                    r"(?:requests|of requests)", t)
    util = re.search(r"(\d{2})\s*%\s*(?:cpu|util|utili[sz]ation|load)", t)

    max_util = None
    if util:
        max_util = min(max(int(util.group(1)) / 100, 0.5), 0.95)
    elif any(w in t for w in OVERLOAD_WORDS):
        max_util = 0.85

    return {
        "mode": mode,
        "weights": {"energy": round(e, 3), "latency": round(l, 3),
                    "balance": round(b, 3)},
        "latency_target_ms": float(ms.group(1)) if ms else None,
        "slo_violation_budget_pct":
            round(100 - float(pct.group(1)), 2) if pct else 5.0,
        "max_node_utilization": max_util,
        "rule_strength": "hard" if re.search(r"\b(never|must|always)\b", t)
        else "soft",
        "rationale": "Keyword-based translation (offline baseline).",
    }


def translate(intent, provider="rule"):
    """Returns (raw_dict, provider_used, error_or_None)."""
    if provider == "rule":
        return rule_based(intent), "rule", None
    try:
        fn = call_groq if provider == "groq" else call_ollama
        return fn(intent), provider, None
    except Exception as exc:   # fall back, but record why
        return rule_based(intent), "rule(fallback)", repr(exc)