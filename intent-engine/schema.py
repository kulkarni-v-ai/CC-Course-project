"""Validated scheduling-intent schema and policy bounds."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

MIN_W, MAX_W = 0.05, 0.90     # bounded steering: no objective fully ignored


class Weights(BaseModel):
    model_config = ConfigDict(extra="forbid")
    energy: float = Field(ge=0, le=1)
    latency: float = Field(ge=0, le=1)
    balance: float = Field(ge=0, le=1)


class IntentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")   # rejects e.g. "node": "w2"
    mode: Literal["energy_priority", "latency_priority", "balanced",
                  "custom"]
    weights: Weights
    latency_target_ms: Optional[float] = Field(default=None, ge=10,
                                               le=5000)
    slo_violation_budget_pct: float = Field(default=5.0, ge=0, le=50)
    max_node_utilization: Optional[float] = Field(default=None, ge=0.5,
                                                  le=0.95)
    rule_strength: Literal["hard", "soft"] = "soft"
    rationale: str = Field(default="", max_length=500)


def apply_policy(cfg: IntentConfig):
    """Normalize and bound weights; reject mode/weight contradictions."""
    notes = []
    w = [cfg.weights.energy, cfg.weights.latency, cfg.weights.balance]
    total = sum(w)
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    w = [x / total for x in w]

    clipped = [min(max(x, MIN_W), MAX_W) for x in w]
    if any(abs(a - b) > 1e-9 for a, b in zip(w, clipped)):
        notes.append(f"weights clipped to [{MIN_W}, {MAX_W}]")
    s = sum(clipped)
    w = [x / s for x in clipped]

    names = ["energy", "latency", "balance"]
    dominant = names[w.index(max(w))]
    expected = {"energy_priority": "energy",
                "latency_priority": "latency"}.get(cfg.mode)
    if expected and dominant != expected:
        raise ValueError(f"mode '{cfg.mode}' contradicts weights "
                         f"(dominant objective is '{dominant}')")

    if cfg.latency_target_ms is not None and w[1] < 0.15:
        notes.append("latency target given but latency weight < 0.15; "
                     "raised to 0.15")
        w[1] = 0.15
        rest = w[0] + w[2]
        w[0], w[2] = (w[0] / rest * 0.85, w[2] / rest * 0.85)

    cfg.weights = Weights(energy=round(w[0], 4), latency=round(w[1], 4),
                          balance=round(w[2], 4))
    return cfg, notes