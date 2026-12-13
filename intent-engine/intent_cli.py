"""Slow-loop intent engine CLI: intent -> LLM -> validate -> version -> log.

Usage:
  python intent-engine/intent_cli.py --provider rule "Save energy tonight"
  python intent-engine/intent_cli.py --raw-json '{...}'   # test validator
"""
import argparse
import json
import os
from datetime import datetime, timezone

from pydantic import ValidationError

from llm_adapter import translate
from schema import IntentConfig, apply_policy

STATE = os.path.join(os.path.dirname(__file__), "state")
AUDIT = os.path.join(STATE, "audit_log.jsonl")
CURRENT = os.path.join(STATE, "current_preference.json")


def current_version():
    if not os.path.exists(CURRENT):
        return 0
    with open(CURRENT) as f:
        return json.load(f)["version"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("intent", nargs="?", default="")
    ap.add_argument("--provider", choices=["rule", "groq", "ollama"],
                    default="rule")
    ap.add_argument("--raw-json", help="bypass LLM to test the validator")
    args = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)

    if args.raw_json:
        raw, used, err = json.loads(args.raw_json), "raw-json", None
    else:
        raw, used, err = translate(args.intent, args.provider)

    record = {"timestamp": datetime.now(timezone.utc).isoformat(),
              "intent": args.intent, "provider": used,
              "provider_error": err, "raw_output": raw}
    try:
        cfg = IntentConfig.model_validate(raw)
        cfg, notes = apply_policy(cfg)
        version = current_version() + 1
        record.update(accepted=True, version=version, notes=notes,
                      config=cfg.model_dump())
        tmp = CURRENT + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": version, **cfg.model_dump()}, f,
                      indent=2)
        os.replace(tmp, CURRENT)              # atomic update
    except (ValidationError, ValueError) as exc:
        record.update(accepted=False, reason=str(exc).splitlines()[0:3])

    with open(AUDIT, "a") as f:
        f.write(json.dumps(record) + "\n")

    print(json.dumps(record, indent=2))
    print("\nRESULT:", "ACCEPTED v%d" % record["version"]
          if record["accepted"] else "REJECTED (previous preference kept)")


if __name__ == "__main__":
    main()