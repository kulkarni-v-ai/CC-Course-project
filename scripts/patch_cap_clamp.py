"""Guardrail: the LLM may tighten the cap but never loosen it beyond the
mode default (0.75 = SLO-derived; 0.60 for latency). PPO policy only.
Backs up the scheduler and aborts unless the anchor matches exactly once."""
import re
import shutil
import sys

P = "kubernetes/scheduler-plugin/intentsched_scheduler.py"
src = open(P).read()
if '"clamped"' in src:
    sys.exit("Already patched - nothing to do.")

pat = re.compile(
    r'( *)if self\.policy == "ppo" and pref\["cap"\] is None:\n'
    r'\s*pref = dict\(pref\)\n'
    r'\s*pref\["cap"\] = mode_default_cap\(pref\)\n'
    r'\s*pref\["cap_src"\] = "mode-default"\n')
m = pat.findall(src)
if len(m) != 1:
    sys.exit(f"ABORT: expected block found {len(m)} times")

def repl(mo):
    i = mo.group(1)
    return (f'{i}if self.policy == "ppo":\n'
            f'{i}    pref = dict(pref)\n'
            f'{i}    default_cap = mode_default_cap(pref)\n'
            f'{i}    if pref["cap"] is None:\n'
            f'{i}        pref["cap"], pref["cap_src"] = default_cap, "mode-default"\n'
            f'{i}    elif pref["cap"] > default_cap + EPS:\n'
            f'{i}        print(f"[guardrail] intent cap {{pref[\'cap\']}} > "\n'
            f'{i}              f"{{default_cap}} for {{pref[\'mode\']}} -> clamped")\n'
            f'{i}        pref["cap"], pref["cap_src"] = default_cap, "clamped"\n')

src = pat.sub(repl, src)
shutil.copy(P, P + ".bak_before_clamp")
open(P, "w").write(src)
print("Patched OK. Backup:", P + ".bak_before_clamp")