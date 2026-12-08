"""Open the drawer on the REAL Gen3 Lite with the scripted (hand-written) opener -- no learned policy.

The scripted agent (drawer_deploy/agents.py, ScriptedAgent) uses the camera's handle estimate:
approach to 6 cm in front of the handle -> line up -> slide the open fingers over the bar -> close ->
pull along the drawer axis to 15 cm (+2 cm) -> let go -> back away 4 cm.
It runs through the same deploy loop, safety monitor and pre-flight checks as scripts/real/run_real.py.

Needs the same setup as the policy (docs/IN_PERSON_RUNBOOK.md steps 1-8): arm at the start pose
(python -m sim2real.mirror goto rl_start), camera calibrated, closed drawer recorded.

    python scripts/real/run_scripted.py                               # approach only, 30 % speed (start here)
    python scripts/real/run_scripted.py --stage grasp --speed-scale 0.5
    python scripts/real/run_scripted.py --stage full --speed-scale 0.5
    python scripts/real/run_scripted.py --stage full --attempts 3     # full speed

Every option of run_real.py works here too (--ip, -u/-p, --deploy-set, --vision-set, --attempts, --yes).

Rehearsal (2026-11-19, simulated arm + simulated camera): 10/10 with the drawer as trained; with the drawer
rotated 8-12 deg it is slower and sometimes runs out of time or nears a joint limit, so place the drawer square
to the robot.  It takes ~8-12 s per opening (the policy ~5 s), so the time limit here is 30 s instead of 20 s.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_real  # noqa: E402

DEFAULTS = {"--stage": "approach", "--speed-scale": "0.3"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--agent" in argv:
        sys.exit("run_scripted.py always uses the scripted agent; use run_real.py for a policy")
    for k, v in DEFAULTS.items():
        if k not in argv:
            argv += [k, v]
    # the scripted opener is slower than the policy: give an attempt 30 s (the user's --deploy-set values win)
    if "--deploy-set" in argv:
        i = argv.index("--deploy-set")
        argv.insert(i + 1, "safety.max_duration_s=30")
    else:
        argv += ["--deploy-set", "safety.max_duration_s=30"]
    run_real.main(["--agent", "scripted"] + argv)


if __name__ == "__main__":
    main()
