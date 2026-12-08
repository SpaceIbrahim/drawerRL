#!/usr/bin/env bash
# Demo-day preflight: checks that this is the 2026-12-01 working setup, then records the scene.
# Usage (from anywhere):  bash ~/workspace/drawerRL/scripts/real/demo_check.sh [--no-scene]
# Exit 0 = GO. Anything else prints exactly what is wrong.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$HOME/workspace/drawerRL/.venv"
cd "$ROOT" || exit 1
fail=0
ok()   { printf '  [OK]   %s\n' "$1"; }
bad()  { printf '  [FAIL] %s\n         -> %s\n' "$1" "$2"; fail=1; }

echo "== Demo preflight in $ROOT"

# 1. Right code / configs (the values that made 2026-12-01 work)
[[ "$(basename "$ROOT")" =~ ^(drawerRL|v10_fallback)$ ]] && ok "working copy is $(basename "$ROOT") (v10_fallback code)" \
  || bad "running from $ROOT" "use ~/workspace/drawerRL (or ~/workspace/v10_fallback)"
grep -qE '^\s*torque_limits:\s*\[10, 20, 10, 7, 7, 7\]' configs/deploy.yaml && ok "torque_limits [10, 20, 10, 7, 7, 7]" \
  || bad "configs/deploy.yaml torque_limits" "must be [10, 20, 10, 7, 7, 7] (J2 = 20 Nm)"
grep -qE '^\s*stop_depth_m:\s*0\.006' configs/deploy.yaml && ok "push_guard.stop_depth_m 0.006" \
  || bad "configs/deploy.yaml stop_depth_m" "must be 0.006"
grep -qE '^\s*solver:\s*RAY' configs/vision/calibration.yaml && ok "hand-eye solver RAY" \
  || bad "configs/vision/calibration.yaml solver" "must be RAY"
grep -q 'solve_eye_to_hand_ray' drawer_vision/calibration/hand_eye.py && ok "RAY solver code present" \
  || bad "drawer_vision/calibration/hand_eye.py" "missing solve_eye_to_hand_ray: restore from the demo tag/zip"
grep -qE 'size:\s*0\.0383' configs/vision/markers.yaml && ok "markers.yaml has the 0.9586x tag scale" \
  || bad "configs/vision/markers.yaml" "tag sizes are not 0.0383/0.0767: restore the 2026-12-01 version"
[[ -f runs/sac_v10/best/best_model.zip || -d runs/sac_v10 ]] && ok "policy runs/sac_v10 present" \
  || bad "runs/sac_v10 missing" "restore from backup"

# 2. Environment
if [[ -x "$VENV/bin/python" ]]; then ok "venv $VENV"; PY="$VENV/bin/python"; else bad "no venv at $VENV" "create it or edit VENV in this script"; PY=python3; fi
"$PY" -c "import pyzed.sl" 2>/dev/null && ok "pyzed importable" || bad "pyzed not importable" "ZED SDK python wheel not installed in the venv"
[[ -n "${KINOVA_USERNAME:-}" && -n "${KINOVA_PASSWORD:-}" ]] && ok "KINOVA_USERNAME/PASSWORD set" \
  || bad "Kinova credentials not set" "export KINOVA_USERNAME=... KINOVA_PASSWORD=..."

# 3. Hardware
mhz=$(awk '/MHz/{s+=$4; n++} END{printf "%d", s/n}' /proc/cpuinfo)
[[ $mhz -ge 350 ]] && ok "CPU at ~${mhz} MHz" \
  || bad "CPU stuck at ~${mhz} MHz (firmware throttle)" "use the ASUS barrel charger, not USB-C (or run on battery); ZED drops to ~3 fps otherwise"
lsusb 2>/dev/null | grep -qi '2b03:f780' && ok "ZED 2 on USB" || bad "ZED 2 not on USB" "plug it into a USB 3 port (blue), not a hub"
ping -c1 -W1 192.168.1.10 >/dev/null 2>&1 && ok "robot 192.168.1.10 reachable" \
  || bad "robot 192.168.1.10 not reachable" "laptop on the robot network? wired IP in 192.168.1.x? robot powered on?"

if [[ $fail -ne 0 ]]; then echo "== NO-GO: fix the [FAIL] lines above first."; exit 1; fi
[[ "${1:-}" == "--no-scene" ]] && { echo "== Software/hardware GO (scene not checked)."; exit 0; }

# 4. Scene: arm folded OUT of the camera view, drawer shut, other groups' tags covered
echo; echo "== Recording the closed-drawer reference (arm out of view, drawer shut)"
"$PY" scripts/vision/setup_scene.py || { echo "== NO-GO: setup_scene failed, see docs/DEMO_DAY.md 'If something fails'."; exit 1; }
echo; echo "== GO. Next:"
echo "   $PY -m sim2real.mirror goto rl_start"
echo "   $PY scripts/real/run_real.py --agent runs/sac_v10 --stage full --speed-scale 1.0"
