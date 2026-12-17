#!/bin/bash
# Runs the sam_slam online SLAM node (IROS 2025 methods 1-3) on a synthetic algae-farm side-scan
# survey and compares dead reckoning / online / final trajectories with ground truth.
# Usage: run_demo.bash [methods...]   (default: 1 2 3)
# Env:   SSS_DEMO_OUTPUT (default: new temp dir), SSS_DEMO_SEED (0), SSS_DEMO_RTF (real-time factor, 1.0)
set -eo pipefail
source /opt/ros/noetic/setup.bash
source /catkin_ws/devel/setup.bash
set -u

methods=("$@")
[ ${#methods[@]} -eq 0 ] && methods=(1 2 3)
out="${SSS_DEMO_OUTPUT:-$(mktemp -d)}"
mkdir -p "$out"
summary="$out/summary.csv"
echo "method,status,poses,buoy_det,rope_det,rmse_dr,rmse_online,rmse_final,end_err_dr,end_err_final,mean_update_s" > "$summary"

for m in "${methods[@]}"; do
    echo "[demo] ===== method $m ====="
    mkdir -p "$out/method_$m"
    # roslaunch starts (and stops) its own master for each run
    roslaunch sss_farm_slam_demo demo.launch method:="$m" output_dir:="$out/method_$m" \
        seed:="${SSS_DEMO_SEED:-0}" real_time_factor:="${SSS_DEMO_RTF:-1.0}" 2>&1 \
        | grep --line-buffered -v -e 'TF_REPEATED_DATA' -e 'buffer_core.cpp' || true
done

echo "[demo] ===== summary (position RMSE vs ground truth, metres) ====="
column -s, -t < "$summary"
python3 - "$summary" <<'EOF'
import csv
import sys

rows = {r['method']: r for r in csv.DictReader(open(sys.argv[1]))}
ok = {m: r for m, r in rows.items() if r['status'] == 'OK'}
better = [m for m, r in ok.items() if float(r['rmse_final']) < float(r['rmse_dr'])]
print(f"[demo] {len(ok)}/{len(rows)} methods produced trajectories; "
      f"final RMSE below dead reckoning: {', '.join(better) or 'none'}")
if ok:
    best = min(ok, key=lambda m: float(ok[m]['rmse_final']))
    print(f"[demo] lowest final RMSE: {best} ({float(ok[best]['rmse_final']):.3f} m)")
# Pass: every method ran to its analysis, and the proposed method 2 (if run) beats dead reckoning
passed = len(ok) == len(rows) and ('method_2' not in ok or 'method_2' in better)
print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
sys.exit(0 if passed else 1)
EOF
