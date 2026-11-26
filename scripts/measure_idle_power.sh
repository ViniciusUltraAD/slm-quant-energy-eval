#!/usr/bin/env bash
set -euo pipefail

RAPL_ENERGY="/sys/class/powercap/intel-rapl:0/energy_uj"
DURATION="${1:-120}"

if [[ ! -r "$RAPL_ENERGY" ]]; then
    echo "Error: Cannot read RAPL interface at $RAPL_ENERGY" >&2
    echo "Hint: Run 'sudo chmod -R a+r /sys/class/powercap/intel-rapl' to grant read permissions." >&2
    exit 1
fi

echo "=========================================================="
echo "Measuring baseline idle power via Intel RAPL (Package 0)"
echo "Target duration: ${DURATION}s"
echo "Keep the system idle and avoid launching background tasks."
echo "=========================================================="

E_START=$(cat "$RAPL_ENERGY")
T_START=$(date +%s.%N)

sleep "$DURATION"

E_END=$(cat "$RAPL_ENERGY")
T_END=$(date +%s.%N)

DELTA_J=$(awk "BEGIN {print ($E_END - $E_START) / 1000000}")
DELTA_T=$(awk "BEGIN {print $T_END - $T_START}")
P_IDLE=$(awk "BEGIN {print $DELTA_J / $DELTA_T}")

echo ""
echo "---------------- Baseline Results ----------------"
printf "Elapsed Wall Time : %10.4f s\n" "$DELTA_T"
printf "Energy Consumed   : %10.4f J\n" "$DELTA_J"
printf "Mean Idle Power   : %10.4f W\n" "$P_IDLE"
echo "--------------------------------------------------"
echo "Use this Mean Idle Power ($P_IDLE W) as P_idle to compute"
echo "dynamic inference energy in post-processing:"
echo "E_dynamic = E_measured - ($P_IDLE * Delta_t)"