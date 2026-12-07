#!/bin/bash
# 전력 상한이 무엇을 기준으로 걸리는지: 지속 부하 (순전파 M=64, 128) 를 돌리는 동안 드라이버 값들을 50 ms 마다 기록 (읽기만 함).
# 출력: bench/out/power_telemetry.csv → tools/power_telemetry.py 로 요약
. "$(dirname "$0")/../tools/env.sh"
cd "$SOLO_ROOT"
F=power.draw.instant,power.draw.average,enforced.power.limit,clocks.sm,clocks.mem,temperature.gpu,temperature.memory,temperature.gpu.tlimit,fan.speed,utilization.gpu,utilization.memory,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.board_limit,clocks_event_reasons.reliability,clocks_event_reasons_counters.sw_power_cap,clocks_event_reasons_counters.sw_thermal_slowdown,clocks_event_reasons_counters.hw_thermal_slowdown,clocks_event_reasons_counters.hw_power_brake_slowdown
nvidia-smi --query-gpu=timestamp,$F --format=csv -lms 50 > bench/out/power_telemetry.csv 2>&1 &
SMI=$!
sleep 2
"$PY" bench/bench_forward.py --ms ${1:-64,128} --sec ${2:-12} 2>&1 | grep "M="
sleep 2
kill $SMI 2>/dev/null
wc -l bench/out/power_telemetry.csv
