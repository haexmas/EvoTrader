#!/usr/bin/env bash
set -euo pipefail

sensor=${THERMAL_SENSOR:-/sys/class/hwmon/hwmon6/temp1_input}
ac_path=${AC_ONLINE_PATH:-/sys/class/power_supply/AC/online}
core=${CPU_CORE:-16}
nice -n 19 taskset -c "$core" "$@" &
job=$!
while kill -0 "$job" 2>/dev/null; do
    temp=0
    ac=1
    [[ -r "$sensor" ]] && temp=$(<"$sensor")
    [[ -r "$ac_path" ]] && ac=$(<"$ac_path")
    if (( temp >= 85000 || ! ac )); then
        kill -STOP "$job" || break
        while (( temp > 78000 || ! ac )); do
            sleep 5
            [[ -r "$sensor" ]] && temp=$(<"$sensor")
            [[ -r "$ac_path" ]] && ac=$(<"$ac_path")
        done
        kill -CONT "$job" || break
    fi
    sleep 1
done
set +e
wait "$job"
status=$?
set -e
exit "$status"
