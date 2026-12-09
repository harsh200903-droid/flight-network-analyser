#!/bin/bash
# Downloads BTS on-time data, 4 files at a time. Safe to rerun: skips files already downloaded.
cd "$(dirname "$0")/.."
mkdir -p data/raw/bts
fetch() {
  name="$1"
  f="data/raw/bts/${name}.zip"
  if [ -f "$f" ]; then echo "have $name"; return; fi
  if curl -fsL -o "$f.part" "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_${name}.zip"; then
    mv "$f.part" "$f"; echo "done $name"
  else
    rm -f "$f.part"; echo "FAILED $name"
  fi
}
export -f fetch
for y in 2023 2024; do for m in $(seq 1 12); do echo "${y}_${m}"; done; done | xargs -P 4 -I{} bash -c 'fetch {}'
echo "ALL FINISHED"
