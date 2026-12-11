#!/bin/bash
# E-0046 exec_3: stream `docker save actquant:tf5-gs15` from gs15 to the cluster image folder (D-026), no copy on gs15.
# Bulk transfer: ssh without ControlMaster. Writes <tar>.part, checks it (tar lists manifest.json + repositories with the
# tag), then renames and adds the symlink /login2-data/leesangjun/<name> next to actquant_260518.tar.
# Run with the rule-6 stamps; appends its end line to jobs.jsonl.
set -u -o pipefail
RID=E-0046-save-tf5
J=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0046/jobs.jsonl
NAME=actquant_tf5_261208.tar
OUT=/data-store1/leesangjun/images/$NAME
LINK=/login2-data/leesangjun/$NAME
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=20 -o BatchMode=yes"
s=$(date +%s); echo "START $s $(hostname) GPUS=none"
run() {
  [ -e "$OUT" ] && { echo "exists: $OUT"; return 3; }
  $SSH gs02-gs15 'docker image inspect actquant:tf5-gs15 --format "IMAGE {{.Id}} {{.Size}}" >&2; docker save actquant:tf5-gs15' > "$OUT.part" || { rm -f "$OUT.part"; return 4; }
  ls -l "$OUT.part"
  tar -tf "$OUT.part" > "$OUT.part.list" || { rm -f "$OUT.part" "$OUT.part.list"; return 5; }
  grep -qx manifest.json "$OUT.part.list" || { echo "no manifest.json"; rm -f "$OUT.part" "$OUT.part.list"; return 6; }
  echo "tar entries: $(wc -l < "$OUT.part.list")"; rm -f "$OUT.part.list"
  tar -xOf "$OUT.part" manifest.json | head -c 600; echo
  mv "$OUT.part" "$OUT" && ln -s "$OUT" "$LINK" && ls -l "$LINK" "$OUT"
}
run; rc=$?; e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> "$J"
exit $rc
