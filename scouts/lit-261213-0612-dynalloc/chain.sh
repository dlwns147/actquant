#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh
cxs /login2-data/leesangjun/SJ/actquant/rloop/scouts/lit-261213-0612-dynalloc /login2-data/leesangjun/SJ/actquant/rloop/scouts/lit-261213-0612-dynalloc/reader.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/lit-261213-0612-dynalloc/reader.jsonl || exit 1
python3 scripts/literature.py add /login2-data/leesangjun/SJ/actquant/rloop/scouts/lit-261213-0612-dynalloc/reader.md
B=scouts/$(date +%y%m%d-%H%M)-dynalloc; mkdir -p $B
cat > $B/areas.md <<'A'
# Areas (user 12-13 06:0x: "state 나 KV 캐시의 동적 할당 같은 거를 어떻게 고려해야 하는지 ... 최신, 최선 연구 찾아서 gap, hypothesis")
- D1 dynamic (time-varying) KV precision / eviction during generation under a per-sequence or pooled memory budget (PM-KVQ and successors).
- D2 run-time recurrent-state precision / tiering / compression changes on hybrids (StateTier, SinkState, LeapQuant, GGA+PW), and which direction of switching is possible (fp32 -> compressed is possible; compressed -> fp32 cannot restore lost precision).
- D3 joint KV + state memory management in hybrid serving with continuous batching (pooled memory, preemption) — what accounting a deployment needs.
Observations to explain: E-0108 by memory budget (process/observations.md 12-13): the best cell is K2S5 at <= 50-80 MB, K3S5 at 60-150 MB, fp32-state cells above ~150 MB, with the switch budget depending on output length.
A
cp process/observations.md $B/observations.md
bash scripts/scout_batch.sh $B "kv cache; recurrent state; progressive; dynamic; eviction; serving"
python3 scripts/candidates.py $B
echo "chain done $B"
