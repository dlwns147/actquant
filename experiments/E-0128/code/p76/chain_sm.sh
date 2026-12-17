cd /SSD/actquant_rloop/E-0128
until grep -q '"E-0128-p76-sm_j0", "event": "end"' jobs_gs15.jsonl; do sleep 15; done
export CUDA_VISIBLE_DEVICES=1
for j in 6 12 18; do bash code76/p76f.sh c24 heads sm$j p76/tags/sm_$j.txt > logs/p76_sm_j$j.log 2>&1; done
bash code76/p76f.sh c24 heads smnp p76/tags/sm_nopfx.txt nopfx > logs/p76_sm_nopfx.log 2>&1
bash code76/p76f.sh c24 plans smref F32=x=0 > logs/p76_sm_ref.log 2>&1
echo '{"run_id": "E-0128-p76-smoke_chain", "event": "end"}' >> jobs_gs15.jsonl
