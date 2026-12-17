cd /SSD/actquant_rloop/E-0128
export CUDA_VISIBLE_DEVICES=1
echo "{\"run_id\": \"E-0128-p76-chk24\", \"event\": \"started\", \"t\": $(date +%s), \"gpu\": 1}" >> jobs_gs15.jsonl
bash code76/p76f.sh c24 plans chk H7=p69/conv/plan_H7.pt=6998368 DB7=p52/conv/plan_DB7.pt=6998368 HG7=p69/conv/plan_HG7.pt=6998368 > logs/p76_chk_c24.log 2>&1
echo "{\"run_id\": \"E-0128-p76-chk24\", \"event\": \"end\", \"rc\": $?, \"t\": $(date +%s)}" >> jobs_gs15.jsonl
