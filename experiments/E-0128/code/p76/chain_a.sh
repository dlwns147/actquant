cd /SSD/actquant_rloop/E-0128
u=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ $u -lt 100 ] || exit 1
export CUDA_VISIBLE_DEVICES=1 P76_KVTOK=700000
echo "{\"run_id\": \"E-0128-p76-chk\", \"event\": \"started\", \"t\": $(date +%s), \"gpu\": 1}" >> jobs_gs15.jsonl
bash code76/p76f.sh c48 teach > logs/p76_teach_c48.log 2>&1 && \
bash code76/p76f.sh c48 plans chk H7=p69/conv/plan_H7.pt=6998368 DB7=p52/conv/plan_DB7.pt=6998368 HG7=p69/conv/plan_HG7.pt=6998368 > logs/p76_chk_c48.log 2>&1
echo "{\"run_id\": \"E-0128-p76-chk\", \"event\": \"end\", \"rc\": $?, \"t\": $(date +%s)}" >> jobs_gs15.jsonl
