cd /SSD/actquant_rloop/E-0111/analysis
python - <<'P'
import json; json.dump({"LS": True, "LSP_pm": True}, open('ruler_ok.json','w'))
P
python ../code/analysis111.py --units per_unit_final.jsonl --cov ../items/cov111.json --out analysis111_final.json --ruler ruler_ok.json --seeds 0,1,2 --B 10000 > analysis111_final.txt 2>&1
tail -150 analysis111_final.txt
