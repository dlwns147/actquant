cat >> /SSD/actquant_rloop/E-0128/p12/accjobs.txt <<'XX'
JG82|M|/SSD/actquant_rloop/E-0128/p30/kv_JG82.json JG82 /SSD/actquant_rloop/E-0128/p30/plan_JG82.pt 10217568|0,1
JG82r|M|/SSD/actquant_rloop/E-0128/p30/kv_JG82.json JG82 /SSD/actquant_rloop/E-0128/p30/plan_JG82.pt 10217568|2,3
JG93|M|/SSD/actquant_rloop/E-0128/p30/kv_JG93.json JG93 /SSD/actquant_rloop/E-0128/p30/plan_JG93.pt 10866784|0,1
JG93r|M|/SSD/actquant_rloop/E-0128/p30/kv_JG93.json JG93 /SSD/actquant_rloop/E-0128/p30/plan_JG93.pt 10866784|2,3
DG93|J|K3 DG93 /SSD/actquant_rloop/E-0128/p30/plan_DG93.pt 19984480 -|0,1
DG93r|J|K3 DG93 /SSD/actquant_rloop/E-0128/p30/plan_DG93.pt 19984480 -|2,3
XX
U=$(nvidia-smi -i 5 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$U" -lt 100 ] || { echo busy $U; exit 3; }
nohup bash /SSD/actquant_rloop/E-0128/p12/p12acc.sh 5 JG82 JG82r JG93 JG93r DG93 DG93r > /SSD/actquant_rloop/E-0128/p30/chain.log 2>&1 &
