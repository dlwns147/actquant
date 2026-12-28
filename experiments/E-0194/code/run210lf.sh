#!/bin/bash
# run210l.sh s210l (gs14b.sh; about 0.5 h): constants of the write correction at 3 bit under the dither, by arm X's own recipe (run194m.sh, law39.py const: same 16 texts x 3 rows x 2,048 tokens, all heads at 3 bit, a = 0): law without constants -> pass 1 -> pass 2, one engine run each -> E-0191/out/coef/U3dz_cmp.npz (mk210.py const). A pass on file is not run again
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0194/code; W=$A/E-0194/law; O=$A/E-0194/b/s210l.jsonl; cd $A/E-0191; [ "${E170_DM:-}" = 1 ] && [ "$1" = s210l ] || exit 2; mkdir -p $W logs; : > logs/s210l.log
export E190_LAM=32 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C:$X/E-0190/code:$X/E-0191/code:${PYTHONPATH:-} TRITON_CACHE_DIR=/tmp/triton_210 E168_PLAN=$A/E-0194/U3d.pt E93_MF=48
{ [ -f $E168_PLAN ] || python3 $C/law39.py plan U3d 3; } && python3 -c "
import torch,json;a,b=(torch.load('$A/E-0194/'+n+'.pt',weights_only=False,map_location='cpu')['plan'] for n in('U3','U3d'));assert all(torch.equal(torch.as_tensor(x),torch.as_tensor(y)) for k in a for x,y in zip(a[k],b[k]));J=json.load(open('$A/E-0194/b/sp209.json'));J['plan']='U3d';json.dump(J,open('/tmp/sp210.json','w'));print('plan U3d = U3;',len(J['rows']),'rows')" || exit 3
for z in "ZERO U3d" "U3dp1 U3dp1" "U3du U3du"; do set -- $z
 [ $1 = U3dp1 ] && { python3 $C/law39.py const U3d 1 || exit 4; }; [ $1 = U3du ] && { python3 $C/law39.py const U3d 2 || exit 4; }
 [ -s $W/$2.jsonl.gain.npz ] || E191_CMP=$1 python -u $C/law210f.py --spec /tmp/sp210.json --out $W/$2.jsonl > logs/law_$2.log 2>&1 || { tail -n 15 logs/law_$2.log | cut -c1-500; exit 1; }
 grep "law210\|brn11\|cmp191\]" logs/law_$2.log | cut -c1-300; cp $W/$2.jsonl.gain.npz $O.$2.gain.npz; echo "$2 ok"; done 2>&1 | tee -a logs/s210l.log; [ ${PIPESTATUS[0]} = 0 ] || exit 1
python3 $C/mk210.py const 2>&1 | tee -a logs/s210l.log; [ ${PIPESTATUS[0]} = 0 ] && cp $A/E-0191/out/coef/U3dz_cmp.npz $O.U3dz_cmp.npz
