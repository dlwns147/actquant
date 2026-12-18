cd /SSD/actquant_rloop/E-0156; source /SSD/actquant_rloop/E-0128/code125/env128a.sh
python - <<'P'
import json,hashlib,time
sh=lambda f: hashlib.sha256(open(f,'rb').read()).hexdigest()
l1=json.load(open('results/lock_p1.json')); pl=json.load(open('planfiles_p3/planpt156_p3.json'))
arms={'PACE48':dict(plan=None,rule='PACE-4/8 fake quant fqpace.py (StateQuant @71d6db6 pace48 + INT8 k/v buffer, d_P 8, masks results/pace48_masks.json)',masks_sha256=sh('results/pace48_masks.json'),bytes=10125312,bits_per_value=6.4375,bytes_note='paper Eq. 6: 5.65625 payload+side + 0.78125 INT8 buffer = 6.4375 b/value x 12,582,912 values / 8')}
for k,n in (('DP644','DP'),('GGA644','GGA')): arms[k]=dict(plan='/SSD/actquant_rloop/E-0156/planfiles_p3/'+pl[n]['file'],sha256=pl[n]['sha256'],bytes=pl[n]['bytes'],hist=pl[n]['hist'])
code={f:sh(f) for f in ('code_p3/fqpace.py','code_p3/run131p.py','code_p3/p156p3.sh','code_p3/test_pace.py','code_p3/ana156p3.py','code_p3/mkplanpt156c.py','/SSD/actquant_rloop/E-0128/code52/run131.py','/SSD/actquant_rloop/E-0128/code125/score121.py','/SSD/actquant_rloop/E-0132/code/score_p5.py')}
d={'experiment':'E-0156 p3','written':time.strftime('%Y-%m-%d %H:%M:%S'),'append_only_to':'results/lock_p1.json (sha256 '+open('results/lock_p1.json.sha256').read().split()[0]+') and lock_p2.json (sha256 '+open('results/lock_p2.json.sha256').read().split()[0]+'), not edited',
 'items':l1['items'],'seeds':[0,1,2,3],'kv':l1['kv'],'cap':l1['cap'],'point':'6.44 b/value: cap 10,129,244 B for DP / GGA plans (6.44 x 12,582,912 / 8); PACE-4/8 at its own Eq. 6 price 10,125,312 B (below the cap)','arms':arms,
 'plan_weights':'STEP impact w of plan_STEP4p32.pt as in p1 (DP644, GGA644)','fp32_ceiling':'shared with p1 (acc156_*_fp32_*)','queue':'queues/p3_all.txt, OUT=acc156p3, worker code_p3/p156p3.sh',
 'smoke_p3':'accsmoke3: PACE48 2 items per task cap 1,024 rc 0; PACE_CHECK codec vs repository on real states bit-equal; PACE_OFF gen_ids == fp32 arm','code_sha256':code}
json.dump(d,open('results/lock_p3.json','w'),indent=1)
open('results/lock_p3.json.sha256','w').write(hashlib.sha256(open('results/lock_p3.json','rb').read()).hexdigest()+'\n')
print(open('results/lock_p3.json.sha256').read())
P
