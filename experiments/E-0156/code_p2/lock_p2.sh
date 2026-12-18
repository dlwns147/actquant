cd /SSD/actquant_rloop/E-0156; source /SSD/actquant_rloop/E-0128/code125/env128a.sh
python - <<'P'
import json,hashlib,time
l1=json.load(open('results/lock_p1.json')); pl=json.load(open('planfiles_p2/planpt156_p2.json'))
d={'experiment':'E-0156 p2','written':time.strftime('%Y-%m-%d %H:%M:%S'),'append_only_to':'results/lock_p1.json (sha256 '+open('results/lock_p1.json.sha256').read().split()[0]+', not edited)',
 'items':l1['items'],'seeds':[0,1,2,3],'kv':l1['kv'],'cap':l1['cap'],'point_bytes':6998368,'arms':{k:dict(v,queue_arm=k+'7') for k,v in pl.items()},
 'arm_roles':{'P52DB7':'Eq.8 DP menu {2,3,4,6,8}, E-0128 p52 / E-0138 plan A','EQ8M4':'Eq.8 DP menu {2,4,6,8}','ASTEP':'adaptation: DP over STEP price','APACE':'adaptation: DP over PACE retained-error price'},
 'plan_weights':'STEP impact w of plan_STEP4p32.pt as in p1','fp32_ceiling':'shared with p1 (acc156_*_fp32_*)','not_run':'PACE-4/8 path (step 2) not built at lock time'}
json.dump(d,open('results/lock_p2.json','w'),indent=1)
open('results/lock_p2.json.sha256','w').write(hashlib.sha256(open('results/lock_p2.json','rb').read()).hexdigest()+'\n')
print(open('results/lock_p2.json.sha256').read())
P
sed -i 's/grep .\"event\": \"end\". jobs.jsonl/grep "E-0156-acc156_" jobs.jsonl | grep "\\"event\\": \\"end\\""/' code_p2/w2.sh
