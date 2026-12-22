set -e; cd /SSD/actquant_rloop/E-0189; python code/mkplan189.py; python code/mkspecs189.py; bash code/run189.sh n-G7_smoke n-G7M3_smoke n-DPM4_smoke n-DB7_smoke n-F3_smoke q-G7M3_smoke
python - <<'PY'
import json
g={}
for a in ('n-G7','n-G7M3','n-DPM4','n-DB7','n-F3','q-G7M3'):
    R=[json.loads(l) for l in open(f'out/{a}_smoke.jsonl')]; i=json.load(open(f'out/{a}_smoke.jsonl.info.json')); g[a]=[r['gen'] for r in R]; print(a,i['plan'],i['graph'],[len(r['gen']) for r in R],round(i['peak_gib'],1),i['steps'])
print('n vs q G7M3 differ', g['n-G7M3']!=g['q-G7M3'], '| n arms all equal', all(g[a]==g['n-G7'] for a in g))
PY
