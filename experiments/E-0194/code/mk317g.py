"""mk317g.py [--dry] (host; step 317 f, prepared before 317 e is read): q179kc1G = q179t69GL (step 305 b: G on 100 counter texts, .50, on file) under a name mk317e.py f takes; same rows, prompts, seeds, caps, tables: a SOURCE for the maker, never run. Then: mk317e.py f q179kc1G --legal -> q179kc1Q (Q), and with pair_priceC / swap only if read317e.py's rule takes them"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';t=json.dumps(json.load(open(P+'q179t69GL.json')));n=t.count('79t69GL');t=t.replace('79t69GL','79kc1G');d=json.loads(t)
print(len(d['rows']),'rows, names changed',n,d['rows'][0]['rid'],d['rows'][0]['meta']['arm'],d['driver'],d['rows'][0]['meta']['by'])
if '--dry' not in sys.argv: json.dump(d,open(P+'q179kc1G.json','x'))
