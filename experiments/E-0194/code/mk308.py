"""mk308.py (host): STEP 308 (round i16, 12-30 19:4x; Codex and Gemini apart, joined by the lead): is the exchange rate between STATE and KV wrong for content the text reads back from its own far output, once the state is written by FILL?
 on the 100 counter texts of step 305 b (720 lines, cap .50, paired with GL = q179t69GL, on file, 48.7 % right); the same solver, menu, codec, cap, reach and state prices; only the KV prices are multiplied:
 q179kx1G  K units x 4 (V as it is)      q179kx2G  all 64 KV units x 4      q179kx3G  all 64 KV units x .25
 A DIAGNOSIS of the score, not candidate methods: a multiplier set by hand is never the method
FROZEN before any output (grade308.py). Right = whole line of 720, paired by text, three arms: 98.3 % intervals
 WRONG RATE   an arm - G >= +2.0 with the interval above 0: then a label-free price that gives that shift is derived (first candidate: Gemini's weight of a token by its attention to far KV) and tested on NEW texts against G, X and the settled rivals
 RATE RIGHT   every arm's upper end < +2.0: no common state / KV rate improves content; no more rates. OPEN otherwise, told so
 beside       new recall errors and right lines among lines both write (history removed as far as free text allows); texts that leave the form; if an arm moves these with the interval off 0 but not the lines, Codex's replay with ONE history for all arms is run before any price is built
Earlier, under X's write rule and 420 lines (step 273): x .25 / 4 / 8 gave 62.2 / 60.4 / 58.3 against 63.3; K not told from V; state damage was about twice as large then
Forecast (lead): x 4 on K -0.5, on KV -2, x .25 -0.5: RATE RIGHT or open"""
import json,os,numpy as np,mk300f as F,mk304 as A
SP=A.SP;z=dict(np.load('../fill_price.npz'));G=json.load(open(SP+'q179t69GL.json'))
s=np.ones((64,1))
for n,(a,b) in {1:(4,1),2:(4,4),3:(.25,.25)}.items():
    f=f'../fill_price_308{n}.npz';w=s.copy();w[:32]*=a;w[32:]*=b
    if not os.path.exists(f): np.savez(f,st=z['st'],kv=z['kv']*w)
    k,d=F.make('q179t69XM',f'q179kx{n}G','79t69XM',f'79x{n}G',f,'step308')
    assert all(x['prompt_ids']==y['prompt_ids'] and x['seed']==y['seed'] and x['meta']['M']==y['meta']['M'] for x,y in zip(d['rows'],G['rows'])) and len(d['rows'])==len(G['rows'])==100
    print(n,'rows whose table differs from G',sum(x['meta']['tab']!=y['meta']['tab'] for x,y in zip(d['rows'],G['rows'])))
    json.dump(d,open(SP+k+'.json','x'))
