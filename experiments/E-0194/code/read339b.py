"""read339b.py = read339.py + the choice of the part by what a REPAIR gives back with the other code present (p173 point 2; written 12-31 15:0x before any row of step 339 was read; the lever test EE - C8 is unchanged). (host): step 339, starting codes in ONE engine; rule frozen in plan.md (first open decision, round i25), written before output. Window a text = lines all of EE, E8, Z4, C8 (this program, 34 slots) wrote; beside it the older rows (C8 at 100 slots = duplicate with other batch arithmetic, U = vLLM twice)"""
import json,os,numpy as np,tokenizers,mk318c as S,grade269 as G,brk304 as B
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;I=[S.gen(i) for i in range(NI)];M=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,E={},{}
q=lambda d,z=(2.5,97.5):np.percentile(M@d/NI,z);ci=lambda d:f'{d.mean():+.2f} [{q(d)[0]:.2f}, {q(d)[1]:.2f}]'
for a,f in(('EE','q179kvEF'),('E8','q179kvE8'),('Z4','q179kvZF'),('C8','q179kvC8'),('C8b','q179ku8G'),('G','q179kd1G'),('U1','ucd318'),('U2','ucd318s2')):
    if not os.path.exists(G.D+f'E-0194/b/{f}.jsonl'): print(a,'not on file');continue
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl')) if int(r['rid'].split('_')[1])<900};assert len(o)==NI;Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'][:10881])) for i in range(NI)]);E[a]=np.array([max(np.flatnonzero(Y[a][i,:,3]==0),default=-1)+1 for i in range(NI)]);R=Y[a][:,:,4]>0;print(a,'right of 720 %.1f'%(100*R.mean()),'quarters',[round(float(100*R[:,s:s+180].mean()),1) for s in range(0,720,180)],'last line %d'%E[a].mean(),'form breaks',B.breaks(f))
def on(A): e=np.min([E[a] for a in A],0);return {a:np.array([100*(Y[a][i,:e[i],4]>0).mean() if e[i] else 0. for i in range(NI)]) for a in A},{a:np.array([100*(Y[a][i,:e[i],:4]>0).any(-1).mean() if e[i] else 0. for i in range(NI)]) for a in A},e.mean()
R,F,w=on(('EE','E8','Z4','C8'));print('window %d lines; right %%'%w,{a:round(float(v.mean()),1) for a,v in R.items()},'fresh errors %',{a:round(float(v.mean()),2) for a,v in F.items()})
for n,a,b in(('starting codes EE - C8','EE','C8'),('state code alone EE - E8','EE','E8'),('KV code alone EE - Z4','EE','Z4'),('state given back Z4 - C8','Z4','C8'),('KV given back E8 - C8','E8','C8')): print(n,ci(R[a]-R[b]),'| fresh errors',ci(F[a]-F[b]))
print('interaction',ci(R['EE']-R['E8']-R['Z4']+R['C8']))
for a,b in(('C8','C8b'),('EE','U1'),('EE','U2'),('U1','U2'),('EE','G'),('C8','G')):
    if a in Y and b in Y: r,f,w=on((a,b));print(f'pair {a} - {b}: lines both wrote ({w:.0f})',ci(r[a]-r[b]),'| fresh errors',ci(f[a]-f[b]))
d=R['EE']-R['C8'];s,k=(R['EE']-R['E8']).mean(),(R['EE']-R['Z4']).mean()
print('FROZEN:','LEVER, by '+' and '.join(n for n,v in(('state',s),('KV',k)) if v>=d.mean()/2) if d.mean()>=1.9 and q(d)[0]>0 else 'NO LEVER (upper end < 1.9)' if q(d)[1]<1.9 else 'OPEN: 100 more texts once')

g={'state (Z4 - C8)':R['Z4']-R['C8'],'KV (E8 - C8)':R['E8']-R['C8']};w=[n for n,v in g.items() if v.mean()>=d.mean()/2 and q(v)[0]>0]
print('REPAIR rule (p173, replaces the choice of the part, read only if LEVER):','work on '+' and '.join(w) if w else 'neither repair alone gives back half: joint damage of the two codes first')
