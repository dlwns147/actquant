"""pool202.py (host, p202): the .50 cells of pool409.py again, THE METHOD's answers counted only if they end inside each PM-KVQ form's own memory limit (reach361.py's limit: spec meta.pmk.nb, offset measured on its full rows). Same task weights, paired item bootstrap, 98.75 %. Post hoc, descriptive"""
src=open('pool409.py').read();exec(src[:src.index("for cap in('50','60'):")].replace("for s in('kp','kq','w4')}","for s in('kp',)}"))
SPD='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
def lims(names):
    h={}
    for n in names:
        for x in json.load(open(SPD+n+'.json'))['rows']: p=len(x['prompt_ids']);h.setdefault(p,set()).add(min(p+x['n_end'],128*x['meta']['pmk']['nb']+127)-p)
    assert all(len(v)==1 for v in h.values());return {p:next(iter(v)) for p,v in h.items()}
def cut(a):
    P,Bt,lost={},{},{}
    for c in 'ruv':
        O=R(f'_q179{c}50Og');Z=R(f'_q179{c}50{a}');g=lims([f'q179{c}50{a}{s}' for s in '01']);d={x['n']-g[x['p']] for x in Z.values() if x['full']};assert len(d)<=1,d;d=d.pop() if d else 0
        z=R(f'_q179{c}50Oz');J=sorted({i[:-2] for i in z});ok={k:x['right']*(x['n']<=g[x['p']]+d) for k,x in O.items()};lost[c]=int(sum(x['right'] for x in O.values())-sum(ok.values()))
        for t in('math','zebra'):
            j=[q for q in J if z[q+'#1']['task']==t];v=100*np.array([np.mean([ok[q+s] for s in('#1','#2')]) for q in j]);b=bx.setdefault((c,t),rg.integers(len(j),size=(20000,len(j))));P.setdefault(t,[]).append(v.mean());Bt.setdefault(t,[]).append(v[b].mean(1))
    S={q['id']:q['value']>0 for q in json.load(open(B+'kor409_kp.score.json'))};v=K['kp']['Og'];r=forms('kp','4')[KF[a]];I=sorted({k[0] for k in v});G={}
    for t in '468':
        n=f'q179kp{t}{r}';g=lims([n]);SPj={(x['meta']['item'],x['meta']['draw']):g[len(x['prompt_ids'])] for x in json.load(open(SPD+n+'.json'))['rows']};w={k:x for k,x in K['kp'][KF[a]].items() if x[0]==t};dd={len(w[k][1])-SPj[k] for k in w if not w[k][2] and len(w[k][1])<w[k][3]};assert len(dd)<=1,dd;dd=dd.pop() if dd else 0
        for k,l in SPj.items(): G[k]=l+dd
    full=sum(v[k][2] and S[f'Og#{k[0]}#{k[1]}'] for k in v);o={k:v[k][2] and S[f'Og#{k[0]}#{k[1]}'] and len(v[k][1])<=G[k] for k in v};lost['KOR']=int(full-sum(o.values()));k=100*np.array([np.mean([o[i,q] for q in(0,1)]) for i in I])
    return np.array([np.mean(P['math']),np.mean(P['zebra']),k.mean()]),np.stack([np.mean(Bt['math'],0),np.mean(Bt['zebra'],0),k[ix].mean(1)],1),lost
rg=globals()['g'];m,mb=arm('50','Og')
for a in 'NAHI':
    p,b=arm('50',a);q,qb,l=cut(a);print(f'{NAME[a]:16} {p.mean():.1f} | method {m.mean():.1f}, inside its limit {q.mean():.1f} (maths {q[0]:.1f} puzzles {q[1]:.1f} KOR {q[2]:.1f} against {p[0]:.1f} {p[1]:.1f} {p[2]:.1f}) | inside '+f(q.mean()-p.mean(),qb.mean(1)-b.mean(1),.625)+' + by longer reach '+f(m.mean()-q.mean(),mb.mean(1)-qb.mean(1),.625)+f' | right answers lost by the limit {l}')
