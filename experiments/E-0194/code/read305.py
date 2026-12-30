"""read305.py = read179a.py + fill rows (driver joint300: ledger by verify300.py; their cap is 3,840 B lower, the counters they are charged for). Made for step 305, before any output. read179a.py (container aqrl_e187, CPU; from the host: gr179a.sh): end rule, grading and the FROZEN READING of step 179 (plan.md). Written before any score of these arms was seen
  end RATIO CLASS [ARMS]     RATIO 60 | 50 | 70, CLASS a N4 | b N8 | c N16, ARMS default R,P,G,U; also Q, N, M (PM-KVQ on a plain 8-bit state; on R's 8-bit state), Z (R without added forgetting, --arms R,Z,P). Texts that stopped by themselves inside the thinking: the stop token becomes </think> and the model writes on, under the arm's own memory rule -> spec e179<class><ratio><arm> (both seeds), run by run179w.sh; none = nothing to run
  grade RATIO CLASS [ARMS]   bytes and widths against the formula at every token (mk179.py | verify179.py), prompts, seeds, limits against the spec, then score169.py -> results/pu_q179.. (N16 pu24_: maths scored with its own limit 24,576, score169.py passes 16,384). Prints no score
  read RATIO [CLASS] [--lead R] [--arms R,P,G,U]   refuses until every part, end-rule run and grade of EVERY arm (and class) is whole. RATIO alone = the three lengths pooled = the frozen reading; with a class = that length, told beside, NO word
  At .60, N4 the published uniform cell has two arms: U = KV 2 + state 6 bit (least loss, but it stops up to 128 tokens before the limit), V = KV 2 + state 4 bit (least loss that reaches 5,120; partner p93, set before any score). end, grade take both; read prints both, and the rival of the words is, for N4, the one with more right answers (a tie: U). Picked on the same answers, so it can only favour the rival
  test                       R, P, G of step 164 / 172 / 166 at N4 as stand-ins in a folder of its own: end, grade, read end to end; right answers as on record
RIGHT = graded right AND ended by itself. Cut at the target length, or stopped by full memory = wrong
WORDS (.60, pooled, lead against ALL rivals at once): WIN = 3 points or more over every rival and every lower end above 0 | LOSE = a rival 3 or more ahead and its interval off 0 | TIE = every interval inside +-3 | else OPEN. At .50, .70 the same words are printed as 'not the primary reading'
INTERVALS 95 %, simultaneous over the rivals: 10,000 resamples of the items (both seeds of an item go together, the same items in every arm, each length keeps its 200), width = the 95 % point of the largest |shift| / its standard error over the rivals. All other intervals here (by length, task, other measures) are plain percentile intervals, told only
SAME in all arms: items, seeds, prompts, limits, caps, W4 weights, KV code (Hadamard + KIVI, signs), exact window. DIFFERENT, so no single part of a method gets the credit: which unit goes down and when, the state's widths and its quantiser, the feedback queue
right among ended: two arms end different texts, so the number on the texts BOTH ended stands beside it"""
import os,sys,json,subprocess,collections,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);A='/SSD/actquant_rloop/';ALT=os.environ.get('READ179_DIR');SP,E=(ALT+'/specs/',ALT+'/b/') if ALT else (A+'E-0191/specs/',A+'E-0194/b/');RES=E+'results/'
CL=dict(a=('N4',5120,50),b=('N8',12288,50),c=('N16',24576,25));SIDE=('.info.json','.j107.npz','.w179.npz');STOP=(248046,248044)
NAME=dict(R='R ours',Q='Q ours, path',F='F ours, path + floor',L='L state last',P='PM-KVQ, state 8 bit',G='GGA+PW + KV 2 bit',U='2611.38968',V='2611.38968, V',N='PM-KVQ, plain 8 bit',M='PM-KVQ, 8 bit, law R',Z='Z ours, nothing added',Y='Y ours, path, nothing added',C='PM-KVQ, 8 bit, write correction',D='GGA+PW + KV 2 bit, write correction',S='2611.38968 + PW',X='X ours, all widths open, nothing added',K='K ours, X + forgetting priced from low-bit error',O='O ours, X without the write correction',A='PM-KVQ, GGA+PW @4',H='PM-KVQ, GGA+PW @5',I='PM-KVQ, GGA+PW @6',XW='XW ours, X + 162 heads at 2 bit from the start',J='J ours, X with the 8-bit write correction kept at every width')      # N, M: step 184 (joint184.py), Z: step 185 (joint185.py: R with the original's write law), rows beside; the words' rivals stay P, G, U
def slim(f):
    import mk107;return mk107.slim(f)
def te():
    import mk107;return mk107.TE
parts=lambda r,c,a:[f'q179{c}{r}{a}{k}' for k in '01'];endn=lambda r,c,a:f'e179{c}{r}{a}'
cells=lambda r,c,arms:arms+['V']*(r=='60' and c=='a' and 'U' in arms and 'V' not in arms)
whole=lambda n:all(os.path.exists(E+n+'.jsonl'+s) for s in('',)+SIDE)
spec=lambda n:json.load(open(SP+n+'.json'))
def need(N):
    m=[n for n in N if not os.path.exists(SP+n+'.json') or not whole(n)]
    if m: sys.exit(f'NOT COMPLETE, nothing is read: {m}')
def load(n):
    """rows of one output against its spec; {rid: (spec row, output row, tokens at which memory was full or 0)}"""
    d=spec(n);X={x['rid']:x for x in d['rows']};G={q['rid']:q for q in slim(E+n+'.jsonl')};z=np.load(E+n+'.jsonl.w179.npz');F=dict(zip(z['rids'].tolist(),z['full'].tolist()));assert set(X)==set(G)==set(F) and len(X)==len(d['rows']),(n,'rows');assert int(z['kvsign'])==1 and int(z['win'])==4194304,(n,'signs or window')
    for g,x in X.items():
        q=G[g];h=x['hist'];assert q['seed']==x['seed'] and q['prompt_ids']==x['prompt_ids'] and q['gen'][:len(h)]==h,(n,g,'other text');assert bool(F[g])==(not q['stopped'] and len(q['gen'])<x['n_end']),(n,g,'neither ended, nor at the limit, nor full')
    return {g:(X[g],G[g],F[g]) for g in X}
def both(r,c,a):
    o={}
    for n in parts(r,c,a): v=load(n);assert not set(v)&set(o);o|=v
    assert len(o)==400 and {x['n_end'] for x,_,_ in o.values()}=={CL[c][1]} and all(not x['hist'] for x,_,_ in o.values()),(r,c,a);return o
inside=lambda V:{g for g,(x,q,f) in V.items() if q['stopped'] and te() not in q['gen']}
def end(r,c,a):
    V=both(r,c,a);I=inside(V);o=[]
    for g in V:
        if g in I: x,q,_=V[g];h=list(q['gen']);assert h[-1] in STOP,g;h[-1]=te();o.append(dict(x,rid=g+'e',hist=h,t_b=len(h),meta=dict(x['meta'],len0=min(x['n_end'],len(h)+600))))
    n=endn(r,c,a);f=SP+n+'.json';print(f'{n}: {len(o)} of {len(V)} ended inside the thinking'+('' if o else ', nothing to run'),flush=True)
    if not o: return
    o.sort(key=lambda x:(-x['meta']['len0'],x['rid']));d=spec(parts(r,c,a)[0]);t=json.dumps(dict({k:v for k,v in d.items() if k!='rows'},mf=min(d['mf'],len(o)),rows=o));assert not os.path.exists(f) or open(f).read()==t,(f,'is on file with other content');open(f,'w').write(t)
def ledger(n):
    p=[sys.executable,HERE+'/verify300.py',n,E+n+'.jsonl'] if spec(n)['driver']=='joint300' else [sys.executable,HERE+'/verify179.py',n,E+n+'.jsonl'] if spec(n)['driver'] in ('joint179w','joint187','joint195','joint199','joint202') else [sys.executable,HERE+('/ledger214.py' if spec(n)['driver']=='joint214' else '/mk179.py'),'check',n,E+n+'.jsonl'];q=subprocess.run(p,capture_output=True,text=True,env=dict(os.environ,MK179_SPECS=SP.rstrip('/')))
    if q.returncode: sys.exit(f'{n}: LEDGER FAIL, not graded: {(q.stdout+q.stderr)[-600:]}')
def score(rows,name,task,lim):
    f=RES+f'rows_{name}_{task}.jsonl';o=RES+('pu24_' if lim>16384 else 'pu_')+f'{name}_{task}.jsonl';open(f,'w').writelines(json.dumps(y)+'\n' for y in rows);s=open(A+'E-0169/p3/score169.py').read();k='F.score(r, 16384, tok)';assert s.count(k)==1;s=s.replace(k,f'F.score(r, {max(lim,16384)}, tok)')
    subprocess.run([sys.executable,'-c',s,f,'--task',task,'--out',o],check=True,stdout=subprocess.DEVNULL);y=[json.loads(l) for l in open(o)];assert len(y)==len(rows);return {q['id']:q for q in y}
def grade(r,c,a):
    from transformers import AutoTokenizer
    V=both(r,c,a);I=inside(V);n=endn(r,c,a);Z={}
    if I:
        if not(os.path.exists(SP+n+'.json') and whole(n)): sys.exit(f'{r} {c} {a}: end rule not run ({len(I)} texts): gr179a.sh end {r} {c} {a}, then {"run214w.sh" if a in "AHI" else "run184w.sh" if a in "NM" else "run185w.sh" if a=="Z" else "run179w.sh"} {n}')
        Z={g[:-1]:v for g,v in load(n).items()};assert set(Z)==I,(n,'end rule of other texts')
    for m in parts(r,c,a)+[n]*bool(I): ledger(m)
    T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');W=collections.defaultdict(list);S={}
    for g,(x,q,full) in sorted(V.items()):
        if g in Z:
            t=len(q['gen']);y,q2,full=Z[g];assert q2['gen'][:t-1]==q['gen'][:t-1] and q2['gen'][t-1]==te() and y['meta']['M']==x['meta']['M'],g;q=q2
        m=x['meta'];i=x['group']+'#'+g[-1];assert g[-1] in '12' and i not in S;S[i]=dict(task=m['task'],full=int(full),rule=g in Z,M=m['M'],p=len(x['prompt_ids']),seed=x['seed'],n=len(q['gen']),stopped=bool(q['stopped']))
        W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=f'q179{c}{r}{a}',seed=q['seed'],id=i,idx=m['idx'],gold=m['gold'],gen_ids=q['gen'],hit_cap=not q['stopped'],prompt_len=0,n_tokens=len(q['gen']),n_gen=len(q['gen']),text=T.decode(q['gen'],skip_special_tokens=False)))
    assert set(W)=={'math','zebra'} and len(S)==400
    for t,w in W.items():
        for i,y in score(w,f'q179{c}{r}{a}',t,CL[c][1]).items(): assert y['n_gen']==S[i]['n'] and y['hit_cap']==(not S[i]['stopped']);S[i]['right']=float(y['value']>0 and not y['hit_cap'])
    f=RES+f'side_q179{c}{r}{a}.json';json.dump(dict(rows=S,src=stamp(r,c,a,bool(I))),open(f+'.new','w'));os.replace(f+'.new',f);print(f'graded q179{c}{r}{a}: {len(S)} texts, ledger = the formula at every token, end rule {len(Z)}',flush=True)
def stamp(r,c,a,e): return {n:[os.path.getsize(E+n+'.jsonl'),int(os.path.getmtime(E+n+'.jsonl'))] for n in parts(r,c,a)+[endn(r,c,a)]*e}      # a grade of older outputs is refused
def read(r,cs,arms,lead):
    need([n for c in cs for a in cells(r,c,arms) for n in parts(r,c,a)]);V={};bad=[];name=dict(NAME)
    for c in cs:
        for a in cells(r,c,arms):
            f=RES+f'side_q179{c}{r}{a}.json'
            if not os.path.exists(f): bad.append(f'{c}{a} not graded');continue
            d=json.load(open(f));V[c,a]=d['rows'];d['src']==stamp(r,c,a,any(x['rule'] for x in d['rows'].values())) or bad.append(f'{c}{a} graded from other outputs');len(d['rows'])==400 and all('right' in x for x in d['rows'].values()) or bad.append(f'{c}{a} rows')
    if bad: sys.exit(f'NOT COMPLETE, nothing is read: {bad}')
    I=[];C=[];T=[]
    for c in cs:
        U=V[c,lead];J=sorted({i[:-2] for i in U});assert len(J)==200 and all(set(V[c,a])==set(U)=={i+s for i in J for s in('#1','#2')} for a in cells(r,c,arms));assert all(V[c,a][i][k]==U[i][k] or k=='M' and abs(V[c,a][i][k]-U[i][k])==3840 for a in cells(r,c,arms) for i in U for k in('task','M','p','seed')),'caps, prompts or seeds differ';I+=[(c,i) for i in J];C+=[c]*200;T+=[U[i+'#1']['task'] for i in J]
    pick=''
    if 'a' in cs and len(cells(r,'a',arms))>len(arms):
        J=sorted({i[:-2] for i in V['a','U']});n={a:sum(x['right'] for x in V['a',a].values()) for a in 'UV'};b='V' if n['V']>n['U'] else 'U';w=np.random.default_rng(179).integers(0,200,(10000,200));bits=dict(U='6',V='4')
        for a in 'UV':
            v=V['a',a].values();d=np.array([50*sum(V['a',lead][i+s]['right']-V['a',a][i+s]['right'] for s in('#1','#2')) for i in J]);q=d[w].mean(1);g=lambda t:100*np.mean([x['right'] for x in v if t in('',x['task'])]);pick+=f"  N4, 2611.38968 {a} = KV 2 + state {bits[a]} bit: right {g(''):.1f} (maths {g('math'):.1f}, puzzles {g('zebra'):.1f}), not ended {100*np.mean([not x['stopped'] for x in v]):.1f}, full memory {100*np.mean([x['full']>0 for x in v]):.1f}, mean tokens {np.mean([x['n'] for x in v]):.0f}; {lead} - {a} {d.mean():+.1f} [{np.percentile(q,2.5):.1f}, {np.percentile(q,97.5):.1f}]\n"
        pick+=f'  the rival for N4 is {b} = state {bits[b]} bit, the one with more right answers ({n["U"]:.0f} against {n["V"]:.0f} of 400)';V['a','U']=V['a',b];name['U']=f'2611.38968 (N4: {b})'
    C,T=np.array(C),np.array(T);N=len(I);rng=np.random.default_rng(179);W=np.concatenate([200*k+rng.integers(0,200,(10000,200)) for k in range(len(cs))],1)
    F=dict(right=lambda x:100*x['right'],open=lambda x:100.*(not x['stopped']),full=lambda x:100.*(x['full']>0),tokens=lambda x:float(x['n']));D={(a,k):np.array([[f(V[c,a][i+s]) for s in('#1','#2')] for c,i in I]) for a in arms for k,f in F.items()};m=lambda a,k:D[a,k].mean(1)
    def ci(d,s=None):
        s=np.ones(N,bool) if s is None else s;w=s[W];b=(np.where(s,d,0)[W]).sum(1)/np.maximum(w.sum(1),1);return f'{d[s].mean():+.1f} [{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}]'
    G=[('maths',T=='math'),('puzzles',T=='zebra')]+([(CL[c][0],C==c) for c in cs] if len(cs)>1 else [])
    print(f"STEP 179, cap .{r} of the memory with nothing lowered, {' + '.join(CL[c][0] for c in cs)}, {N} items x 2 seeds");pick and print(pick)
    for a in arms:
        R,O,L=(D[a,k] for k in('right','open','full'));e=O==0;print(f"{name.get(a,a):22} right {R.mean():.1f} | not ended {O.mean():.1f} (full memory {L.mean():.1f}, at the target length {(O-L).mean():.1f}) | right among ended {R[e].mean() if e.any() else float('nan'):.1f} of {int(e.sum())} | mean tokens {D[a,'tokens'].mean():.0f} | "+' | '.join(f"{n} {R[s].mean():.1f} (not ended {O[s].mean():.1f})" for n,s in G)+f" | seeds {R[:,0].mean():.1f} / {R[:,1].mean():.1f} | end rule {sum(V[c,a][i+s]['rule'] for c,i in I for s in('#1','#2'))}")
    Rv=[a for a in arms if a!=lead];d=np.stack([m(lead,'right')-m(a,'right') for a in Rv]);p=d.mean(1);b=np.stack([x[W].mean(1) for x in d]);se=b.std(1);ok=se>0;q=np.percentile((abs(b-p[:,None])[ok]/se[ok,None]).max(0),95) if ok.any() else 0;lo,hi=p-q*se,p+q*se
    for j,a in enumerate(Rv):
        x,y=D[lead,'open']==0,D[a,'open']==0;k=x&y;h=D[lead,'right'],D[a,'right']
        print(f"{lead} - {name.get(a,a):20} right {p[j]:+.1f} [{lo[j]:.1f}, {hi[j]:.1f}] simultaneous | not ended {ci(m(lead,'open')-m(a,'open'))} | full {ci(m(lead,'full')-m(a,'full'))} | tokens {ci(m(lead,'tokens')-m(a,'tokens'))} | "+' | '.join(f'{n} {ci(d[j],s)}' for n,s in G)+f" | texts both ended {int(k.sum())}: right {h[0][k].mean() if k.any() else float('nan'):.1f} against {h[1][k].mean() if k.any() else float('nan'):.1f} | right in one arm only {int((h[0]>h[1]).sum())} / {int((h[0]<h[1]).sum())}")
    w=word(p,lo,hi);print('one length or a pair of arms: told beside, no word' if len(cs)<3 else f"{'FROZEN READING (.60, pooled)' if r=='60' and arms==list('RPGU') else 'same words, NOT the primary reading'}: {w}");return p,lo,hi,{a:D[a,'right'].mean() for a in arms}
def word(p,lo,hi): return 'WIN' if (p>=3).all() and (lo>0).all() else 'LOSE' if ((p<=-3)&(hi<0)).any() else 'TIE' if (lo>-3).all() and (hi<3).all() else 'OPEN'
def test():
    """child of READ179_DIR: stand-in outputs with real old texts (N4). Padding of cut texts to the new end of memory is synthetic; three finished texts of R lose their </think> and get it back from a made end-rule output"""
    import mk179 as K,shutil;assert ALT and 'read179' in ALT;OLD=dict(R='d64aR',P='d72aP8',G='d66aSG',U='d66aU8',V='d40aP');O=A+'E-0194/b/';[os.makedirs(d,exist_ok=True) for d in(SP,RES)];TE=te()
    v=lambda *a:np.array(a,float);assert [word(*x) for x in((v(4,3),v(1,.1),v(7,6)),(v(4,-3.5),v(1,-6),v(7,-.5)),(v(1,-1),v(-2.9,-2.5),v(2.9,1)),(v(4,2.9),v(1,1),v(7,5)),(v(4,-4),v(1,-9),v(7,1)))]==['WIN','LOSE','TIE','OPEN','OPEN']
    def out(n,rows,gens):
        J=[];P=max(len(x['prompt_ids'])+x['n_end'] for x in rows)+1;led=np.zeros((len(rows),P),np.int64);pw=np.zeros((len(rows),P,8),int);la=[];fl=[]
        with open(E+n+'.jsonl','w') as f:
            for i,(x,(g,st)) in enumerate(zip(rows,gens)):
                p=len(x['prompt_ids']);w=K.walk(x,p+x['n_end']);top=max(w);g=list(g)
                if not st: g=(g+[g[-2]]*x['n_end'])[:min(x['n_end'],top-p+1)]
                elif p+len(g)-1>top: g,st=g[:top-p+1],False
                l=p+len(g)-1;la.append(l);fl.append(0 if st or len(g)==x['n_end'] else l)
                for t in range(p+1,l+1): led[i,t]=w[t][0];k=w[t][1] or [];pw[i,t,:len(k)]=k
                f.write(json.dumps(dict(rid=x['rid'],group=x['group'],prompt_ids=x['prompt_ids'],seed=x['seed'],n_end=x['n_end'],gen=g))[:-1]+', "st": [], "stopped": '+json.dumps(st)+', "meta": {}}\n')
        ids=[x['rid'] for x in rows];np.savez(E+n+'.jsonl.j107.npz',rids=ids,last=la,ledger=led,pw=pw);np.savez(E+n+'.jsonl.w179.npz',rids=ids,full=fl,win=4194304,kvsign=1);open(E+n+'.jsonl.info.json','w').write('{}')
    import glob;keep={}
    for a,o in OLD.items():
        H={};[H.update({(q['group'],q['seed']):(q['gen'],q['stopped']) for q in slim(f)}) for f in sorted(glob.glob(O+o+'_[0-9][0-9].jsonl'))];ne=0;s=0
        for n in parts('60','a',a):
            shutil.copy(A+'E-0191/specs/'+n+'.json',SP);X=spec(n)['rows'];g=[]
            for x in X:
                y,st=H[x['group'],x['seed']]
                if a=='R' and st and ne<3 and TE in y[:-1]: t=y.index(TE);keep[x['rid']]=(y,st);y=y[:t]+[STOP[0]];ne+=1
                g.append((y,st));s+=1
            if a=='U' and n[-1]=='1': continue      # left out first: the reader must refuse
            out(n,X,g)
        if a=='U': last=(n,X,g)
    ok=lambda *z:subprocess.run([sys.executable,os.path.abspath(__file__),*z],capture_output=True,text=True)
    q=ok('read','60','a');assert q.returncode and 'q179a60U1' in q.stderr and 'right' not in q.stdout,q;print('a missing part ->',q.stderr.strip()[:120]);out(*last)
    q=ok('read','60','a');assert q.returncode and 'not graded' in q.stderr;q=ok('grade','60','a','R');assert q.returncode and 'end rule not run (3' in q.stderr,q;print('no end rule ->',q.stderr.strip()[:120])
    q=ok('end','60','a');assert not q.returncode,q.stderr[-800:];print(q.stdout.strip())
    for a in OLD:      # texts of the old arms that ended inside the thinking: their old end-rule text if on file, else an answer that says nothing
        n=endn('60','a',a)
        if os.path.exists(SP+n+'.json'): X=spec(n)['rows'];z=O+f'e35_{OLD[a]}.jsonl';old={(q['group'],q['seed']):(q['gen'],q['stopped']) for q in slim(z)} if os.path.exists(z) else {};out(n,X,[keep.get(x['rid'][:-1]) or old.get((x['group'],x['seed'])) or (x['hist']+[STOP[0]],True) for x in X])
    q=ok('grade','60','a');assert not q.returncode,(q.stdout+q.stderr)[-1500:];print(q.stdout.strip());q=ok('read','60');assert q.returncode and 'q179b60R0' in q.stderr
    p,lo,hi,r=read('60','a',list('RPGU'),'R');print({a:round(float(v),2) for a,v in r.items()})
    rec={a:100*sum(y['value']>0 and not y['hit_cap'] for t in('math','zebra') for y in map(json.loads,open(O+f'results/pu_{OLD[a]}_{t}.jsonl')))/400 for a in 'RPGV'};print('on record',rec);assert all(abs(r[a]-rec[b])<1e-9 for a,b in('RR','PP','UV')) and r['G']<=rec['G'],'not the numbers on record'
    f=E+'q179a60P0.jsonl';os.utime(f,(1,1));q=ok('read','60','a');assert q.returncode and 'other outputs' in q.stderr;print('read179a TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];opt=lambda k,d:(lambda i:[v.pop(i),v.pop(i)][1])(v.index(k)) if k in v else d
    if v==['test']: test();sys.exit()
    lead,arms=opt('--lead','R'),opt('--arms','R,P,G,U').split(',')
    if len(v)<2 or v[1] not in('60','50','70','80') or v[0] not in('end','grade','read') or v[2:3] and v[2] not in CL or v[0]!='read' and len(v)<3: sys.exit(__doc__)
    if v[0]=='read': assert lead in arms;read(v[1],v[2] if v[2:] else 'abc',arms,lead)
    else:
        arms=v[3].split(',') if v[3:] else cells(v[1],v[2],arms);need([n for a in arms for n in parts(v[1],v[2],a)])
        for a in arms: globals()[v[0]](v[1],v[2],a)
