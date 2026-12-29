"""grade266.py [ARM=FILE ..] | test (python3 -I, CPU; about a minute, so on gs14: gs14cpu.sh): step 266, LongProc tom_tracking 8K. Default files: ARMS below in D/E-0194/b; an arm without a file is named and left out
RELEASED SCORE   LongProc's own code (tom_tracking_evaluator.py loaded from the release at 673ec4c2; eval_tom_tracking's three lines copied): accuracy (all lines equal), partial (lines before the first wrong one / all)
STEPS            161 required lines a text ('- Step n: ..'). A line is RIGHT if the released normaliser finds it equal to the reference line of the same number; WRONG if written and not equal; MISSING if no line has the number (first line of a number counts)
  new / carried  a wrong line is CARRIED if it follows by the task's rule from the arm's own line before it and the story step, else NEW (told only where the line before can be read)
LAG              from the reference text, so the same number for a step in every arm. j = the last step before i that moved the asked person or object (by rule from the story)
  trace          tokens from the end of trace line j to the start of line i    story  tokens from the end of story line j to the start of line i    source  the same from story line i itself (what line i must read from the input)
  unseen         only steps where the person does not see the object and has a belief: tokens from the end of the last trace line where it was seen
  CARE: every trace line repeats all four values, so the copy a reader needs always stands one line (about 50 tokens) back, whatever the lag. A flat curve over trace lag does not show that old content is kept; source lag is the one far read, and it grows with position
SLOPE            least squares of (wrong in arm - wrong in B) on lag, a 1,000 tokens, over steps written in both; also with the position in the text held; items bootstrap 10,000
Position         reference tokens of the step (bins 1K); first error also in the arm's own tokens (text encoded again)
ENDED            by EOS / limit; LOOPED = at the limit and (a step number written 3 times or the last 300 tokens are periodic)"""
import json,os,re,sys,site,importlib.util,collections
sys.path.append(site.getusersitepackages())      # python3 -I leaves it out
import numpy as np
D=next(d for d in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.isdir(d));R=D+'E-0099/data/longproc_data/repo/';TK=D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json';SP=D+'E-0191/specs/q179t66%s.json'
ARMS=dict(A='ref266_A',B='q179t66B',C='q179t66C',D='q179t66Xd',E='q179t66Xe',F='q179t66F',Z='q179t66Xz')
WHAT=dict(A='state, KV BF16 (vLLM)',B='state 8 nearest, KV 4',C='state 8 nearest, KV 2',D='state 2 (rule of X), KV 4',E='state 2 (rule of X), KV 2',F='state 8 + forgetting (arm M), KV 4',Z='state 8 (rule of X), KV 4')
PAIRS=['BA','CB','DB','EB','FB','FZ','DZ','ED']
_s=importlib.util.spec_from_file_location('tomev',R+'longproc/tom_tracking_evaluator.py');EV=importlib.util.module_from_spec(_s);_s.loader.exec_module(EV)
def released(pred,gold):
    f=lambda t:"\n".join([l for l in t.splitlines() if l.strip().startswith('-')]);return EV.evaluate_tom_trace(f(pred),f(gold))
norm=lambda l:EV._extract_belief_content(l.strip())
LINE=re.compile(r"- Step (\d+): \(.*?\) \{(.+?) location: (.+?); (.+) location: (.+?); .+ sees .+: (True|False); .+'s belief on .+: (.+)\}$")
def fields(l): m=LINE.match(l.strip());return m and (m[3],m[5],m[6]=='True',m[7])
room=lambda c:c.split("'s ")[0]
def rule(prev,line,a,o):
    """the task's rule: (person at, object at, sees, belief) after one story step; prev None = step 0"""
    t=line.split(': ',1)[1].rstrip('.')
    if prev is None:
        A=O=None
        for q in t.split('; '):
            if q.startswith(a+' is in the '): A=q[len(a+' is in the '):]
            if q.startswith('the '+o+' is on the '): O=q[len('the '+o+' is on the '):]
        b='None'
    else:
        A,O,_,b=prev;w=t.split(' ',1)[0]
        if w==a:
            m=re.match(r"\S+ (?:moves to|enters) the ([^,']+?)(?:,|$)",t)
            if m: A=m[1]
            elif ' leaves the room' in t: A='None'
        m=re.search(r"moves the "+re.escape(o)+r" to the (.+)$",t)
        if m: O=m[1]
    s=A==room(O);return A,O,s,O if s else b
def item(x,tok,prompt):
    """reference side of one item: gold lines, rule states, token places, lags"""
    m=re.fullmatch(r'Where does (\S+) believe the (.+) is\?',x['question']);a,o=m[1],m[2];S=x['story'].splitlines();n=len(S);G=[l for l in x['solution'].splitlines() if l.startswith('- Step ')];st=[];p=None
    for l in S: p=rule(p,l,a,o);st.append(p)
    assert len(G)==n and all(fields(g)==s and int(LINE.match(g)[1])==i for i,(g,s) in enumerate(zip(G,st))),'the rule does not give the reference'
    def place(text,L,at=0):
        off=np.array([e[1] for e in tok.encode(text,add_special_tokens=False).offsets]);o=[]
        for l in L: k=text.index(l+'\n',at) if l+'\n' in text[at:] else text.index(l,at);at=k+len(l);o.append((int((off<=k).sum()),int((off<at).sum())+1))
        return np.array(o),len(off)
    g,T=place(x['solution'],G);s,P=place(prompt,S,prompt.rindex('[STORY]'));moved=[i for i in range(n) if i==0 or st[i][:2]!=st[i-1][:2]];nan=np.full(n,np.nan);tr,sl,src,un=(nan.copy() for _ in range(4))
    for i in range(n):
        src[i]=P-s[i,1]+g[i,0]
        if i: j=max(k for k in moved if k<i);tr[i]=max(0,g[i,0]-g[j,1]);sl[i]=P-s[j,1]+g[i,0]
        if i and not st[i][2] and st[i][3]!='None': j=max(k for k in range(i) if st[k][2]);un[i]=max(0,g[i,0]-g[j,1])
    return dict(a=a,o=o,S=S,G=G,N=[norm(l) for l in G],st=st,pos=g[:,0].astype(float),trace=tr,story=sl,source=src,unseen=un,ref=x['solution'],T=T,P=P)
def looped(text,gen):
    c=collections.Counter(re.findall(r'- Step (\d+):',text))
    if c and max(c.values())>=3: return True
    t=gen[-300:];return len(t)==300 and any(t[k:]==t[:-k] for k in range(1,101))
def grade(I,text,gen=(),stopped=True,tok=None):
    acc,par,_=released(text,I['ref']);n=len(I['G']);s=np.full(n,2);new=np.full(n,-1);wr={};at={};off=0;bad=[0]*4
    for l in text.split('\n'):
        m=re.match(r'\s*- Step (\d+):',l)
        if m and int(m[1])<n and int(m[1]) not in wr: wr[int(m[1])]=l;at[int(m[1])]=off
        off+=len(l)+1
    for i,l in wr.items():
        s[i]=int(norm(l)!=I['N'][i])
        if s[i]:
            f=fields(l);p=fields(wr[i-1]) if i-1 in wr else None
            if f:
                for k in range(4): bad[k]+=f[k]!=I['st'][i][k]
            if i and p and f: new[i]=int(rule(p,I['S'][i],I['a'],I['o'])!=f)
            elif i==0 or not f: new[i]=1
    w=[i for i in range(n) if s[i]==1];first=min(w,default=None);ft=None
    if first is not None and tok: ft=len(tok.encode(text[:at[first]],add_special_tokens=False).ids)
    return dict(acc=acc,par=par,s=s,new=new,first=first,ftok=ft,bad=bad,stop=bool(stopped),loop=not stopped and looped(text,list(gen)),n=len(gen))
def load():
    import tokenizers;tok=tokenizers.Tokenizer.from_file(TK);X=json.load(open(R+'data/tom_tracking/tom_tracking_8k.json'));rows=json.load(open(SP%'B'))['rows'];tpl=template();I={}
    for r in rows: x=X[r['meta']['idx']];I[r['group']]=item(x,tok,tpl(x));assert tok.encode(tpl(x),add_special_tokens=False).ids==r['prompt_ids'],r['group']
    return tok,I
def template():
    """released prompt (prompts.yaml, one literal block; {{ }} = braces) in the model's chat format with thinking off (its chat_template.jinja: an empty think block)"""
    L=open(R+'data/tom_tracking/prompts.yaml').read().split('\n');assert L[0]=='USER_PROMPT: |-' and all(not l.strip() or l.startswith('  ') for l in L[1:]);u='\n'.join(l[2:] for l in L[1:]).rstrip('\n')
    j=open(os.path.dirname(TK)+'/chat_template.jinja').read();assert "{{- '<think>\\n\\n</think>\\n\\n' }}" in j
    return lambda x:'<|im_start|>user\n'+u.format(story=x['story'],question=x['question']).strip()+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
rng=lambda n:np.random.default_rng(266).multinomial(n,[1/n]*n,10000).astype(float)      # items drawn, as counts
ci=lambda v,b,k=100:f'{k*v:+.2f} [{k*np.nanpercentile(b,2.5):+.2f}, {k*np.nanpercentile(b,97.5):+.2f}]'
def ratio(num,den,W): return num.sum()/max(den.sum(),1),(W@num)/np.maximum(W@den,1)
def slope(d,lag,pos,ok,W):
    """d, lag, pos [items, steps]; coefficient of lag a 1,000 tokens"""
    o=[]
    for c in(1,2):
        V=[np.ones_like(d),np.where(ok,lag,0)/1e3]+([pos/1e3] if c==2 else []);V=np.stack(V)*ok;A=np.einsum('ais,bis->iab',V,V);y=np.einsum('ais,is->ia',V,np.where(ok,d,0));q=lambda w:np.linalg.pinv(np.einsum('wi,iab->wab',w,A))@np.einsum('wi,ia->wa',w,y)[...,None]
        o.append((float(q(np.ones((1,len(d))))[0,1,0]),q(W)[:,1,0]))
    return o
BINS=dict(trace=[0,2,70,140,280,1e9],unseen=[0,2,70,140,280,560,1e9],story=[0,3000,5000,7000,9000,1e9],source=[0,3000,5000,7000,9000,1e9],pos=[1000*i for i in range(12)]+[1e9])
def report(I,Y):
    K=sorted(I);n=len(K);W=rng(n);A=[a for a in ARMS if a in Y];M={k:np.stack([I[g][k] for g in K]) for k in BINS};S={a:np.stack([Y[a][g]['s'] for g in K]) for a in A};Nw={a:np.stack([Y[a][g]['new'] for g in K]) for a in A}
    print(f'{n} items; required steps {S[A[0]].size}\n\narm | all right, partial (released) | steps right of required | right of written | missing | wrong: new, carried | EOS, limit, looped | tokens | first error: step, own token (median of texts with one)')
    for a in A:
        y=[Y[a][g] for g in K];s=S[a];f=[q for q in y if q['first'] is not None];w=max((s==1).sum(),1)
        print(f"{a} {WHAT[a]:34} | {100*np.mean([q['acc'] for q in y]):5.1f} {100*np.mean([q['par'] for q in y]):5.1f} | {100*(s==0).mean():5.1f} | {100*(s==0).sum()/max((s<2).sum(),1):5.1f} | {100*(s==2).mean():5.2f} | {100*(Nw[a]==1).sum()/w:.0f} %, {100*(Nw[a]==0).sum()/w:.0f} % of {(s==1).sum()} | {sum(q['stop'] for q in y)}, {sum(not q['stop'] for q in y)}, {sum(q['loop'] for q in y)} | {np.mean([q['n'] for q in y]):.0f} | {np.median([q['first'] for q in f]) if f else '-'}, {np.median([q['ftok'] for q in f]) if f else '-'} ({len(f)}) | wrong field: person, object, sees, belief {np.sum([q['bad'] for q in y],0).tolist()}")
    if 'A' in A: e=np.mean([Y['A'][g]['stop'] for g in K]);print(f"\nGATE: A ends by itself in {100*e:.0f} % of texts (asked >= 95): {'PASS' if e>=.95 else 'FAIL: this task is not read'}")
    print('\npairs, points, 95 % items bootstrap: steps right of required | right of steps written in both | new errors a required step | texts all right | missing')
    for a,b in PAIRS:
        if a not in S or b not in S: continue
        N=S[a].shape[1];u=np.full(n,float(N));p,q=S[a],S[b];both=(p<2)&(q<2);z=lambda v,d:ci(*ratio(v.astype(float),d.astype(float),W));t=np.array([Y[a][g]['acc']-Y[b][g]['acc'] for g in K])
        print(f"{a} - {b} | {z((p==0).sum(1)-1.*(q==0).sum(1),u)} | {z((((p==0)*1.-(q==0))*both).sum(1),both.sum(1))} | {z((Nw[a]==1).sum(1)-1.*(Nw[b]==1).sum(1),u)} | {z(t,np.ones(n))} | {z((p==2).sum(1)-1.*(q==2).sum(1),u)}")
    for k,B in BINS.items():
        print(f'\nsteps right of required (of written), by {k} (reference tokens); steps in the bin');print('bin        steps  '+'  '.join(f'{a:^13}' for a in A))
        for lo,hi in zip(B,B[1:]):
            m=(M[k]>=lo)&(M[k]<hi)
            if m.sum(): print(f"{int(lo):>5}-{'' if hi>1e8 else int(hi):<5}{m.sum():>6}  "+'  '.join(f'{100*(S[a][m]==0).mean():5.1f} ({100*(S[a][m]==0).sum()/max((S[a][m]<2).sum(),1):5.1f})' for a in A))
    print('\nSLOPE of (wrong in arm - wrong in B), points a 1,000 tokens of lag: alone | position in the text held (source, story: they ARE nearly position, not told)')
    for a in A:
        if a=='B' or 'B' not in S: continue
        for k in('trace','unseen','story','source'):
            ok=(S[a]<2)&(S['B']<2)&~np.isnan(M[k]);r=slope((S[a]==1)*1.-(S['B']==1),M[k],M['pos'],ok,W);print(f'{a} - B {k:7} {ok.sum():>6} steps | {ci(*r[0])}'+(f' | {ci(*r[1])}' if k in('trace','unseen') else ''))
def test():
    tok,I=load();K=sorted(I);E={}
    for g in K:
        x=I[g];q=grade(x,x['ref'],tok=tok);assert q['acc']==1 and q['par']==1 and (q['s']==0).all() and q['first'] is None,g      # gold = 1; that the rule gives the reference is asserted in item()
        L=x['ref'].split('\n');i=1+int(np.random.default_rng(len(E)).integers(5,len(x['G'])-5));st=x['st'][i-1];c={y for v in x['st'] for y in(v[1],)}-{st[1]};assert L[i]==x['G'][i-1];M=list(L);M[i]=M[i].replace('; '+x['o']+' location: '+st[1],'; '+x['o']+' location: '+sorted(c)[0]);q=grade(x,'\n'.join(M),tok=tok)      # line 0 is the title
        assert q['acc']==0 and q['first']==i-1 and (q['s']==1).sum()==1 and q['bad'][1]==1 and q['new'][i-1]==1 and abs(q['par']-(i-1)/len(x['G']))<1e-9 and abs(q['ftok']-x['pos'][i-1])<=2,(g,i,q['first'],q['ftok'],x['pos'][i-1],q['new'][i-1])
        q=grade(x,'\n'.join(L[:i]+L[i+1:]));assert (q['s']==2).sum()==1 and q['s'][i-1]==2 and (q['s']==1).sum()==0;q=grade(x,'\n'.join(L[:i]),stopped=False);assert (q['s']==2).sum()==len(x['G'])-i+1 and not q['loop']
        assert grade(x,x['ref']+'\n'+'\n'.join([L[i]]*3),stopped=False)['loop'];E[g]=1
    # a wrong belief that is carried on by the rule: one new error, the rest carried
    n=0
    for g in K:
        x=I[g];i=next((i for i in range(2,150) if not any(s[2] for s in x['st'][i:i+4]) and x['st'][i][3]!='None'),None)
        if i is None: continue
        L=x['ref'].split('\n');b=x['st'][i][3];o=next(v[1] for v in x['st'] if v[1]!=b)
        for k in range(i,i+4): L[k+1]=L[k+1].replace(': '+b+'}',': '+o+'}')
        q=grade(x,'\n'.join(L));assert q['new'][i:i+4].tolist()==[1,0,0,0] and q['first']==i and q['bad']==[0,0,0,4],(g,q['new'][i:i+4]);n+=1
    # known slope and pair difference come back: 'arm' wrong with chance .02 + .1 a 1,000 tokens of trace lag, B never
    r=np.random.default_rng(1);d=np.stack([I[g]['trace'] for g in K]);p=np.stack([I[g]['pos'] for g in K]);ok=~np.isnan(d);y=np.where(ok,.02+.1*np.nan_to_num(d)/1e3,0)+r.normal(0,.05,d.shape);a,b=slope(y,d,p,ok,rng(len(K)));assert abs(a[0]-.1)<.02 and abs(b[0]-.1)<.02 and np.percentile(a[1],2.5)<.1<np.percentile(a[1],97.5),(a[0],b[0])
    for k in('trace','unseen','story','source'): v=np.concatenate([I[g][k] for g in K]);v=v[~np.isnan(v)];print(k,len(v),'steps; 10, 50, 90, 99, 100 %:',np.percentile(v,[10,50,90,99,100]).round().tolist())
    print(f'grade266 PASS: {len(K)} items: gold 1; one planted error found at its step and token; missing told from wrong; loop; {n} carried chains; slope {a[0]:.3f} for .100')
def main(v):
    tok,I=load();Y={}
    for a in ARMS:
        f=dict(q.split('=',1) for q in v).get(a) or D+f'E-0194/b/{ARMS[a]}.jsonl'
        if not os.path.exists(f): print('no file for arm',a,f);continue
        z=[json.loads(l) for l in open(f)];Y[a]={}
        for q in z:
            g=q.get('group') or q['rid'].split('_79')[0];t=tok.decode(q['gen'],skip_special_tokens=True);assert g in I and g not in Y[a];Y[a][g]=grade(I[g],t,q['gen'],q['stopped'],tok)
        assert set(Y[a])==set(I),(a,len(Y[a]),'items')
    if Y: report(I,Y)
if __name__=='__main__': test() if sys.argv[1:]==['test'] else main(sys.argv[1:])
