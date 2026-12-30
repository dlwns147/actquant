"""readfa320.py check-rows | check | rows [VERSIONS] | read [VERSIONS]   (host; VERSIONS: b (default) or ab). Grader: box306.sh (KOR's own eval_utils), called by hand between the two halves of each stage.
FROZEN 12-30, before any forced answer existed:
 CHECK (uncompressed only, 208 items x 2 seeds, own thinking, own close). String = the one of the two (plain close tag | one sentence 'time is up' + close tag) whose extracted [[..]] answer equals the natural answer's more often; tie -> plain.
   Reserve = the smaller of 1,024 and 2,048 answer tokens at which that string's forced right rate (answer cut at the reserve) is within 3 points of the natural right rate (57.7 %). Neither: the reading is NOT VALID, no main stage.
 MAIN, right = KOR's grader on what stands after the close within the reserve, mean of 2 seeds an item, paired over the 208 items, bootstrap 95 % (10,000 draws over items). PRIMARY = version b (all arms on the uncompressed text):
   U - X >= 4 points with the interval above 0: this task shows content loss under X and is used to judge G and later arms
   upper end of U - X < 4: no content loss of that size inside the common reach
   otherwise: OPEN.
 Told beside: G - X, U - G, the classes by the uncompressed text's natural length (4K / 8K / 16K), items cut at U's own close against earlier, share of answers that do not parse (no [[..]] after the close), at the reserve, natural right of the same items, version a
 Limits: X and G answers come from our engine, U's from vLLM (same sampler and weights, other kernels and exact state / KV); items are those where the uncompressed model ended (all 208)"""
import json,sys,os,re,numpy as np,mkfa320 as M
B=M.B;TE=M.TE;RES=(1024,2048)
def ans(t):
    m=re.findall(r'\[\[.*?\]\]',t.split('</think>')[-1],re.S);return re.sub(r'["\n .]','',m[-1]) if m else None
def items():
    _,X=M.arm('X');I=sorted(X);return I,M.uncompressed(I),X
def natural(): return {q['id']:q['value']>0 for q in json.load(open(B+'ref306b_T1.score.json'))}
def write(name,rows):
    with open(B+name,'x') as f: f.writelines(json.dumps(r)+'\n' for r in rows)
    out=name.replace('rows_','score_').replace('.jsonl','.json');print(f'{len(rows)} rows -> {B+name}\nnow: bash {os.path.dirname(os.path.abspath(__file__))}/box306.sh {B+name} {B+out}')
def row(i,U,key,T,gen,R): return dict(id=key,task='kor',level='logic',gold=U[i]['gold'],text='</think>\n\n'+T.decode(gen[:R],skip_special_tokens=False))
def check_rows():
    T=M.tok();I,U,_=items();G={q['rid']:q for q in M.lines(B+'chkfa320.jsonl')};assert len(G)==len(I)*4
    write('rows_chkfa320.jsonl',[row(i,U,f'{i}|{s}|{k}|{R}',T,G[f'{i}|{s}|{k}']['gen'],R) for i in I for s in M.CLOSE for k in(1,2) for R in RES])
def check():
    T=M.tok();I,U,_=items();N=natural();V={q['id']:q['value']>0 for q in json.load(open(B+'score_chkfa320.json'))};G={q['rid']:q for q in M.lines(B+'chkfa320.jsonl')};nat=100*np.mean([N[i] for i in I]);o={}
    na={i:ans(U[i]['text']) for i in I}
    for s in M.CLOSE:
        K=[(i,k) for i in I for k in(1,2)];a=100*np.mean([ans('</think>'+T.decode(G[f'{i}|{s}|{k}']['gen'][:2048]))==na[i] for i,k in K]);n=np.array([len(G[f'{i}|{s}|{k}']['gen']) for i,k in K])
        r={R:100*np.mean([V[f'{i}|{s}|{k}|{R}'] for i,k in K]) for R in RES};o[s]=dict(agree=a,right=r)
        print(f'{s:6} answer equal to the natural one {a:.1f} % | right '+', '.join(f'at {R}: {v:.1f} (natural {nat:.1f}, {v-nat:+.1f})' for R,v in r.items())+f' | answer tokens 50/90/99 % {np.percentile(n,[50,90,99]).round().astype(int).tolist()}, longer than 1,024: {100*np.mean(n>1024):.1f} %, not parsed {100*np.mean([ans("</think>"+T.decode(G[f"{i}|{s}|{k}"]["gen"])) is None for i,k in K]):.1f} %')
    s='said' if o['said']['agree']>o['plain']['agree'] else 'plain';ok=[R for R in RES if abs(o[s]['right'][R]-nat)<=3];F=dict(close=s,reserve=ok[0] if ok else None,valid=bool(ok),natural=nat,strings=o)
    with open(B+'freeze_fa320.json','x') as f: json.dump(F,f)
    print(f'FROZEN: string "{s}", reserve {F["reserve"]}, {"VALID" if ok else "NOT VALID: no main stage"} -> {B}freeze_fa320.json')
def outputs(V):
    """-> {(arm, version, item, k): (answer tokens, ended by itself)}"""
    F=json.load(open(B+'freeze_fa320.json'));o={}
    G=M.lines(B+'ufa320.jsonl');assert len(G)==416
    for q in G: i,k=q['rid'].rsplit('|b|',1);o['U','b',i,int(k)]=(q['gen'],q['stopped'])
    for v in V:
        for a in 'XG':
            n=f'q179f{v}a{a}fa320';S={r['rid']:r for r in json.load(open(M.SP+n+'.json'))['rows']};Q=M.lines(B+n+'.jsonl');assert [q['rid'] for q in Q]==list(S),n
            for q in Q:
                r=S[q['rid']];h=r['t_b'];assert q['gen'][:h]==r['hist'] and q['prompt_ids']==r['prompt_ids'] and q['seed']==r['seed'],('forced text not kept',n,q['rid']);assert q['stopped'] or len(q['gen'])==r['n_end'],('ended by memory',n,q['rid'])
                o[a,v,r['meta']['item'],r['meta']['fa'][1]]=(q['gen'][h:],q['stopped'])
    for k,x in list(o.items()):
        if k[0]=='U': o['U','a',k[2],k[3]]=x
    return F,o
def rows(V):
    T=M.tok();I,U,_=items();F,o=outputs(V)
    write(f'rows_fa320{V}.jsonl',[row(i,U,f'{a}|{v}|{i}|{k}',T,g,F['reserve']) for (a,v,i,k),(g,_) in sorted(o.items()) if a!='U' or v=='b'])
def read(V):
    T=M.tok();I,U,X=items();F,o=outputs(V);R=F['reserve'];S={q['id']:q['value']>0 for q in json.load(open(B+f'score_fa320{V}.json'))};N=natural()
    Lof={r['meta']['item']:r['meta']['fa'][2] for r in json.load(open(M.SP+f'q179f{V[0]}aXfa320.json'))['rows']};cls=np.array(['4K' if len(U[i]['gen'])<=4096 else '8K' if len(U[i]['gen'])<=10240 else '16K' for i in I]);full=np.array([Lof[i]==U[i]['gen'].index(TE) for i in I]);red={q:np.array([M.arm(q)[1][i][0]['meta']['tab'][0][0]<=len(X[i][0]['prompt_ids'])+Lof[i] for i in I]) for q in 'XG'};red['U']=red['X']&red['G']      # p158, before any answer was read: the forced text reaches the arm's first scheduled cut
    pick=np.random.default_rng(320).integers(0,len(I),(10000,len(I)));saved={a:{} for a in 'XG'}
    for a in 'XG':
        for c in '486':
            v={q['id']:q['value'] for q in json.load(open(B+'kl_all.score.json'))}
            for q in M.lines(B+f'q179kl{c}{a}.jsonl'): i=q['meta']['item'];saved[a][i]=bool(v[a+'#'+i]>0 and q['stopped'])
    print(f'string "{F["close"]}", reserve {R}; natural right of the 208: U {100*np.mean([N[i] for i in I]):.1f} X {100*np.mean([saved["X"][i] for i in I]):.1f} G {100*np.mean([saved["G"][i] for i in I]):.1f}')
    for v in sorted(V,reverse=True):
        print(f'\n== version {v}: '+('all arms on the UNCOMPRESSED text (primary)' if v=='b' else "each arm on its OWN text"))
        Y={a:np.array([[S[f'{a}|{"b" if a=="U" else v}|{i}|{k}'] for k in(1,2)] for i in I],float).mean(1)*100 for a in 'UXG'}
        for a in 'UXG':
            z=[o[a,v,i,k] for i in I for k in(1,2)];print(f'{a}: right {Y[a].mean():5.1f} | '+' '.join(f'{c} {Y[a][cls==c].mean():.1f} (n {(cls==c).sum()})' for c in('4K','8K','16K'))+f' | does not parse {100*np.mean([ans("</think>"+T.decode(g[:R])) is None for g,_ in z]):.1f} % | at the reserve {100*np.mean([not s for _,s in z]):.1f} % | answer tokens median {np.median([len(g) for g,_ in z]):.0f}')
        for a,b in(('U','X'),('G','X'),('U','G')):
            d=Y[a]-Y[b];out=[]
            for name,w in(('all',np.ones(len(I),bool)),('4K',cls=='4K'),('8K',cls=='8K'),('16K',cls=='16K'),("cut at U's close",full),('cut earlier',~full),('already reduced at the cut',red[b] if a!='G' else red['U']),('not yet reduced',~(red[b] if a!='G' else red['U']))):
                if not w.any(): continue
                s=(d*w)[pick].sum(1)/np.maximum(w[pick].sum(1),1);lo,hi=np.percentile(s,[2.5,97.5]);out.append(f'{name} (n {w.sum()}) {d[w].mean():+.1f} [{lo:.1f}, {hi:.1f}]')
                if name=='all' and (a,b,v)==('U','X','b'): verdict='CONTENT LOSS under X: the task judges G and later arms' if d.mean()>=4 and lo>0 else 'NO content loss of 4 points inside the common reach' if hi<4 else 'OPEN'
            print(f'{a} - {b}: '+' | '.join(out))
        if v=='b': print('FROZEN VERDICT (version b, U - X):',verdict)
if __name__=='__main__':
    c=sys.argv[1];V=sys.argv[2] if len(sys.argv)>2 else 'b';assert V in('b','ab')
    dict({'check-rows':check_rows,'check':check},rows=lambda:rows(V),read=lambda:read(V))[c]()
