"""tok226.py ARM.. (container, CPU): what a cut changes in the WRITING, calibration forks at 2,048 (gold used for diagnosis only, never for a score). Per text, tokens after the fork:
 puzzles: claims = a line (or the part of it after the last 'House k' / 'Hk') naming ONE house and a value of the puzzle, by new-token position; right by gold? already said before (same house, value)? 'grid' = first position where every gold cell was claimed and is each value's LATEST claimed house
 maths: 'grid' = first position where the gold answer stands after 'answer', '\\boxed{' or at a line's end after '='
 all: close = position of </think>; st = [log p chosen, log p </think>, log p end, entropy]: means by 1,024 tokens; words of doubt (wait, contradiction, re-, check) a 1,000 tokens; share of 12-word pieces seen before in the text
 same-prefix: against hR with the same rid stem: length of the common start, and there the mean change of entropy and of log p(chosen)"""
import json,sys,re,os,numpy as np,collections
from multiprocessing import Pool
from tokenizers import Tokenizer
A='/SSD/actquant_rloop/';B=A+'E-0194/b/';TE=248069
TK=next(p for p in(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json',) if os.path.exists(p));T=Tokenizer.from_file(TK);H=re.compile(r'(?:House|house|H)\s*\**(\d)\b');DB=re.compile(r'\b(wait|contradict\w*|re-\w+|check|let me|actually|hmm)\b',re.I)
def texts(n):
    for l in open(B+n+'.jsonl'): yield json.loads(l)
def pos(g):      # char offset of each token, by incremental pieces (bytes level: approximate by decode of chunks of 32)
    s='';o=[]
    for i in range(0,len(g),32): o.append((len(s),i));s+=T.decode(g[i:i+32],skip_special_tokens=False)
    return s,o
def at(o,c):
    import bisect;k=bisect.bisect_right(o,(c,1<<60))-1;return o[k][1]
def one(a):
    n,x,ref=a;f=x['t_b'];g=x['gen'];m=x['meta'];s,o=pos(g);c0=next((c for c,i in o if i>=f),len(s));cl=next((i for i in range(f,len(g)) if g[i]==TE),None);r=dict(arm=n[-3:-1],rid=x['group'],sd=n[-1],task=m['task'],n=len(g)-f,stopped=bool(x['stopped']),close=None if cl is None else cl-f)
    st=np.array(x['st'],float);st=st[-(len(g)-f):] if len(st)>=len(g)-f else st;e=len(st) if cl is None else min(len(st),cl-f)
    r['ent']=[float(st[i:min(e,i+1024),3].mean()) if i+256<=e else None for i in range(0,8192,1024)];r['lp']=[float(st[i:min(e,i+1024),0].mean()) if i+256<=e else None for i in range(0,8192,1024)]
    r['hz']=[float(np.exp(st[i:min(e,i+1024),1]).sum()) if i+256<=e else None for i in range(0,8192,1024)]
    end=len(s) if cl is None else next((c for c,i in o if i>=cl),len(s));b=s[c0:end];r['doubt']=1000*len(DB.findall(b))/max(1,(e or 1));w=re.sub(r'\s+',' ',s[:end]).split(' ');k0=len(re.sub(r'\s+',' ',s[:c0]).split(' '));seen=set();rep=[]
    for i in range(0,len(w)-12): 
        q=' '.join(w[i:i+12]); 
        if i>=k0: rep.append(q in seen)
        seen.add(q)
    r['rep']=float(np.mean(rep)) if rep else None
    if m['task']!='math':
        G=m['gold'];G=eval(G) if isinstance(G,str) else G;hd=G['header'][1:];cell={(int(q[0]),hd[j],v.lower()) for q in G['rows'] for j,v in enumerate(q[1:])};hv={};amb=set()
        for k,h_,v in cell:
            if v in hv: amb.add(v)
            hv[v]=k
        vals=[v for v in hv if v not in amb];V=re.compile(r'\b('+'|'.join(map(re.escape,sorted(vals,key=len,reverse=True)))+r')\b',re.I);said=set();last={};C=[];grid=None;p=0
        for ln in s[:end].split('\n'):
            hs={int(q) for q in H.findall(ln)};vs={q.lower() for q in V.findall(ln)}
            if len(hs)==1 and vs and not re.search(r'\bnot\b|≠|neq|!=|\?.*\?|\bif\b|either|\bor\b|cannot',ln,re.I):
                h=next(iter(hs));i=at(o,p)
                for v in vs:
                    if i>=f: C.append((i-f,hv[v]==h,(h,v) in said))
                    said.add((h,v));last[v]=h
                if grid is None and i>=f and all(last.get(v)==hv[v] for v in vals): grid=i-f
            p+=len(ln)+1
        r['claims']=C;r['grid']=grid
    else:
        q=re.escape(str(m['gold']).strip());M=re.search(r'(?:answer[^\n]{0,40}?|boxed\{|=\s*)\$?\**\s*'+q+r'(?![\d.,]*\d)\s*[\$\}\*\.]*\s*(?:\n|$)',s[c0:end],re.I);r['grid']=None if not M else max(0,at(o,c0+M.start())-f);M0=re.search(r'(?:answer[^\n]{0,40}?|boxed\{|=\s*)\$?\**\s*'+q+r'(?![\d.,]*\d)\s*[\$\}\*\.]*\s*(?:\n|$)',s[:c0],re.I);r['before']=bool(M0)
    if ref:
        rg,rs=ref;L=0
        while L<min(len(g),len(rg))-f and g[f+L]==rg[f+L]: L+=1
        r['same']=L;rs=np.array(rs,float);rs=rs[-(len(rg)-f):];u=min(L,len(st),len(rs));r['dent'],r['dlp']=(float((st[:u,3]-rs[:u,3]).mean()),float((st[:u,0]-rs[:u,0]).mean())) if u>8 else (None,None)
    return r
if __name__=='__main__':
    out=[]
    for sd in '12':
        R={x['group']:(x['gen'],x['st']) for x in texts('q179c50V_hR'+sd)}
        for a in sys.argv[1:]:
            n=f'q179c50V_{a}{sd}'
            if not os.path.exists(B+n+'.jsonl'): print('missing',n);continue
            with Pool(8) as P: v=list(P.imap_unordered(one,((n,x,R.get(x['group']) if a!='hR' else None) for x in texts(n)),chunksize=4))
            out+=v;print(n,len(v),flush=True)
    json.dump(out,open(B+'results/tok226.json','w'))
