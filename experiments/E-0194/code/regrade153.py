"""regrade153.py (host, post hoc 12-27, no GPU): the maths grader compares strings and calls equal forms wrong (12/5 as \frac{12}{5}, 2.5 for 2\frac12, -7/23 for \frac{-7}{23}). Every ENDED maths row graded 0, all arms alike, is compared
again by VALUE (numbers, tuples, matrices; order of factors by evaluation at three points). Texts that did not end stay 0. Rows still wrong are printed. Prints each contrast as graded and regraded, 95 % item bootstrap as read153.py."""
import sys,json,os,re,random,math
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
def box(t):
    i=t.rfind('\\boxed{')
    if i<0: return None
    j=i+7;d=1
    while j<len(t) and d: d+=(t[j]=='{')-(t[j]=='}');j+=1
    return t[i+7:j-1]
def val(s,pt):
    s=s.replace('\\\\',',').replace('\\left','').replace('\\right','').replace('\\!','').replace('\\,','').replace('\\ ',' ').replace('\\$','').replace('$','').replace('\\cfrac','\\frac').replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
    s=s.replace('{,}','').replace('^\\circ','').replace('^{\\circ}','');s=re.sub(r'\\(mbox|text|mathrm)\{[^}]*\}','',s);s=re.sub(r'^\s*[A-Za-z]\([a-z]\)\s*=|^\s*[a-z]\s*=','',s);s=re.sub(r'\\sqrt\s*(\d)(?!\d)',r'\\sqrt{\1}',s)
    m=re.fullmatch(r'\s*(.+?)\s*(\\leq?|<)\s*[a-z]\s*(\\leq?|<)\s*(.+?)\s*',s)
    if m: s=f'({m[1]},{m[4]},{int(m[2]!="<")},{int(m[3]!="<")})'
    else:
        s=re.sub(r'^\s*[a-z]\s*\\in\s*','',s);m=re.fullmatch(r'\s*([\[(])(.+?),(.+?)([\])])\s*',s)
        if m and '[' in m[1]+m[4] or m and ']' in m[4]: s=f'({m[2]},{m[3]},{int(m[1]=="[")},{int(m[4]=="]")})'
    s=re.sub(r'_\{?\d+\}?','',s);s=re.sub(r'\\text\{[^}]*\}|\\(begin|end)\{[a-z]*matrix\}','',s);s=re.sub(r'(\d)\s*\\frac\{(\d+)\}\{(\d+)\}',r'(\1+\2/\3)',s)
    for _ in range(4): s=re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}',r'((\1)/(\2))',s)
    s=re.sub(r'\\frac(\d)(\d)',r'(\1/\2)',s);s=re.sub(r'\\sqrt\{([^{}]*)\}',r'((\1)**.5)',s).replace('\\pi','('+repr(math.pi)+')').replace('\\cdot','*').replace('\\times','*').replace('^{','**(').replace('^','**').replace('{','(').replace('}',')').replace('\\\\',',').replace('&',',')
    s=re.sub(r'(?<=\d),(?=\d{3}(\D|$))','',s);s=re.sub(r'(?<=[\da-z)])\s*(?=\()','*',s);s=re.sub(r'(?<=[\d)])\s*(?=[a-z])','*',s)
    if '\\' in s or ';' in s or '=' in s: return None
    try: v=eval(s,{'__builtins__':{}},{c:p for c,p in zip('xyzabcntkrs',(pt+i*.37 for i in range(11)))})
    except Exception: return None
    f=lambda u:[w for q in u for w in f(q)] if isinstance(u,tuple) else [u]
    v=f(v);return v if all(isinstance(q,(int,float)) for q in v) else None
def same(g,p):
    for pt in(1.3,2.1,-.7):
        a,b=val(g,pt),val(p,pt)
        if not a or not b or len(a)!=len(b) or any(abs(x-y)>1e-6*max(1,abs(x)) for x,y in zip(a,b)): return False
    return True
def load(a,verb=True):
    o={}
    if '+' in a: return {k:v for b in a.split('+') for k,v in load(b,verb).items()}
    for t in('math','zebra'):
        if not os.path.exists(f'{R}pu_{a}_{t}.jsonl'): continue
        P=[json.loads(l) for l in open(f'{R}pu_{a}_{t}.jsonl')];W={}
        if t=='math': W={x['id']:x for x in map(json.loads,open(f'{R}rows_{a}_{t}.jsonl'))}
        for p in P:
            v=w=float(p['value'])
            if t=='math' and not p['hit_cap'] and v<1:
                g=box(W[p['id']]['text'].split('</think>')[-1])
                if g is not None and same(W[p['id']]['gold'],g): w=1.
                elif verb: print('   still wrong',a,p['id'],'| gold',W[p['id']]['gold'][:60],'| got',(g or 'NO BOX')[:60])
            o[p['id']]=(v,w,t)
    return o
if __name__=='__main__':
    V={}
    for c in sys.argv[1:]:
        x,y=c.split(':')
        for a in(x,y):
            if a not in V: V[a]=load(a)
        A,B=V[x],V[y];assert sorted(A)==sorted(B);IT=sorted({k.split('#')[0] for k in A});SD=sorted({k.split('#')[1] for k in A});random.seed(0)
        for T in(None,'math'):
            I=[i for i in IT if T in(None,A[i+'#'+SD[0]][2])];S=[[random.choice(I) for _ in I] for _ in range(4000)];r=[]
            for j in(0,1):
                s={i:sum(A[i+'#'+q][j]-B[i+'#'+q][j] for q in SD)/len(SD) for i in I};q=sorted(sum(s[i] for i in b)/len(b)*100 for b in S);n=len(I)*len(SD);m=lambda D:100*sum(D[i+'#'+q][j] for i in I for q in SD)/n
                r.append(f'{m(A):.1f} / {m(B):.1f} {sum(s.values())/len(s)*100:+.1f} [{q[100]:.1f}, {q[3899]:.1f}]')
            print(x,'-',y,T or 'all',len(I),'items: as graded',r[0],'| by value',r[1])
