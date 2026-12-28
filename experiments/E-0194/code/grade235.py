"""grade235.py (host): step 235 (a): right = thinking closed, text ended, answer parses in the asked format, grid = gold. STRICT parsers (xml: ElementTree; yaml: indentation reader, one 'House n:' block each; csv: the fenced block after SOLUTION; bars: the lines after ## Solution). REFUSES to run before forecast235.txt exists"""
import json,re,os,sys,numpy as np,xml.etree.ElementTree as ET
H=os.path.dirname(os.path.abspath(__file__))
if '--check' not in sys.argv: assert os.path.exists(H+'/../forecast235.txt'),'the forecast is not written yet'
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');TE=248069
def fence(s): m=re.fullmatch(r'\s*```\w*\n(.*?)\n?```\s*',s,re.S);return m[1] if m else s.strip()
def parse(s,fm):
    """-> {house: {key: value}} or None"""
    o={}
    try:
        if fm=='xml':
            for h in ET.fromstring(fence(s)).find('solution'): o[int(h.get('number'))]={c.tag:(c.text or '').strip() for c in h}
        elif fm=='yaml':
            s=fence(s);assert s.startswith('reasoning:');a=re.split(r'^solution:[ ]*\n',s,flags=re.M);assert len(a)==2 and all(not l.strip() or l.startswith(' ') for l in a[0].split('\n')[1:]);h=None
            for l in a[1].rstrip().split('\n'):
                m=re.fullmatch(r'(\s+)House (\d+):\s*',l);n=re.fullmatch(r'(\s+)(\w+): (.+)',l)
                if m: h=int(m[2]);o[h]={}
                else: o[h][n[2]]=n[3].strip().strip('"\'')
        elif fm=='csv':
            m=re.search(r'SOLUTION:\s*```csv\n(.*?)\n```',s,re.S);L=[l.split(',') for l in m[1].strip().split('\n')];assert 'REASONING:' in s and all(len(l)==len(L[0]) for l in L);o={int(l[0]):dict(zip(L[0][1:],[v.strip() for v in l[1:]])) for l in L[1:]}
        else:
            a=s.split('## Solution');assert len(a)==2 and '## Reasoning' in a[0]
            for l in fence(a[1]).strip().split('\n'): c=[v.strip() for v in l.split('|')];o[int(re.fullmatch(r'- House (\d+)',c[0])[1])]=dict(v.split(': ',1) for v in c[1:])
        return o
    except Exception: return None
def score(x):
    g=x['gen'];m=x['meta']
    if TE not in g: return 'open' if not x['stopped'] else 'noclose'
    if not x['stopped']: return 'notended'
    o=parse(T.decode(g[g.index(TE)+1:],skip_special_tokens=True).strip(),m['fmt'])
    if o is None: return 'noparse'
    h=m['gold']['header'];w={int(r[0]):{k:v.lower() for k,v in zip(h[1:],r[1:])} for r in m['gold']['rows']};return 'right' if {k:{a:b.lower() for a,b in v.items()} for k,v in o.items()}==w else 'wrong'
if __name__=='__main__':
    if '--check' in sys.argv:
        sys.path.insert(0,H);import mk235
        for fm in('xml','yaml','csv','bars'):
            sol=[(1,dict(Name='Al',Food='grilled cheese')),(2,dict(Name='Bo',Food='pizza'))];s=mk235.show(fm,'we see it.\n'[:-1],sol);assert parse(s,fm)==dict(sol),fm;assert parse('```\n'+s+'\n```',fm)==dict(sol) or fm in('csv','bars');assert parse(s[:len(s)*2//3],fm)!=dict(sol)
        print('parsers ok');sys.exit()
    A=[a for a in 'RAWGQPVDFCJKLSTUYZ' if os.path.exists(D+f'E-0194/b/q179c50V_j{a}1.jsonl')];Z={};F={}
    for a in A:
        for l in open(D+f'E-0194/b/q179c50V_j{a}1.jsonl'): x=json.loads(l);Z[a,x['group']]=score(x);F[x['group']]=x['meta']['fmt']
    I=sorted(F);rg=np.random.default_rng(235).integers(0,len(I),(4000,len(I)));r={a:np.array([Z[a,i]=='right' for i in I],float) for a in A};out={}
    for a in A:
        d=100*(r[a]-r['R']);b=d[rg].mean(1);out[a]=d.mean();n={k:sum(Z[a,i]==k for i in I) for k in('right','wrong','noparse','notended','open','noclose')};print(a,'right %.1f'%(100*r[a].mean()),'- R %+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(b,[2.5,97.5])),n,'| right by format',{f:'%.0f'%(100*np.mean([Z[a,i]=='right' for i in I if F[i]==f])) for f in('xml','yaml','csv','bars')})
    json.dump(out,open(H+'/../truth235.json','w'))
