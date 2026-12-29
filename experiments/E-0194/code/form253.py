"""form253.py (host): WHAT is written differently in answers that break? Same thinking and seed, rise after (z) against before (x), N8 both caps, puzzles: first token that differs, the answer's opening, length of the reasoning string, how it is closed"""
import json,collections,re,numpy as np
s=open('read245.py').read();i=s.index('K={};G={}');exec(s[:i]);R=B+'results/side_246_';C=collections.defaultdict(list);ex=[]
def feat(t):
    a=t.find('"reasoning"');b=t.rfind('"solution"');r=t[a+11:b] if a>=0 and b>a else '';tail=re.sub(r'\s+',' ',t[max(0,b-14):b]) if b>=0 else 'NO solution key'
    return dict(open=t.strip()[:14].replace('\n','\\n'),len=len(r),nl=r.count('\n'),esc=r.count('\\n'),tail=tail,fence='```' in t)
for q in('b60','b50'):
    J={c:{k.split('|')[1]:v['right']>0 for k,v in json.load(open(R+c+q+'.json')).items()} for c in 'zx'};X={}
    for c in 'zx':
        for z in '01':
            E={x['rid']:x for x in json.load(open(SP+f'q179c50V_{c}{q}{z}.json'))['rows']}
            for l in open(B+f'q179c50V_{c}{q}{z}.jsonl'):
                x=json.loads(l)
                if E[x['rid']]['meta']['task']=='zebra': X[c,x['rid'].split('_')[0]+'#'+x['rid'][-1]]=(x['gen'],len(E[x['rid']]['hist']),len(E[x['rid']]['prompt_ids']))
    for k in [k for c,k in X if c=='z']:
        a,h,p=X['z',k];b=X['x',k][0];d=next((j for j,(u,v) in enumerate(zip(a[h:],b[h:])) if u!=v),-1);fa,fb=feat(T.decode(a[h:])),feat(T.decode(b[h:]));g='lost' if J['x'][k] and not J['z'][k] else 'both right' if J['x'][k] else 'other'
        C[g].append((d,-(-(p+h+1)//128)*128-p-h,fa,fb,T.decode(a[h:]),T.decode(b[h:])))
for g,v in C.items():
    print('==',g,len(v),'| first differing answer token, median',np.median([x[0] for x in v]),'| inside the 2-bit stretch',sum(0<=x[0]<x[1] for x in v))
    for n,j in(('after',2),('before',3)):
        f=[x[j] for x in v];print('  ',n,'reasoning chars median',int(np.median([y['len'] for y in f])),'| real newlines',np.mean([y['nl'] for y in f]).round(1),'escaped',np.mean([y['esc'] for y in f]).round(1),'| opens',collections.Counter(y['open'] for y in f).most_common(4),'| just before "solution"',collections.Counter(y['tail'][-6:] for y in f).most_common(5))
for x in C['lost'][:60:12]: print('-----\nZ:',repr(x[4][:160]),'...',repr(x[4][max(0,x[4].rfind('"solution"')-130):x[4].rfind('"solution"')+60]),'\nX:',repr(x[5][:160]),'...',repr(x[5][max(0,x[5].rfind('"solution"')-130):x[5].rfind('"solution"')+60]))
