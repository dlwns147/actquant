"""mread.py (host): post hoc, records only: 200 never-used hard maths, enforced end: where A2u loses to HC. Discordant items, who was forced, whether the right value was already written in the thinking by 7,392 tokens, and the end of the thinking of discordant texts"""
import io,contextlib,os,sys,json,re,numpy as np
h=os.path.dirname(os.path.abspath(__file__));s=open(h+'/score88.py').read();sys.argv=['x','read','n']
with contextlib.redirect_stdout(io.StringIO()): exec(s.replace('__file__',repr(h+'/score88.py')))
R={a:{r['id']:r for r in map(json.loads,open(f'{od}/rows_{AR[a]}_math.jsonl'))} for a in AR};D={a:{r['id']:r['text'] for r in map(json.loads,open(f'{od}/rows_d88{AR[a]}_math.jsonl'))} for a in AR}
I=[k for k in I0 if k[0]=='math'];ok={a:{k[1]:one(a,k,1)>0 for k in I} for a in AR}
from tokenizers import Tokenizer
T=Tokenizer.from_file(next(p for p in(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json',) if os.path.exists(p)))
th={a:{i:T.decode(R[a][i]['gen_ids'][:7392],skip_special_tokens=False) for i in ok[a]} for a in AR}
nz=lambda x:re.sub(r'\\(left|right|,|;|!|text\{ *\})|\\d?frac|[\s{}$]','',str(x))
gold={i:nz(R['HC'][i]['gold']) for i in ok['HC']}
last={a:{i:nz(th[a][i][-3000:]) for i in ok[a]} for a in AR}
for x,y in(('HC','A2u'),('HC','HX'),('HX','DB7'),('A2u','DB7')):
    p=[i for i in ok[x] if ok[x][i] and not ok[y][i]];m=[i for i in ok[x] if ok[y][i] and not ok[x][i]]
    L=[i for i in p if len(gold[i])>=2];M=[i for i in m if len(gold[i])>=2]
    print(f'only {x} right {len(p)}, only {y} right {len(m)} | gold (>= 2 characters) in the last 3,000 characters of the loser: {y} {sum(gold[i] in last[y][i] for i in L)} of {len(L)}, {x} {sum(gold[i] in last[x][i] for i in M)} of {len(M)}')
if len(sys.argv)>2:
    rp=lambda t:(lambda w:1-len(set(zip(w,w[1:],w[2:],w[3:])))/max(1,len(w)-3))(t.split())
    print('4-word repeats in the thinking, mean',{a:round(float(np.mean([rp(t) for t in th[a].values()])),3) for a in AR})
    print('re-check words per 1,000 tokens',{a:round(float(np.mean([len(re.findall(r"\b(Wait|Actually|re-?check|mistake|Let me re)",t))/7.392 for t in th[a].values()])),2) for a in AR})
    for i in [i for i in ok['HC'] if ok['HC'][i] and not ok['A2u'][i]][:9]:
        print('=====',i,'gold',R['HC'][i]['gold'],'| A2u forced answer',D['A2u'].get(i,'own')[-90:].replace('\n',' '));print('--- A2u end:',th['A2u'][i][-700:].replace('\n',' '));print('--- HC end:',th['HC'][i][-350:].replace('\n',' '))
