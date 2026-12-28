"""mk235.py (host): step 235, FRESH TEXTS IN FORMATS NOT USED SO FAR. 160 puzzles of panel151b (seed 194151) that were never in a class or a compressed run; the prompt of ZebraLogic with the example answer and the asked answer written as XML, YAML, a CSV block or a bar list in place of JSON (40 each, same content: reasoning, then solution)
(a) free answers, one seed, 12,288 new tokens, KV 4 bit, no cap, heads lowered at 2,048: R nothing | the nine cuts A W G Q P V D F C | three sets no one has seen: J = 192 random heads 3 bit, K = 96 random heads 2 bit, L = all 768 heads 4 bit. Specs q179c50V_j<arm>1
(b) mk235b.py: R's own whole texts, paired replay of the twelve cuts (refill234.py) -> the candidate prices of mk234.py
FROZEN 12-28 before any output of (a) or (b): forecast order = order of a candidate's sum on (b), written to forecast235.txt BEFORE grade235.py is run. Truth = loss of right answers (closed, ended, parses in the asked format, grid right) against R. A candidate is KILLED if Spearman over the twelve < .8, or if one of A, G ranks above one of P, V, D, F, C, or W not between G and P. Of those that live: the one whose 'gap' was named by mk234's rule goes on to single heads
usage: mk235.py -> specs"""
import json,random,re,glob,collections,statistics as st
from tokenizers import Tokenizer
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';E=D+'E-0194/';SP=D+'E-0191/specs/';T=Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');dec=lambda i:T.decode(i,skip_special_tokens=False);enc=lambda s:T.encode(s,add_special_tokens=False).ids
def show(fm,rs,sol):
    """rs reasoning, sol [(house, {k: v})]"""
    if fm=='xml': return '<answer>\n  <reasoning>'+rs+'</reasoning>\n  <solution>\n'+''.join(f'    <house number="{h}">\n'+''.join(f'      <{k}>{v}</{k}>\n' for k,v in c.items())+'    </house>\n' for h,c in sol)+'  </solution>\n</answer>'
    if fm=='yaml': return 'reasoning: >\n  '+rs+'\nsolution:\n'+''.join(f'  House {h}:\n'+''.join(f'    {k}: {v}\n' for k,v in c.items()) for h,c in sol).rstrip('\n')
    if fm=='csv': return 'REASONING: '+rs+'\n\nSOLUTION:\n```csv\n'+','.join(['House',*sol[0][1]])+'\n'+''.join(','.join([str(h),*c.values()])+'\n' for h,c in sol)+'```'
    return '## Reasoning\n'+rs+'\n\n## Solution\n'+'\n'.join(f'- House {h} | '+' | '.join(f'{k}: {v}' for k,v in c.items()) for h,c in sol)
NAME=dict(xml='XML',yaml='YAML',csv='text and CSV',bars='text')
def prompt(ids,fm):
    s=dec(ids);assert enc(s)==ids;a=s.index('## Answer to the Example Puzzle\n\n')+33;b=s.index('\n\n# Puzzle to Solve');e=json.loads(s[a:b]);i=s.index('in the following json format:\n\n');j=i+31;k=s.index('<|im_end|>',j);q=json.loads(s[j:k]);f=lambda d:[(int(h.split()[1]),c) for h,c in d.items()]
    return enc(s[:a]+show(fm,e['reasoning'],f(e['solution']))+s[b:i]+f'in the following {NAME[fm]} format:\n\n'+show(fm,'___',f(q['solution']))+s[k:])
if __name__=='__main__':
    use=set()
    for p in glob.glob(E+'panel*/*.json'): use|=set(re.findall(r'e1(?:40|47|51|94)-\d+x\d+-\d+',open(p).read()))
    P=[x for x in map(json.loads,open(E+'panel151b/pool151b.jsonl')) if x['task']=='zebra' and x['item'].split('|')[1] not in use];L=collections.defaultdict(list)
    for f in glob.glob(E+'panel151b/ref_*.jsonl'):
        for l in open(f): r=json.loads(l);L[r['group']].append(len(r['gen']) if r['stopped'] else 99999)
    P=[x for x in P if L[x['group']] and 3000<=st.median(L[x["group"]])<=11500];rg=random.Random(235);rg.shuffle(P);print('unused, original 3K to 11.5K:',len(P));P=P[:160]
    S={a:json.load(open(SP+f'q179c50V_h{a}1.json')) for a in 'RAWGQPVDFC'};h0={k:v for k,v in S['R'].items() if k not in('rows','mf')};V={a:S[a]['rows'][0]['meta']['tab'][0][1]['v'] for a in S if a!='R'};K8=V['A'][0][1]
    V['J']=[[3,K8,sorted(rg.sample(range(768),192))]];V['K']=[[2,K8,sorted(rg.sample(range(768),96))]];V['L']=[[4,K8,list(range(768))]];m0=next(x for x in S['R']['rows'] if x['meta']['task']=='zebra');NE=12288
    for a in 'RAWGQPVDFCJKL':
        R=[]
        for n,x in enumerate(P):
            fm=('xml','yaml','csv','bars')[n%4];ids=prompt(x['prompt_ids'],fm);p=len(ids);last=(p+NE-1)//128*128;t0=(p+2048)//128*128+128;t=([] if a=='R' else [[t0,{'v':V[a]}]])+[[last,{'l':[['K',0,0,3]]}]];m=dict(m0['meta'],item=x['item'],idx=x['idx'],gold=x['gold'],subject=x['subject'],bin='fresh235',fmt=fm,arm='s235'+a,by='step 235',last=p+NE,tab=t,len0=float(min(st.median(L[x['group']]),12000)));m.pop('len1',0);m.pop('len2',0)
            R.append(dict(m0,rid=f"y{x['idx']}_235{a}#1",group=f"y{x['idx']}",prompt_ids=ids,hist=[],t_b=0,seed=23500000+x['idx'],n_end=NE,meta=m))
        json.dump(dict(h0,mf=100,rows=R),open(SP+f'q179c50V_j{a}1.json','w'))
    print(len(R),{a:(v[0][0],len(v[0][2])) for a,v in V.items()},max(len(r['prompt_ids']) for r in R));[print('=====',dec(R[n]['prompt_ids'])[600:1700],'\n.....',dec(R[n]['prompt_ids'])[-900:]) for n in(0,1,2,3)]
