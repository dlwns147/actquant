"""agree244.py (host, no GPU, POST HOC): on the calibration forks (cut at 2,048 new tokens, up to 8,192 more; 100 maths + 100 puzzles x 2 seeds; ten arms), a label-free value of a cut: share of texts that end x share of ended texts whose final answer equals the uncut arm's own final answer on the same item (other seed for the uncut arm itself). Held against right answers, which are used for the check only. Items where no uncut text ended carry no agreement (coverage printed)"""
import json,glob,re,numpy as np,os
from tokenizers import Tokenizer
from scipy.stats import spearmanr
D0='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D0+'E-0194/b/';TK=Tokenizer.from_file(D0+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');TE=248069;V={};A=[a for a in 'RAWGQPVDFC' if os.path.exists(B+f'q179c50V_h{a}1.jsonl')]
for f in glob.glob(B+'results/side_cal_*.json')+[B+'results/side_219.json']:
    for k,v in json.load(open(f)).items():
        if k[0]=='h' and 'closed' in v: V[k]=v
def box(s):
    k=s.rfind('\\boxed{')
    if k<0: return None
    d=0
    for j in range(k+6,len(s)):
        d+=(s[j]=='{')-(s[j]=='}')
        if d==0: return re.sub(r'\s|\\left|\\right|\\!|\\,|\$|\\text|dfrac','',s[k+7:j].replace('dfrac','frac'))
def grid(s):
    a,b=s.find('{'),s.rfind('}')
    try: x=json.loads(s[a:b+1])
    except Exception: return None
    x=x.get('solution',x) if isinstance(x,dict) else x
    return json.dumps(x,sort_keys=True).lower().replace(' ','')
N={}
for a in A:
    for s in '12':
        for l in open(B+f'q179c50V_h{a}{s}.jsonl'):
            x=json.loads(l);i=x['rid'].split('_')[0];v=V.get(f'h{a}{s}|{i}')
            if v is None: continue
            g=x['gen'];an=None
            if v['stopped'] and v['closed']:
                k=len(g)-1-g[::-1].index(TE);t=TK.decode(g[k+1:]);an=(box if v['task']=='math' else grid)(t)
            N[a,i,s]=(v['stopped'] and v['closed'],an,v['right']*v['closed'],v['n'])
rg=np.random.default_rng(244)
for t in('math','zebra'):
    I=sorted({k[1] for k in N if V.get(f'h{k[0]}{k[2]}|{k[1]}',{}).get('task')==t});print('##',t,len(I),'items; with an ended uncut text',sum(any(N[('R',i,s)][1] is not None for s in '12') for i in I));S=[];Y=[];E=[]
    for a in A:
        e=np.mean([N[a,i,s][0] for i in I for s in '12']);ag=[];per=[]
        for i in I:
            for s in '12':
                if not N[a,i,s][0]: continue
                for r in '12':
                    if (a=='R' and r==s) or not N['R',i,r][0]: continue
                    ag.append(N[a,i,s][1] is not None and N[a,i,s][1]==N['R',i,r][1])
        g=np.mean(ag) if ag else np.nan;y=np.mean([N[a,i,s][2] for i in I for s in '12']);print(a,'ended %.1f'%(100*e),'agrees %.1f (%d pairs)'%(100*g,len(ag)),'value %.1f'%(100*e*g),'| right %.1f'%(100*y));S.append(e*g);Y.append(y);E.append(e)
    print('Spearman with right: value %.3f, ended alone %.3f; mean abs error of the value %.1f points'%(spearmanr(S,Y)[0],spearmanr(E,Y)[0],100*np.mean(np.abs(np.array(S)-Y))))
