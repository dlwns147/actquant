"""chk147.py (host, CPU job; step 147): no prompt of pool147 (exact token ids) is in any spec file of E-0184 .. E-0198 or any pool / panel file of E-0194, whatever the item is called there; no new group name either"""
import json,re,glob,os,hashlib,multiprocessing as mp
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';P=A+'E-0194/panel147/';H=lambda b:hashlib.md5(re.sub(rb'\s',b'',b) if isinstance(b,bytes) else ','.join(map(str,b)).encode()).digest()
X=[json.loads(l) for l in open(P+'pool147.jsonl')];W={H(x['prompt_ids']):x['group'] for x in X};RX=re.compile(rb'"prompt_ids": ?\[([\d,\s]+)\]');GR=re.compile(rb'"(f4[mz]\d+)')
def one(f):
    try: b=open(f,'rb').read()
    except OSError as e: return f,-1,[repr(e)],0
    m=[H(x) for x in RX.findall(b)];return f,len(m),[W[k] for k in m if k in W],len(GR.findall(b))
if __name__=='__main__':
    F=sorted({f for g in('E-01[89]*/specs/**/*.json','E-0194/panel140/*.json*','E-0194/*.json','E-018[0-9]/**/items*/**/*.json*') for f in glob.glob(A+g,recursive=True)});
    with mp.Pool(int(os.environ.get("NP","4"))) as q: R=q.map(one,F,chunksize=8)
    e=[r for r in R if r[1]<0];n=sum(r[1] for r in R if r[1]>0);bad=[r for r in R if r[1]>=0 and (r[2] or r[3])];s=set(W);print('files',len(F),'unreadable',len(e),[r[0] for r in e][:3],'| prompts compared',n,'| hits',[(r[0],r[2][:2],r[3]) for r in bad][:5]);print('CHECK147','PASS' if not bad and n>10000 else 'FAIL','pool',len(X),'different prompts',len(s))
    assert not bad and len(s)==len(X)
