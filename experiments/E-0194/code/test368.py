"""test368.py PART (CPU, no GPU), step 368
  pair    (host, alloc368.sh) their get_kv_sensitivity, imported and unchanged, on a small random Qwen2, against sens368.measure() with their quantizer: 'code' = theirs to the last digit, 'paper' is another number. And against its own text with the gradient lists turned round: 'paper'
  hybrid  (engine env) sens368 with the common code on a small random Qwen3.5 (2 attention layers of 8): the two bases give the same first-order sum; falls with the width. That ref179.mm is the common code (group 128) is held by 'run', bit for bit on what the driver stores
  times   (host, alloc368.sh) when a layer goes down: their fake cache's own lines (progressive_modeling_qwen2.py, between its Progressive marks) run token by token, against the driver's Row and ledger368.walk, 1 layer at a time, all three final widths
  run D O (engine env) the REAL driver text D = joint184 | joint214 (refill loop, ledger, KV store, checks; stub model, test214.py's harness) on rows whose layers end at different widths; all 8 layers of 3 slots held against ref179 token by token; then ledger368 check
  rows O  (engine env) as run, for the present form: [2] * 8 -> ledger368 = ledger214 = mk179"""
import os,sys,json,types,glob,random
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);REF=lambda:(glob.glob('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/refs_src/PM-KVQ/PM-KVQ-c8a2bff*')+glob.glob('/SSD/actquant_rloop/E-0194/refs_src/PM-KVQ/PM-KVQ-c8a2bff*'))[0]
def pair():
    import torch,numpy as np,sens368 as S,inspect;sys.path.insert(0,REF());from transformers import Qwen2Config,Qwen2ForCausalLM;from pm_kvq.quantization.methods.pm_kvq.allocation import sensitivity as O;S.tap();n=5;ids=torch.randint(0,97,(256,),generator=torch.Generator().manual_seed(1)).tolist()
    def net():      # a mask of ones on BOTH sides: without it transformers 5 reads positions x 4 as packed texts and every token sees only itself (r4817); the first form of this test agreed with that fault in both
        torch.manual_seed(0);m=Qwen2ForCausalLM(Qwen2Config(vocab_size=97,hidden_size=256,intermediate_size=128,num_hidden_layers=n,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=4096,attn_implementation='sdpa')).float();f=m.forward;m.forward=lambda input_ids=None,**k:f(input_ids=input_ids,**{**k,'attention_mask':torch.ones_like(input_ids)});return m
    def theirs(f): m=net();k,v=f(m,[dict(input_ids=ids)],1024);return np.array([[x[w] for w in(4,2)] for x in(k,v)])
    t=inspect.getsource(O.get_kv_sensitivity);a='zip(k_list, v_list, k_grad_list, v_grad_list)';assert t.count(a)==1;g=dict(vars(O));exec(t.replace(a,'zip(k_list, v_list, k_grad_list[::-1], v_grad_list[::-1])'),g)
    m=net();S.freeze(m,m.model.layers[0]);x=torch.tensor([ids]);o,_=S.measure(lambda:m(x,labels=x,position_ids=torch.arange(0,1024,4)[None],use_cache=False).loss,range(n),lambda x,z,r:x,lambda x,w:O.quantizers[w](x),(4,2))
    d=lambda a,b:float(abs(a/b-1).max());A,B=theirs(O.get_kv_sensitivity),theirs(g['get_kv_sensitivity']);r=[d(o[1],A),d(o[0],B),d(o[0],A)];kv=float(A[0].mean()/A[1].mean());ok=r[0]<1e-5 and r[1]<1e-5 and r[2]>.05 and kv>1e-3;print('K / V sensitivity of theirs',f'{kv:.2e}')
    print(f"[test368] pair: measure() 'code' against their function {r[0]:.1e}; 'paper' against their function with the gradient lists turned round {r[1]:.1e}; their function against 'paper' differs by up to x{(np.maximum(o[0]/A,A/o[0])).max():.1f}: their code pairs layer i with the gradient of layer n - 1 - i",'PASS' if ok else 'FAIL');return ok
def hybrid():
    import torch,numpy as np,sens368 as S,ref179,win179 as W9,hyb93hp as HP;from transformers.models.qwen3_5 import modeling_qwen3_5 as M;C=M.Qwen3_5ForCausalLM.config_class;torch.manual_seed(0);S.tap();S.WIN=256;S.EFF=1024
    c=C(vocab_size=97,hidden_size=256,intermediate_size=128,num_hidden_layers=8,num_attention_heads=2,num_key_value_heads=1,head_dim=256,linear_num_value_heads=2,linear_num_key_heads=2,layer_types=(['linear_attention']*3+['full_attention'])*2,rope_parameters=dict(rope_type='default',rope_theta=1e7,partial_rotary_factor=.25,mrope_section=[11,11,10],mrope_interleaved=True));c._attn_implementation='sdpa';m=M.Qwen3_5ForCausalLM(c).float();at=[3,7];S.freeze(m,m.model.layers[3]);ids=torch.randint(0,97,(256,)).tolist();v,q=S.ours('t');keep={}
    def view(x,z,r): y=v(x,z,r);keep.setdefault((z,r),[]).append((x,y));return y
    o,l=S.measure(lambda:S.lm(m,ids),at,view,q);e=0.
    for (z,r),((x,X),(g,G)) in keep.items():
        a=float(((q(X,2)-X)*G).sum());Y=q(X,2);Y=Y.transpose(1,2) if r=='K' else Y;y=(Y@HP.hadamard(256,'cpu').float().T)*W9.pattern('t',z,r);b=float(((y-x[0])*g[0]).sum());e=max(e,abs(a-b)/max(abs(a),1e-12))
    s=o[0].sum(0);ok=e<1e-3 and (s[0]<s[1]).all() and (s[1]<s[2]).all() and (o>0).all()
    print(f'[test368] hybrid: Qwen3.5, attention layers {at}, loss {l:.3f}; first-order sum in the stored basis = in the plain one, {e:.1e} apart; falls with the width','PASS' if ok else 'FAIL');return ok
def rowclass():
    """the ledger row of the real driver text (joint184), its KV part alone"""
    import joint184;t=joint184.text()[0];t=t[t.index('class Row:'):t.index('import win179 as W9;Row=')];g=dict(PQB={4:139264,3:106496,2:73728},T1=32768,LS=14598240,WIN=4194304,HK=('HKs',),XB=0);exec(t,g);return g['Row']
def times():
    import torch,ledger368 as L;t=open(REF()+'/pm_kvq/quantization/methods/pm_kvq/progressive/progressive_modeling_qwen2.py').read();a,b='    ##### Progressive Begin #####\n','    ##### Progressive End #####';t=t[t.index(a)+len(a):t.index(b)];import textwrap
    for x,y in(('self.n_kv_bits //= 2','self.n_kv_bits -= 1'),('/ (8 * 1024 * 1024)','/ 8')): assert t.count(x)==1,x;t=t.replace(x,y)      # their halving > our ladder 4 3 2; bytes in place of MB, so equality is exact
    code=compile(textwrap.dedent(t),'progressive','exec');Row=rowclass();I=types.SimpleNamespace;bad=n=0;show=[]
    class Q(dict):
        def __missing__(s,w): return lambda x:x
    for sink in(0,1):
        for f in(4,3,2):
            for p,nb in((1,9),(37,20),(300,40),(839,46)):
                # 1,024 values of K and V each a token and layer; a stored value costs w + 1/4 bit (scales); window and first token are charged apart in our ledger, so 0 bit here
                z=I(layer_idx=0,n_sink_token=sink,n_sink_token_bits=0,n_window_token=128,n_window_token_bits=0,n_init_kv_bits=4.25,kv_budget=nb*L.PQ[f],k_proj=I(out_features=1024),v_proj=I(out_features=1024),n_bits=torch.zeros(9999));c=I(key_cache=[torch.zeros(1,1,0,1)],value_cache=[torch.zeros(1,1,0,1)]);o={}
                R=Row('PMK',p//128,1<<60,p,dict(fin=[f]*8,nb=nb));r={p:4};W=L.walk(dict(prompt_ids=[0]*p,meta=dict(j='PMK',M=1<<60,state=0,pmk=dict(fin=[f]*8,nb=nb))),128*nb+127+5);end=128*nb+127
                for m in range(p,end+1):
                    d=p if m==p else 1;c.key_cache[0]=torch.zeros(1,1,m,1);c.value_cache[0]=torch.zeros(1,1,m,1);exec(code,dict(self=z,past_key_value=c,input_shape=(1,d),quantizers=Q(),torch=torch));o[m]=round(z.n_kv_bits-.25)
                    if m>p and m%128==0: R.add(1,m)
                    r[m]=R.w[0]
                try: R.add(1,end+1);over=False
                except AssertionError: over=True
                k=[m for m in range(p,end+1) if o[min(m+sink,end)]!=r[m] and m+sink<=end];w=[m for m in r if W[m][1]!=[r[m]]*8];n+=len(r);bad+=len(k)+len(w)+(not over)+(max(W)!=end)
                if p==37: show.append(f'final {f}'+(' + first token' if sink else '')+': theirs '+(', '.join(f'{o[m]} bit at {m}' for m in range(p+1,end+1) if o[m]!=o[m-1]) or 'never')+' | ours '+(', '.join(f'{r[m]} bit at {m}' for m in range(p+1,end+1) if r[m]!=r[m-1]) or 'never'))
    print('[test368] times, arena of 20 blocks, prompt 37: '+'; '.join(show));print(f"[test368] times: {n} token counts, 3 final widths, 4 prompts, theirs without and with the exact first token (it moves their 128-token cuts by one: compared one token later): {bad} differ; driver's Row = ledger368.walk; one block past the arena at the final width: memory full",'PASS' if not bad else 'FAIL');return not bad
FIN=[[2,3,2,4,2,3,2,2],[3,3,2,2,4,3,3,2],[2]*7+[3],[4,3,3,3,3,3,4,3],[2,2,3,2,2,2,2,4],[4]*8]
def harness():
    f=os.path.join(HERE,'test214.py');t=open(f).read();i=t.rindex("\nif __name__=='__main__':\n");g=dict(__name__='test214_part',__file__=f);exec(compile(t[:i],f,'exec'),g);return g
def run(d,o,mix=True):
    import ledger368 as L;os.environ.update(W179_ROWS='3',W179_LAYERS='0,1,2,3,4,5,6,7',E93_MF='3');g=harness();S=g['spec14']('n' if d=='joint184' else 'a');X=[S['rows'][i] for i in(3,0,7,1,10,9)];st=L.UB if d=='joint184' else S['pb']
    for i,x in enumerate(X):
        m=x['meta'];p=len(x['prompt_ids']);x['n_end']=700-p if p<500 else 200;fin=FIN[i] if mix else [2]*8;q=(p+x['n_end'])//128;need=-(-(p//128)*L.PQ[4]//L.PQ[min(fin)]);nb=max(q-2*(i in(2,4)),need,1);m.update(state=st,pmk=dict(fin=fin,nb=nb),M=st+L.WIN+L.T1+nb*sum(L.PQ[f] for f in fin))
        if d=='joint184': m.pop('state')
    S.update(rows=X,mf=3);json.dump(S,open(o+'.json','w'));g['one']('a',o+'.json',o+'.jsonl');os.environ.pop('KVSIGN',None);L.check(o+'.json',o+'.jsonl')
    if not mix: import ledger214 as A,mk179 as K;A.check(o+'.json',o+'.jsonl');d!='joint184' or K.check(o+'.json',o+'.jsonl')
    import numpy as np;q=np.load(o+'.jsonl.j107.npz');print('[test368] run',d,'final widths',[x['meta']['pmk']['fin'] for x in X],'; last widths',[q['pw'][r,int(q['last'][r])].tolist() for r in range(len(X))],'; rows ended by full memory',int((np.load(o+'.jsonl.w179.npz')['full']>0).sum()),'PASS',flush=True);return True
if __name__=='__main__':
    m=sys.argv[1];ok={'pair':pair,'hybrid':hybrid,'times':times}[m]() if m in('pair','hybrid','times') else run(sys.argv[2],sys.argv[3]) if m=='run' else run('joint184',sys.argv[2],False);sys.stdout.flush();os._exit(not ok)
