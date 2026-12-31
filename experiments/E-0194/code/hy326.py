"""hy326.py run SPEC (container): step 325 c. The whole-text pass after a prompt (all prices, injection, closed loop) and the token-by-token codec (all measured KL) disagree 3 to 900 x on Falcon-H1R-7B, in FP32 both. Is the EXACT whole-text pass the model? FP32, per text (T = 1,024):
W  whole text, no cache, the model's own code | A  prompt cached, then T tokens in one pass, own code | P  the same with our patch (hy324h, mode cap) | S  token by token, own code (first 512 tokens)
KL a token of each against W, mean and in quarters, and NLL. A or P far from W = the pass after a prompt is broken there; S far = the token path is"""
import sys,os,json,copy,torch,numpy as np
import hy324h as X
Y=X.Y;g=X.g;A_=X.A_
@torch.no_grad()
def run(n):
    J=json.load(open(A_+f'E-0191/specs/{n}.json'));T=1024;from transformers import AutoModelForCausalLM
    m0=AutoModelForCausalLM.from_pretrained(J['model'],dtype=torch.float32,device_map='cuda',use_kernels=False,attn_implementation='eager').eval();Z={}
    kl=lambda a,b:(a.softmax(-1)*(a.log_softmax(-1)-b.log_softmax(-1))).sum(-1).cpu().numpy()
    for x in J['rows']:
        p,t=(torch.tensor([v],device='cuda') for v in(x['prompt_ids'],x['gen'][:T]));W=m0(input_ids=torch.cat([p,t],1),use_cache=False,logits_to_keep=T).logits[0].float();c=m0(input_ids=p,use_cache=True,logits_to_keep=1).past_key_values;c2=copy.deepcopy(c);A=m0(input_ids=t,past_key_values=c,use_cache=True).logits[0].float();S=[]
        for i in range(512): S.append(m0(input_ids=t[:,i:i+1],past_key_values=c2,use_cache=True,logits_to_keep=1).logits[0,-1].float())
        S=torch.stack(S);nl=lambda z:float(torch.nn.functional.cross_entropy(z[:-1],t[0,1:len(z)]));q=lambda v:' '.join('%.2e'%y.mean() for y in np.array_split(v,4));Z[x['rid']]=W.cpu();print(x['rid'],'prompt',p.shape[1],'NLL W %.4f A %.4f S %.4f'%(nl(W),nl(A),nl(S)),'| KL a token against W in quarters: A',q(kl(W,A)),'| first 8',kl(W,A)[:8].round(5).tolist(),'| S (512)',q(kl(W[:512],S)),flush=True);del W,A,S,c,c2;torch.cuda.empty_cache()
    del m0;torch.cuda.empty_cache();model=Y.load(J['model'],torch.float32);X.patch2(model)
    for x in J['rows']:
        lg,c,P=Y.prompt(model,x);t=torch.tensor(x['gen'][:T],device='cuda');g.S={j:s.float() for j,s in g.S.items()};g.W={};g.sg=torch.zeros(len(g.M),g.M[0].num_heads);g.w,g.tau,g.gr=0,0.,False
        for md in('cap','inj'): g.mode=md;z=model(inputs_embeds=model.get_input_embeddings()(t[None]),past_key_values=copy.deepcopy(c),use_cache=True).logits[0].float();g.mode=None;v=kl(Z[x['rid']].cuda(),z);print(x['rid'],'our patch, mode',md,'KL against W in quarters',' '.join('%.2e'%y.mean() for y in np.array_split(v,4)),'first 8',v[:8].round(5).tolist(),flush=True)
    print('[hy322] DONE',flush=True)
def test(): print('TEST PASS')
if __name__=='__main__': dict(test=test,run=lambda:run(sys.argv[2]))[sys.argv[1]]()
