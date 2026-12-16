"""E-0128 p33 prep (gs15 aqrl_main, cwd E-0128): per-token teacher side info for the sub40 traces -> p33/teacher_side.npz
margin[40,LMAX] = teacher top1 - top2 log-prob (nats), peos = teacher p(<|im_end|> id 248046) (0 if outside top-128), L[40], ids."""
import json, numpy as np, torch
EOS = 248046
TR = json.load(open('p6/traces118p6.json')); SUB = json.load(open('sub40.json'))
tf = torch.load('p24/teacher_bf16_120.pt', map_location='cpu', weights_only=False)
pos = {x: k for k, x in enumerate(tf['ids'])}; base = tf['base']
Ls = [len(TR[i]['gen_ids']) for i in SUB]; LM = max(Ls)
mar = np.zeros((len(SUB), LM), np.float32); pe = np.zeros((len(SUB), LM), np.float32); gold = np.zeros((len(SUB), LM), np.int64)
for r, i in enumerate(SUB):
    k = pos[TR[i]['id']]; ids = tf['top_ids'][base[k]:base[k + 1]].long(); lp = tf['top_lp'][base[k]:base[k + 1]].float(); L = Ls[r]
    assert ids.shape[0] == L
    mar[r, :L] = (lp[:, 0] - lp[:, 1]).numpy(); pe[r, :L] = (lp.exp() * (ids == EOS)).sum(1).numpy()
    gold[r, :L] = torch.tensor(TR[i]['gen_ids'])
np.savez('p33/teacher_side.npz', margin=mar, peos=pe, L=np.array(Ls), ids=np.array([TR[i]['id'] for i in SUB]), tok=gold)
print('ok', len(SUB), LM, 'eos>0.1 frac', float((pe > 0.1).sum() / sum(Ls)), 'margin<1 frac', float(((mar < 1) & (np.arange(LM)[None] < np.array(Ls)[:, None])).sum() / sum(Ls)))
