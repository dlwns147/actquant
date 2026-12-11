"""E-0097 exec_4 item 1: per-component short-context sensitivity = mean per-token KL(fp || quantized) over 32 x 2,048-token WikiText-2 test windows.
Windows: WikiText-2 raw test split, '\n\n'.join(text), Qwen tokenizer, non-overlapping 2,048-token windows, 32 chosen by random.Random(970).sample.
Component = attention layer j (0..7) K or V at width w in {2,3,4}; all other layers fp KV; W4 awqclipstd packed, state fp32 (as score97). Whole window is 'generated'
(L = 0: every query sees the KIVI-quantized prefix target(p) as in decode). KL = sum_v p_fp (log p_fp - log p_q) from bf16 logits.float(), positions 0..2046 predict 1..2047."""
import json, os, random, time, torch, pandas as pd, glob
import lib97 as L, hyb93b as H, score97 as S
OUT = os.environ['E97'] + '/results/scores'; os.makedirs(OUT, exist_ok=True)
model, tok, rt, wck = L.load(); att = H.Engine(model).att
f = glob.glob('/SSD/eco_user_faster_stage/huggingface/hub/datasets--wikitext/snapshots/*/wikitext-2-raw-v1/test-*.parquet')[0]
text = '\n\n'.join(pd.read_parquet(f)['text'].tolist())
ids = tok(text, add_special_tokens=False).input_ids; W = 2048; nw = len(ids) // W
pick = sorted(random.Random(970).sample(range(nw), 32)); wins = [ids[i * W:(i + 1) * W] for i in pick]
print('tokens', len(ids), 'windows avail', nw, 'picked', pick, flush=True)
S._install(); dev = next(model.parameters()).device

@torch.no_grad()
def hid(win, comp):
    if comp is None: S._ST.update(lid=None)
    else: S._ST.update(lid=att[comp[0]], part=comp[1], w=comp[2], L=0)
    try: return model.model(input_ids=torch.tensor([win], device=dev), use_cache=False).last_hidden_state[0][:-1]
    finally: S._ST.update(lid=None)

@torch.no_grad()
def kl(hf, hq, CH=512):
    out = []
    for c in range(0, hf.shape[0], CH):
        lf = torch.log_softmax(model.lm_head(hf[c:c + CH]).float(), -1); lq = torch.log_softmax(model.lm_head(hq[c:c + CH]).float(), -1)
        out.append((lf.exp() * (lf - lq)).sum(-1))
    return torch.cat(out).double()

comps = [(j, p, w) for j in range(8) for p in 'KV' for w in (2, 3, 4)]
res = dict(wcheck=wck, seed=970, windows=pick, window_len=W, att=att, comps=[], note='KL nats/token per window; mean over 2047 positions per window')
hf = [hid(w, None) for w in wins]; t0 = time.time()
for c in comps:
    per = []
    for k, w in enumerate(wins):
        d = kl(hf[k], hid(w, c)); per.append(float(d.mean()))
    res['comps'].append(dict(layer_j=c[0], layer=att[c[0]], part=c[1], w=c[2], mean=sum(per) / len(per), per_window=per)); print(c, res['comps'][-1]['mean'], f'{time.time() - t0:.0f}s', flush=True)
json.dump(res, open(OUT + '/short_kl.json', 'w'), indent=1); print('DONE')
