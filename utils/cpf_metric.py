"""11-30 CODE POSITION FIDELITY (CPF) as a search value (PROJECT.md 11-30 03:37 / 04:49; same definition as tests/cpf_probe.py).
16 contexts of ~3.6K tokens built from the interpreter's own Python standard library (no site-packages, no tests; shuffled seed 0),
'# file:' headers, the last file cut mid-way; prefill, then the last 512 tokens in 128-token chunks; value = mean JSD to the unquantized
model at the first non-blank token of every line of the tail. The teacher is the all-16-bit config through the same path.
Use: v = CPFValue(evaluator, model_name); v.value(model) after evaluator.eval(...) has configured the cache for that arch."""
import os, glob, json, copy
import numpy as np, torch


def build_contexts(tok, model_name, ctx=3600, tail=512, n_ctx=16):
    rng = np.random.default_rng(0); E = lambda s: tok(s, add_special_tokens=False)['input_ids']
    LIB = os.path.dirname(os.__file__)
    FILES = sorted(f for f in glob.glob(LIB + '/**/*.py', recursive=True)
                   if 'test' not in f and 'site-packages' not in f and 'dist-packages' not in f and 2000 < os.path.getsize(f) < 40000)
    FILES = [FILES[i] for i in rng.permutation(len(FILES))]; fi = 0; out = []
    bos = [tok.bos_token_id] if tok.bos_token_id is not None and 'Llama' in model_name else []
    while len(out) < n_ctx:
        ids = list(bos)
        while True:
            f = FILES[fi]; fi += 1; t = E(f'# file: {os.path.relpath(f, LIB)}\n' + open(f, errors='ignore').read() + '\n'); room = ctx - len(ids)
            if len(t) < room - (tail + 64): ids += t; continue
            if len(t) >= room: ids += t[:room]; break
        pre, tl = ids[:-tail], ids[-tail:]; dec = [tok.decode([x]) for x in tl]; ls, nl = [], False
        for j in range(1, len(tl)):
            if '\n' in dec[j - 1] and dec[j - 1].split('\n')[-1].strip() == '': nl = True
            if nl and dec[j].strip() != '': ls.append(j); nl = False
        out.append((pre, tl, ls))
    return out


@torch.no_grad()
def line_start_logprobs(mod, CTXS):
    out = []
    for pre, tail, ls in CTXS:
        x = torch.tensor([pre], device='cuda')
        try: o = mod(x, use_cache=True, logits_to_keep=1)
        except TypeError: o = mod(x, use_cache=True, num_logits_to_keep=1)
        L = [o.logits[0, -1:].float()]; pkv = o.past_key_values
        for c in range(0, len(tail) - 1, 128):
            y = torch.tensor([tail[c:min(c + 128, len(tail) - 1)]], device='cuda'); o = mod(y, past_key_values=pkv, use_cache=True); pkv = o.past_key_values; L.append(o.logits[0].float())
        L = torch.cat(L, 0); del o, pkv
        out.append(L[ls].log_softmax(-1).cpu())
    return out


def mean_jsd(S, T):
    v = []
    for s, t in zip(S, T):
        mm = (0.5 * (s.exp() + t.exp())).clamp_min(1e-7).log(); v += (0.5 * ((s.exp() * (s - mm)).sum(-1) + (t.exp() * (t - mm)).sum(-1))).clamp_min(0).tolist()
    return float(np.mean(v))


def fp_arch(template):
    x = copy.deepcopy(template)
    for k in x['q']['w']: x['q']['w'][k] = [16] * len(x['q']['w'][k])
    x['q']['k'] = [[16, 128]] * len(x['q']['k']); x['q']['v'] = [[16, 128]] * len(x['q']['v']); x['p'] = {'k': [0] * len(x['p']['k']), 'v': [0] * len(x['p']['v'])}
    return x


class CPFValue:
    def __init__(self, tok, model_name):
        self.CTXS = build_contexts(tok, model_name); self.T = None

    def teacher(self, evaluator, accelerator, template_arch, proto):
        """measure the all-16-bit teacher through the same path (rebuilds evaluator.model; the caller must rebuild for the next arch)"""
        fa = fp_arch(template_arch); evaluator.sample(fa)
        evaluator.eval(accelerator=accelerator, arch=fa, metric='loss', model=evaluator.model, loss_func=proto['loss_func'], stride=proto['stride'],
                       prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))
        self.T = line_start_logprobs(evaluator.model, self.CTXS)

    def value(self, model):
        return mean_jsd(line_start_logprobs(model, self.CTXS), self.T)
