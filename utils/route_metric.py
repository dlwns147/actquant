"""Fisher-weighted attention-routing divergence as the search value (PROJECT.md 11-09 06:19, held-out confirmation BETTER).

S(arch) = sum_{layer, head} F_h * Ah_h, where Ah_h is the JSD between head h's attention distribution over all cached keys
and FP16's for the same answer-span query (prefill, then stride chunks through the deployed cache path, exactly as the model
forms it: its own queries, its cache's keys, its mask), averaged over queries, chunks and documents, and F_h is the Fisher
information of a gate on head h's output under FP16's own output distribution (tests/far_read.py fisher, once per model).
Benchmark-free. The search applies the same log transform to S as to J.

content=True (metric B, PROJECT.md 11-09 19:12, passed the V/K price check): each head also carries the content part of its read with
routing held at FP16, C_h = sum_q ||sum_j a_fp,j (v'_j - v_j)||^2 / (8 sum_q Var_a(v)_q) (the smallest routing JSD that causes the same
read error, Cauchy-Schwarz), and the value is B = sum_h F_h (Ah_h + C_h).

copysel='flip' / 'lodrop' (metric R, PROJECT.md 11-11 15:4x; enters a search only after its gate G and finals test F pass): copy events =
answer-span query t whose next token x[t+1] follows an earlier occurrence of the trigram x[t-2..t] (the search documents' own repeats);
per head and event, the mass on the copy sources and whether the argmax is a source, for the config and for FP16 (same query position).
w_h = FP16 mean source mass; Rf = mean over documents of sum_h w_h flip_h / sum_h w_h (flip = FP16 argmax on a source and the config's
not); Rl = the same with the log-odds drop of the source mass clamped at 0. The value is Rf ('flip') or Rl ('lodrop'); the routing S of
the same pass is kept in `last_S`. Same as tests/far_read.py route plan copysel + twin/copysel_an.py.

Use: LlamaEvaluator(..., route_fisher=<fisher.json>). The first loss eval keeps FP16's queries / keys / masks (the all-16 arch of
the same shape), checks the floor (FP16 twice <= 1e-4 per layer), then rebuilds the requested arch. Each loss eval then returns S
for every dataset in place of the divergence; the divergence of that same pass is kept in `last_J`.
"""
import json

import numpy as np
import torch


def tilt_jsd(lpt, vf, dc, iters=48):
    """Metric T content term (PROJECT.md 11-09 21:3x): the content error of a read priced as the smallest routing change that moves the
    read as far, with no small-change step. lpt (H, S, T) FP16 log-attention (-inf on masked keys), vf (H, T, d) FP16 values, dc (H, S, d)
    the content error sum_j a_fp,j (v'_j - v_j). Along u = dc / |dc| the KL-closest routing that shifts the read by |dc| is the exponential
    tilt a_lam ∝ a exp(lam u.v_j) (I-projection, Csiszar 1975); lam by bisection in log10 lam over [-6, 6]; a shift beyond the farthest
    value saturates at the tilt's limit (all mass on the farthest token). Returns JSD(a_lam, a) per (head, query), bounded by ln 2."""
    n = dc.norm(dim=-1)
    x = (dc / n.clamp_min(1e-30)[..., None]) @ vf.transpose(-1, -2)          # (H, S, T) u . v_j
    ok = lpt > -float('inf'); pt = lpt.exp()
    xbar = (pt * x).sum(-1); xmax = x.masked_fill(~ok, -float('inf')).amax(-1)
    g = xmax - xbar; live = (n > 0) & (g > 1e-12 * x.abs().amax(-1).clamp_min(1e-30))
    t = torch.where(live, n / g.clamp_min(1e-30), torch.zeros_like(n)).clamp(max=1.0)
    xt = torch.where(ok, (x - xbar[..., None]) / g.clamp_min(1e-30)[..., None], torch.zeros_like(x))
    lo = torch.full_like(t, -6.0); hi = torch.full_like(t, 6.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        m = ((lpt + (10.0 ** mid)[..., None] * xt).softmax(-1) * xt).sum(-1)
        up = m > t; hi = torch.where(up, mid, hi); lo = torch.where(up, lo, mid)
    la = (lpt + (10.0 ** hi)[..., None] * xt).log_softmax(-1)
    lm = torch.logaddexp(la, lpt) - np.log(2.0)
    j = 0.5 * (torch.where(ok, la.exp() * (la - lm), 0.0).sum(-1) + torch.where(ok, pt * (lpt - lm), 0.0).sum(-1))
    return torch.where(live, j, torch.zeros_like(j))


class RouteScorer:
    ACTIVE = None    # the patch dispatches to the newest scorer (a process can build several evaluators; 11-09 stage-1 W searches recorded nothing)

    def __init__(self, ev, fisher_path, n_layer, content=False, copysel=''):
        self.ev, self.nl, self.content = ev, int(n_layer), bool(content)
        assert copysel in ('', 'flip', 'lodrop'), copysel
        self.copysel = copysel; self.EVS = None; self.CSA = {}; self.W = None; self.last_S = None
        self.F = np.array(json.load(open(fisher_path))['F'], dtype=np.float64)     # (layers, heads)
        assert self.F.shape[0] == self.nl, (self.F.shape, self.nl)
        self.ready = False; self.mode = None; self.n = 0; self.nch = None; self.S = None
        self.REF = {}; self.ACC = {}; self.CAC = {}; self.last_J = None; self.check = 0.0
        RouteScorer.ACTIVE = self
        # 11-09: hook the attention-function table, not the KIVI attention_forward: the stage-1 W searches run with an FP16 cache
        # (kv method fp16, plain HF attention, which never calls attention_forward) and the table serves both paths.
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as T_
        for name in ('sdpa', 'flash_attention_2', 'flex_attention'):
            try:
                f0 = T_[name]
            except Exception:
                continue
            if not getattr(f0, '_route', False):
                T_[name] = RouteScorer._patched(f0)

    @staticmethod
    def ref_arch(arch):          # FP16 of the same shape: every weight 16, every cache layer (16, 128), nothing pruned
        q = arch['q']
        return {'q': {'w': {k: [16] * len(v) for k, v in q['w'].items()}, 'k': [[16, 128] for _ in q['k']], 'v': [[16, 128] for _ in q['v']]},
                'p': {'k': [0] * len(arch['p']['k']), 'v': [0] * len(arch['p']['v'])}}

    @staticmethod
    def _probs(q, k, allow, sc):
        k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
        s = (q[0].float() @ k[0].float().transpose(-1, -2)) * sc
        return s.masked_fill(~allow[None], float('-inf')).softmax(-1)

    @staticmethod
    def _jsd(p, t):              # log-space mixture (a denormal t underflows 0.5 (p + t))
        lp, lt = p.log(), t.log(); lm = torch.logaddexp(lp, lt) - np.log(2.0)
        return 0.5 * (torch.where(p > 0, p * (lp - lm), 0.0).sum(-1) + torch.where(t > 0, t * (lt - lm), 0.0).sum(-1))

    def _record(self, mod, q, k, v, mask, outp, sc):
        i = self.n; self.n += 1; nl, nch = self.nl, self.nch
        d, c, l = i // (nch * nl), (i // nl) % nch, mod.layer_idx
        assert l == i % nl, (l, i)
        T = k.shape[2]; assert mask is not None and mask.dim() == 4, 'stride call without a 4-D mask'
        allow = mask[0, 0, :, :T] > torch.finfo(mask.dtype).min / 2
        p = self._probs(q, k, allow, sc)
        if self.check == 0.0 or i % 997 == 0:   # the recomputed distribution reproduces the attention output
            vv = v.repeat_interleave(q.shape[1] // v.shape[1], 1)[0].float()
            o = (p @ vv).transpose(0, 1); r = outp[0].float(); self.check = max(self.check, float((o - r).norm() / r.norm()))
        if self.mode == 'ref':
            self.REF['q', d, c, l] = q.detach().to('cpu'); self.REF['k', d, c, l] = k.detach().to('cpu')
            if self.content:
                self.REF['v', d, c, l] = v.detach().to('cpu')
            if l == 0:
                self.REF['m', d, c] = allow.cpu()
        else:
            qt = self.REF['q', d, c, l].to(q.device); kt = self.REF['k', d, c, l].to(q.device); at = self.REF['m', d, c].to(q.device)
            assert at.shape == allow.shape and bool((at == allow).all()), 'config and FP16 masks differ'
            pt = self._probs(qt, kt, at, sc)
            self.ACC.setdefault((d, l), []).append(self._jsd(p, pt).mean(-1).cpu())
            if self.copysel and (d, c) in self.EVS:
                rws, I, Mk = (u.to(q.device) for u in self.EVS[d, c])
                def srcm(pp):            # (Hq, E): mass on the copy sources; argmax on a source
                    g_ = pp[:, rws]
                    ms = (g_.gather(2, I[None].expand(g_.shape[0], -1, -1)) * Mk[None]).sum(-1)
                    hit = ((I[None] == g_.argmax(-1)[..., None]) & Mk[None]).any(-1)
                    return ms, hit
                mc, hc = srcm(p); mf, hf = srcm(pt)
                lo = lambda m_: torch.log(m_.clamp(1e-6, 1 - 1e-6)) - torch.log1p(-m_.clamp(1e-6, 1 - 1e-6))
                a_ = self.CSA.setdefault((d, l), torch.zeros(4, mc.shape[0]))
                a_ += torch.stack([mf.sum(1), (hf & ~hc).float().sum(1), (lo(mf) - lo(mc)).clamp_min(0).sum(1), torch.full((mc.shape[0],), float(mc.shape[1]), device=mc.device)]).cpu()
            if self.content:
                g = q.shape[1] // v.shape[1]; vf = self.REF['v', d, c, l].to(v.device)[0].float().repeat_interleave(g, 0)
                dv = v[0].float().repeat_interleave(g, 0) - vf
                self.CAC.setdefault((d, l), []).append(torch.stack([(pt @ dv).pow(2).sum(-1).sum(-1), ((pt @ vf.pow(2)).sum(-1) - (pt @ vf).pow(2).sum(-1)).sum(-1)]).cpu())

    @staticmethod
    def _patched(f):
        def g(mod, q, k, v, mask, *a, **kw):
            o, w = f(mod, q, k, v, mask, *a, **kw)
            self = RouteScorer.ACTIVE
            if self is not None and self.mode is not None and self.S is not None and q.shape[2] == self.S and k.shape[2] > q.shape[2]:
                with torch.no_grad():     # an answer-span chunk read against the cache (the prefill call has q length = k length)
                    self._record(mod, q, k, v, mask, o, kw.get('scaling', getattr(mod, 'scaling', q.shape[-1] ** -0.5)))
            return o, w
        g._route = True
        return g

    def begin(self, mode):
        import utils.eval as _ue
        assert _ue.DOC_SUBSET is None, 'route: per-document subsets are not supported'
        RouteScorer.ACTIVE = self; self.mode, self.n = mode, 0; self.ACC.clear(); self.CAC.clear(); self.CSA.clear()

    def finish(self):
        mode, self.mode = self.mode, None
        nd = self.n // (self.nch * self.nl); assert nd * self.nch * self.nl == self.n, (self.n, self.nch, self.nl)
        if mode == 'ref':
            return None
        Ahd = np.array([[torch.stack(self.ACC[d, l]).mean(0).numpy() for l in range(self.nl)] for d in range(nd)])   # (docs, layers, heads)
        if self.content:   # per document: chunks summed, then the ratio (as tests/far_read.py route with content)
            Ahd = Ahd + np.array([[(lambda s_: (s_[0] / (8.0 * s_[1])).numpy())(torch.stack(self.CAC[d, l]).sum(0)) for l in range(self.nl)] for d in range(nd)])
        Ah = Ahd.mean(0)
        import utils.eval as _ue   # per-document values (the noise-band set rule reads them): S_d = sum F * Ah_d in place of J_d
        Vd = [float((self.F * Ahd[d]).sum()) for d in range(nd)]
        if self.copysel:   # metric R per document (twin/copysel_an.py per_doc); w = FP16 mean source mass per head over documents
            r_ = 1 if self.copysel == 'flip' else 2; self.last_S = float((self.F * Ah).sum())
            if self.W is None:
                self.W = [None] * self.nl
                for l in range(self.nl):
                    a_ = [self.CSA[d, l] for d in range(nd) if (d, l) in self.CSA]
                    self.W[l] = (sum(x[0] for x in a_) / torch.clamp(sum(x[3] for x in a_), min=1)).numpy() if a_ else None
            Vd = []
            for d in range(nd):
                num = den = 0.0
                for l in range(self.nl):
                    if (d, l) not in self.CSA or self.W[l] is None: continue
                    x = self.CSA[d, l].numpy(); ok = x[3] > 0
                    num += float((self.W[l][ok] * x[r_][ok] / x[3][ok]).sum()); den += float(self.W[l][ok].sum())
                Vd.append(num / den if den > 0 else 0.0)
        if _ue.PER_SEQ is not None and len(_ue.PER_SEQ) >= nd:   # >=: the first config's list also holds prepare()'s FP16 passes (11-10 fix)
            _ue.PER_SEQ[:] = Vd
        torch.cuda.empty_cache()
        return (float(np.mean(Vd)) if self.copysel else float((self.F * Ah).sum())), Ah

    def _events(self, W):
        """(d, c) -> (query rows in the chunk, padded source index matrix, source mask) for the induction copy events of each document."""
        L_ = self.ev.train_loaders; assert len(L_) == 1, 'copysel: one search corpus'
        docs = [inp[0].cpu().numpy() for inp, *_ in next(iter(L_.values()))]; S = self.S; self.EVS = {}
        for d, x in enumerate(docs):
            Ld = len(x); p0 = Ld - W; seen = {}
            for j in range(3, Ld):
                seen.setdefault((int(x[j - 3]), int(x[j - 2]), int(x[j - 1])), []).append(j)
            for c in range(self.nch):
                rows, srcs = [], []
                for s_ in range(S):
                    t = p0 + c * S + s_
                    if t < 3 or t + 1 >= Ld: continue
                    js = [j for j in seen.get((int(x[t - 2]), int(x[t - 1]), int(x[t])), []) if j <= t and int(x[j]) == int(x[t + 1])]
                    if js: rows.append(s_); srcs.append(js)
                if rows:
                    mx = max(map(len, srcs)); I = torch.zeros(len(rows), mx, dtype=torch.long); Mk = torch.zeros(len(rows), mx, dtype=torch.bool)
                    for r_, js in enumerate(srcs): I[r_, :len(js)] = torch.tensor(js); Mk[r_, :len(js)] = True
                    self.EVS[d, c] = (torch.tensor(rows), I, Mk)
        print(f"[route] copy events in the answer spans: {sum(len(v[0]) for v in self.EVS.values())} of {len(docs) * W} queries", flush=True)

    def prepare(self, run_eval, arch, last_tokens, stride):
        """run_eval(arch, mode) -> J; keeps FP16's reference, then checks the floor."""
        self.nch = int(last_tokens) // int(stride); self.S = int(stride); assert self.nch * int(stride) == int(last_tokens)
        if self.copysel:
            self._events(int(last_tokens))
        ref = self.ref_arch(arch)
        run_eval(ref, 'ref')
        _, Ah0 = run_eval(ref, 'cfg')
        fl = float(Ah0.max()); print(f'[route] reference kept ({sum(1 for k in self.REF if k[0] == "q")} query blocks); floor {fl:.2e}; self-check {self.check:.2e}', flush=True)
        assert fl <= 1e-4 and self.check <= 2e-2, 'route reference: the same weights through the same path disagree'
        self.ready = True
