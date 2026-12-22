"""brj190.py: joint-step driver (consults/1223-0300). E190_KV = U2 | U3 (KIVI width of the attention layers); E190_ARM = fp16 | rsr.
fp16: br184b with rows kind 'F' (prompt pieces stay fp32, accumulation in fp32), state stored in FP16 after every write: the fp32 slab is rounded to half in place before each step reads it (covers the prefill
state too; storage between steps is therefore exactly an FP16 value). Counted bytes: 2 per element, no PW queue. rsr: br190 unchanged except the KV width.
usage as br184b / br190. OUT.info-like line '[brj190]' prints label, state bytes, |S| max and non-finite count."""
import os, sys, json
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D0, os.path.join(D0, '..', 'codeq')]
KV, ARM = os.environ['E190_KV'], os.environ['E190_ARM']; assert KV in ('U2', 'U3', 'U4') and ARM in ('fp16', 'rsr')
if ARM == 'fp16': import br184b as BR
else: import br190 as BR
import torch
import engine98i as EI
b0 = EI.build; Q = dict(n=0, mx=None, bad=None, chg=None)


def build(model, tok, att, label, kv_pick, state, **k):
    assert label == 'U3' and kv_pick is None, (label, kv_pick)
    eng, ctx = b0(model, tok, att, KV, None, state, **k); print(f'[brj190] KV {KV} (was {label}) arm {ARM}', flush=True)
    if ARM == 'rsr': return eng, ctx
    st0 = eng.step

    def step(sl, toks, m=None):
        S = sl.state['S']; mx = []
        for d in S.values():
            assert d['f32'].dtype == torch.float32; h = d['f32'].half(); f = h.float()
            if Q['n'] % 256 == 0: mx.append(torch.stack([h.abs().max().float(), (~torch.isfinite(h)).sum().float(), (f != d['f32']).float().mean()]))
            d['f32'].copy_(f)
        if mx:
            x = torch.stack(mx); y = [float(x[:, 0].max()), float(x[:, 1].sum()), float(x[:, 2].mean())]; assert y[1] == 0, 'FP16 overflow'
            if Q['n'] in (0, 256) or Q['n'] % 4096 == 0:
                H = next(iter(S.values()))['f32'].shape[1:]; assert all(int(d['mode'][r]) == 0 for d in S.values() for r, it in enumerate(sl.items) if it is not None); print(f'[brj190] step {Q["n"]}: |S| max {y[0]:.1f}, share changed by FP16 {y[2]:.3f}, state {len(S) * H.numel() * 2} B per request', flush=True)
        Q['n'] += 1; return st0(sl, toks, m)
    eng.step = step; return eng, ctx


EI.build = build
if __name__ == '__main__':
    if ARM == 'fp16': assert all(x['kind'] == 'F' and not x['actions'] and not x.get('sched') for x in json.load(open(sys.argv[sys.argv.index('--spec') + 1]))['rows'])
    BR.main()
