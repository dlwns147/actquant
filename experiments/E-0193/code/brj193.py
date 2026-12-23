"""brj193.py: brk193 + FP16 state storage for rows whose state is not in the codec (mode 0: fp32 slab rounded to half before every step), and a value check at each 'reencode' (state decoded from the new codes against the state before, per layer)."""
import torch, brk193 as B, d170, ls126
import engine98i as EI
BR = B.BR; b184 = BR.BR.B; Q = dict(n=0); b0 = EI.build; a0 = b184.apply_actions; C = []; N0 = []; N1 = []; C5 = []


def build(*a, **k):
    eng, ctx = b0(*a, **k); st0 = eng.step

    def step(sl, toks, m=None):
        for d in sl.state['S'].values():
            i = (d['mode'] == 0).view(-1, *[1] * (d['f32'].dim() - 1)); d['f32'].copy_(torch.where(i, d['f32'].half().float(), d['f32']))
        Q['n'] += 1; return st0(sl, toks, m)
    eng.step = step; return eng, ctx


def acts(eng, sl, todo, rid2row):
    re = [r for r, ac in todo if 'reencode' in ac]; S = sl.state['S']; old = {(r, j): d['f32'][r].clone() for r in re for j, d in S.items()}
    for r in [r for r, ac in todo if 'stopq' in ac]:      # the native codec's own error on the prompt-end state (f32 slab = exact state set at join): what a conversion error should look like
        e = sorted(float((b184.eff_state(eng.state_store, d, j, [r])[0] - d['f32'][r]).norm() / d['f32'][r].norm()) for j, d in S.items()); N0.append(e[len(e) // 2]); N1.append(e[-1])
    a0(eng, sl, [(r, ac) for r, ac in todo if 'reencode' not in ac], rid2row)
    for r in re:      # exact state -> codes with the quad phase the kernel will decode with (TT - 1); br184b's own 'reencode' uses the prefill's phase, wrong for 2-bit heads (br184q note)
        ia = torch.tensor([r], dtype=torch.long, device=eng.state_store.dev); keep = dict(d170.CUR)
        for j, d in S.items():
            d170.CUR.update(layer=j, t=int(d170.TT[j, r]) - 1, seed=int(d170.SB[r])); ls126._write(eng.state_store, {'S': {j: d}}, [ia])
            for n in b184.QN: d[n][r].zero_()
            d['mode'][r] = 1
        d170.CUR.update(keep)
    for r in re:
        e = [float((b184.eff_state(eng.state_store, d, j, [r])[0] - old[r, j]).norm() / old[r, j].norm()) for j, d in S.items()]; C.append(max(e)); C5.append(sorted(e)[len(e) // 2]); print(f'[brj193] row {r} state FP16 -> codec at token {len(sl.items[r]["_gen"])}: relative error per layer min {min(e):.3f} median {sorted(e)[len(e) // 2]:.3f} max {max(e):.3f}', flush=True)


EI.build = build; b184.apply_actions = acts
if __name__ == '__main__': BR.main(); print(f'[brj193] {len(C)} state conversions, worst relative error {max(C):.3f}, mean of row medians {sum(C5) / len(C5):.3f}; native codec at the prompt end: worst {max(N1):.3f}, mean of row medians {sum(N0) / len(N0):.3f}; steps {Q["n"]}', flush=True)
