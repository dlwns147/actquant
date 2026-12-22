"""CPU test of ana187s4 on synthetic br187s4 outputs with known effects (numpy only).
Generator: per text, EX log p(</think>) = -9 baseline, ~20 candidate positions at p ~ 0.05, the close c at p ~ 0.3; every other arm = EX + iid
N(0, 0.3) per position + its effect; the generating arm of a text gets +SEL at c (sampling selection: it emitted </think> there).
Scenarios (expected verdicts):
  local      Q9 delta = -0.5 at candidates and c, phase-0 extra -0.4, SEL 0.3, Q9x2 recovers half, Q9xH none, Q9fc forces phase 0 at c, dKL -0.01
             -> LOCAL, kl_blind, 2BIT, FC_HURTS, cand phase0-rest ~ -0.4, s_hat ~ 0.3, corrected ~ -0.54
  selection  no Q9 effect, SEL 0.3 -> SELECTION (raw D_close ~ -0.3, corrected ~ 0), attribution NEITHER, phase_causal NO
  null       no effect, SEL 0 -> NO_DEFICIT
usage: python3 code/test_ana187s4.py   (writes into a temp dir; exits 0 iff every check passes)"""
import os, sys, json, tempfile, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS_P = ('EX', 'HX', 'Q9', 'Q9x2', 'Q9xH', 'Q9fc'); ARMS_C = ('EX', 'HX', 'Q9')


def make_text(rng, n, c, setn, text, arms, sc, pair, capped=False):
    ex = np.full(n - 1, -9.0) + rng.normal(0, 0.2, n - 1)
    cand = rng.choice(np.arange(5, (c - 1 if c else n - 1) - 1), size=20, replace=False)
    ex[cand] = np.log(0.05)
    if c: ex[c - 1] = np.log(0.3)
    ph = np.arange(n - 1) % 9                       # natural Q9 phase before write i + 1 = i % 9
    rows = {}
    for a in arms:
        lp = ex.copy(); kl = np.zeros(n - 1); phase = np.full(n - 1, -1.0)
        if a != 'EX': lp = ex + rng.normal(0, 0.3, n - 1); kl = 0.02 + rng.normal(0, 0.002, n - 1)
        if a.startswith('Q9'):
            phase = ph.astype(float); kl = kl - sc['dkl']
            eff = np.zeros(n - 1); idx = list(cand) + ([c - 1] if c else [])
            d = sc['delta'] * (0.5 if a == 'Q9x2' else 1.0)
            eff[idx] = d; eff[idx] += sc['ph0'] * (ph[idx] == 0)
            if a == 'Q9fc' and c:
                phase[c - 1:] = (np.arange(c - 1, n - 1) - (c - 1)) % 9
                eff[c - 1] = d + sc['ph0']           # phase 0 at the close read
            lp = lp + eff
        gen = 'HX' if text == 'HX' else 'Q9'
        if a == gen and c: lp[c - 1] += sc['sel']
        A = np.zeros((n - 1, 9), np.float32)
        A[:, 1] = lp; A[:, 0] = np.where(np.arange(n - 1) == (c - 1 if c else -5), lp, -1.0); A[:, 2] = -5; A[:, 3] = 1.0; A[:, 4] = kl
        A[:, 5] = phase; A[:, 6] = 0; A[:, 7] = -0.1; A[:, 8] = 1.0
        g = f'{setn}{text[0].lower()}_{pair}'
        rows[f'{g}_{a}'] = (A, dict(rid=f'{g}_{a}', group=g, meta=dict(set=setn, pair=pair, text=text, task='zebra', arm=a, c=c, c_is_te=bool(c) and not capped,
                                                                             n=n, closed=not capped), complete=True, first_div=None, steps=n - 1))
    return rows


def build(d, sc, seed=0):
    rng = np.random.default_rng(seed); allrows = {}
    for i in range(36): allrows.update(make_text(rng, int(rng.integers(600, 1200)), int(rng.integers(300, 550)), 'P', 'HX', ARMS_P, sc, f'p{i}'))
    for i in range(20):
        for t in ('HX', 'Q9'): allrows.update(make_text(rng, int(rng.integers(600, 1200)), int(rng.integers(300, 550)), 'B', t, ARMS_C, sc, f'b{i}'))
    for i in range(16): allrows.update(make_text(rng, int(rng.integers(600, 1200)), int(rng.integers(300, 550)), 'M', 'Q9', ARMS_C, sc, f'm{i}'))
    for i in range(36): allrows.update(make_text(rng, 1200, None, 'O', 'Q9', ARMS_C, sc, f'p{i}', capped=True))
    ks = sorted(allrows); half = len(ks) // 2
    for nm, part in (('s4a_00', ks[:half]), ('s4b_00', ks[half:])):
        with open(f'{d}/{nm}.jsonl', 'w') as f:
            for k in part: f.write(json.dumps(allrows[k][1]) + '\n')
        np.savez_compressed(f'{d}/{nm}.jsonl.npz', **{k: allrows[k][0] for k in part})


def run(sc):
    d = tempfile.mkdtemp(); build(d, sc)
    p = subprocess.run([sys.executable, f'{HERE}/ana187s4.py', d, f'{d}/res.json'], capture_output=True, text=True)
    print(p.stdout[-2500:]); assert p.returncode == 0, p.stderr[-3000:]
    return json.load(open(f'{d}/res.json'))


def main():
    ok = True
    R = run(dict(delta=-0.5, ph0=-0.4, sel=0.3, dkl=0.01))
    v = R['verdict']; pr = R['primary']; sc_ = R['selection_control']
    chk = [('verdict LOCAL', v['closing'] == 'LOCAL'), ('kl_blind', v['kl_blind'] is True), ('attribution 2BIT', v['attribution'] == '2BIT'),
           ('FC_HURTS', v['phase_causal'] == 'FC_HURTS'), ('s_hat ~ 0.3', abs(sc_['s_hat']['m'] - 0.3) < 0.12),
           ('corrected ~ -0.54', abs(pr['d_close_corr']['m'] + 0.54) < 0.15), ('raw ~ -0.84', abs(pr['d_close']['m'] + 0.84) < 0.15),
           ('cand phase0-rest ~ -0.4', abs(R['phase']['cand_phase0_minus_rest']['m'] + 0.4) < 0.12), ('dKL ~ -0.01', abs(pr['dkl']['m'] + 0.01) < 0.002),
           ('Delta_x2 cand ~ +0.25', abs(R['interventions']['x2']['d_cand']['m'] - 0.25) < 0.06), ('Delta_xH cand ~ 0', abs(R['interventions']['xH']['d_cand']['m']) < 0.06), ('n P 36', R['n']['P'] == 36), ('B pairs 20', R['n']['B_pairs'] == 20),
           ('own: Q9 below EX at missed closes', R['own_text']['dmiss_0p01_Q9']['hi'] < 0)]
    R = run(dict(delta=0.0, ph0=0.0, sel=0.3, dkl=0.0))
    chk += [('selection: verdict SELECTION', R['verdict']['closing'] == 'SELECTION'), ('selection: corrected CI has 0', R['primary']['d_close_corr']['lo'] < 0 < R['primary']['d_close_corr']['hi']),
            ('selection: attribution NEITHER', R['verdict']['attribution'] == 'NEITHER'), ('selection: phase_causal NO', R['verdict']['phase_causal'] == 'NO'),
            ('selection: mirror > 0', R['mirror']['d_close']['lo'] > 0)]
    R = run(dict(delta=0.0, ph0=0.0, sel=0.0, dkl=0.0))
    chk += [('null: NO_DEFICIT', R['verdict']['closing'] == 'NO_DEFICIT')]
    for k, b in chk: print(('ok   ' if b else 'FAIL ') + k); ok &= bool(b)
    print('ALL PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


if __name__ == '__main__': main()
