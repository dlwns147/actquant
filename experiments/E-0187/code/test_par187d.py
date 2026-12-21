"""CPU tests of the par187d / cmplsm187 helpers (no engine, no GPU): helper functions are taken from par187d.py by AST (its imports need the engine).
(1) by_width: per-width rel and max-head rel equal a direct computation; (2) code_mismatch: fractions per width on planted byte differences;
(3) the input tie writes through the views the hook reads (t.view(m, -1)[dst].copy_ -> t.view(m, Hk, K)[dst] equal), and leaves src untouched;
(4) cmplsm187: identical dumps -> bitwise_equal_steps = n, KL 0; a perturbed step and a token divergence are reported at the right step."""
import ast, sys, os, json, subprocess, tempfile, torch
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'par187d.py')).read(); tree = ast.parse(src)
ns = dict(torch=torch)
for n in tree.body:
    if isinstance(n, ast.FunctionDef) and n.name in ('by_width', 'code_mismatch'):
        exec(compile(ast.Module([n], []), 'par187d', 'exec'), ns)
ok = []


class Lay:
    def __init__(s, bits):
        s.heads = []; co = 0
        for b in bits:
            nb = 128 * 128 * b // 8; s.heads.append((b, co, 0, nb, 0)); co += nb
        s.NB = co; s.H = len(bits)


g = torch.Generator().manual_seed(0)
bits = [2, 2, 3, 4, 6, 8, 2, 4]; L = Lay(bits)
S = torch.randn(8, 128, 128, generator=g); dS = torch.randn(8, 128, 128, generator=g) * torch.tensor([1e-3 * (h + 1) for h in range(8)])[:, None, None]
w, mh = ns['by_width'](L, dS, S)
for b in set(bits):
    hs = [h for h in range(8) if bits[h] == b]
    ref = (sum(float(dS[h].pow(2).sum()) for h in hs) / sum(float(S[h].pow(2).sum()) for h in hs)) ** 0.5
    ok.append(('by_width', b, abs(w[str(b)] - ref) <= 1e-6 * ref))
refmh = max(float(dS[h].norm() / S[h].norm()) for h in range(8)); ok.append(('maxhead', abs(mh - refmh) <= 1e-6 * refmh))
d = dict(codes=torch.randint(0, 256, (3, L.NB), dtype=torch.uint8, generator=g))
d['codes'][1] = d['codes'][0]; b0, co0, _, nb0, _ = L.heads[2]; d['codes'][1, co0:co0 + 100] ^= 1     # 100 bytes of the 3-bit head
cm = ns['code_mismatch'](L, d, 0, 1)
ok.append(('code_mm_3', abs(cm['3'] - 100 / nb0) < 1e-12)); ok.append(('code_mm_others', all(v == 0 for k, v in cm.items() if k != '3')))
m, Hk = 4, 16
qc = torch.randn(m, Hk * 128, generator=g).bfloat16(); q0 = qc.clone()
tv = qc.view(m, -1); tv[3].copy_(tv[1])
ok.append(('tie_view', torch.equal(qc.view(m, Hk, 128)[3], q0.view(m, Hk, 128)[1]) and torch.equal(qc[1], q0[1]) and torch.equal(qc[0], q0[0])))
# cmplsm187
with tempfile.TemporaryDirectory() as td:
    lsm = torch.log_softmax(torch.randn(2, 6, 50, generator=g), -1)
    gen = [[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7]]
    def dump(name, l, gg):
        torch.save(dict(lsm=l.half(), rids=['a', 'b'], arm='Q9'), f'{td}/{name}.pt')
        with open(f'{td}/{name}.jsonl', 'w') as f:
            for rid, x in zip(['a', 'b'], gg): f.write(json.dumps(dict(rid=rid, gen=x)) + '\n')
    l2 = lsm.clone(); l2[0, 3] = torch.log_softmax(l2[0, 3] + 0.5 * torch.randn(50, generator=g), -1)
    g2 = [list(gen[0]), [1, 2, 3, 9, 5, 6, 7]]
    dump('A', lsm, gen); dump('B', lsm, gen); dump('C', l2, g2)
    py = sys.executable; cm_ = os.path.join(HERE, 'cmplsm187.py')
    subprocess.run([py, cm_, f'{td}/A.pt', f'{td}/A.jsonl', f'{td}/B.pt', f'{td}/B.jsonl', f'{td}/ab.json'], check=True, capture_output=True)
    subprocess.run([py, cm_, f'{td}/A.pt', f'{td}/A.jsonl', f'{td}/C.pt', f'{td}/C.jsonl', f'{td}/ac.json'], check=True, capture_output=True)
    ab = json.load(open(f'{td}/ab.json'))['rows']; ac = json.load(open(f'{td}/ac.json'))['rows']
    ok.append(('cmp_identical', all(v['bitwise_equal_steps'] == 6 and v['first_token_divergence'] is None and abs(v['kl_mean']) < 1e-9 for v in ab.values())))
    ok.append(('cmp_perturbed_step', ac['a']['bitwise_equal_steps'] == 5 and ac['a']['argmax_step_all'] == 4 and ac['a']['kl_max'] > 1e-3))
    ok.append(('cmp_divergence', ac['b']['first_token_divergence'] == 3 and ac['b']['steps_compared'] == 3))
for t in ok: print('ok ' if t[-1] else 'FAIL', t[:-1])
print('ALL PASS' if all(t[-1] for t in ok) else 'SOME FAIL'); sys.exit(0 if all(t[-1] for t in ok) else 1)
