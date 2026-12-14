"""E-0118 p6 known-answer checks on jsd118 outputs (reads the .json + .npz copies; numpy only, runs on the login node too).
  smoke <teacher.pt> <A0 student.pt> <other student.pt>...: A0 as student vs its own teacher -> JSD == 0 and NLL == -teacher token log-prob at every
        position, top-1 agreement 1; teacher: trace token inside its top-128 at > 99% of positions; every run: each position written once,
        forced tokens == trace, no preemption; others: JSD > 0 somewhere.
  pair <a.pt> <b.pt> [tol]: per-token |JSD_a - JSD_b| max <= tol (default 1e-6) at every position (KA: ALL32f@PK-schedule vs PK; PKref vs PK
        where the cap never binds).   (file arguments may be given as .pt; the .json / .npz next to them are read)"""
import sys, json
import numpy as np
def load(f):
    b = f[:-3] if f.endswith('.pt') else f; i = json.load(open(b + '.json')); z = dict(np.load(b + '.npz')); z.update(i)
    ii = i['info']; assert ii['count_not_one'] == 0 and ii['n_token_mismatch'] == 0 and ii['preempted'] == 0, (f, ii['count_not_one'], ii['n_token_mismatch'], ii['preempted'])
    return z
mode = sys.argv[1]; ok = True
if mode == 'smoke':
    T = load(sys.argv[2]); A = load(sys.argv[3]); ti = T['info']
    print('teacher', json.dumps({k: ti.get(k) for k in ('N', 'sec', 'proc_sec', 'gpu', 'tail_mass_mean', 'tail_mass_p99', 'trace_tok_in_topK', 'trace_tok_rank_le20', 'trace_nll_mean', 'reach')}))
    z = float(np.abs(A['jsd']).max()); dn = float(np.abs(A['nll'] + T['tok_lp']).max()); t1 = float(A['top1'].mean())
    print('A0-as-student: max|JSD|', z, 'max|NLL + teacher tok_lp|', dn, 'top1', t1); ok &= z == 0.0 and dn == 0.0 and t1 == 1.0
    ok &= ti['trace_tok_in_topK'] > 0.99
    for f in sys.argv[4:]:
        S = load(f); si = S['info']; print(f.split('/')[-1], 'jsd_mean', si['jsd_mean'], 'max', float(S['jsd'].max()), 'nll_mean', si['nll_mean'], 'top1', si['top1_mean'], 'sec', round(si['sec'], 1), 'proc_sec', round(si['proc_sec'], 1), 's32', si.get('s32'))
        ok &= float(S['jsd'].max()) > 0
elif mode == 'pair':
    A = load(sys.argv[2]); B = load(sys.argv[3]); tol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6
    assert A['ids'] == B['ids'] and A['lens'] == B['lens']
    d = np.abs(A['jsd'] - B['jsd']); dn = np.abs(A['nll'] - B['nll'])
    print('pair', sys.argv[2].split('/')[-1], sys.argv[3].split('/')[-1], 'max|dJSD|', float(d.max()), 'positions > tol', int((d > tol).sum()), '/', d.size,
          'max|dNLL|', float(dn.max()), 'bit-equal JSD', bool(np.array_equal(A['jsd'], B['jsd'])), 'jsd means', float(A['jsd'].mean()), float(B['jsd'].mean()))
    ok &= float(d.max()) <= tol
print('CHECK', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 4)
