"""E-0116 analyzer boundary tests (synthetic rows; 1086 ids x 3 seeds = 3,258 pairs). Run: python -m pytest -q tests/test_verdict116.py"""
import copy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))
import verdict116 as V

N = 1086
IDS = [f'math|{i}' for i in range(N)]
CURVE_OFF = ('snap_b2', 'snap_b4', 'snap_b8', 'snap_b16', 'rkv_b3')


def a0(i):                                         # bins: items 0..99 -> 12-16K, 100..399 -> 8-12K, rest <8K
    return 13000 if i < 100 else (9000 if i < 400 else 4000)


def base(pk_val=0.0):
    pk = [dict(set='pm', arm='PK', id=x, k=k, value=pk_val, hit_cap=False, n_gen=5000, n_in=100, preempted=0) for x in IDS for k in range(3)]
    cov = {x: dict(a0_len=a0(i), set='pm') for i, x in enumerate(IDS)}
    return pk, cov


def new_rows(arm, wins=(), losses=(), seeds=(0, 1, 2), pk_val=0.0):
    """wins / losses: list of (item index, k) where new = PK +- 1 (PK value pk_val; a loss needs pk_val = 1 there -> handled via pk override)."""
    W, L = set(wins), set(losses); out = []
    for i, x in enumerate(IDS):
        for k in seeds:
            v = pk_val + (1.0 if (i, k) in W else 0.0) - (1.0 if (i, k) in L else 0.0)
            out.append(dict(arm=arm, id=x, k=k, value=v, hit_cap=False, n_gen=5000, n_in=100, preempted=0, cap=16384))
    return out


def curve_flat():
    return [r for arm in CURVE_OFF for r in new_rows(arm, seeds=(0,))]


def spread(n, start=400):                          # n distinct pairs, spread over <8K items, one per (item, k)
    return [(start + j // 3, j % 3) for j in range(n)]


AUD = dict(clean=True)


def test_66_net_wins_kill():
    pk, cov = base()
    r = V.analyze(pk, cov, new_rows('snap_b3', wins=spread(66)) + curve_flat(), audit=AUD)
    assert r['primary']['net_wins'] == 66 and r['primary']['n_pairs'] == 3258
    assert abs(r['primary']['d'] - 66 / 3258) < 1e-15 and r['primary']['d'] < 0.0205
    assert r['decision'] == 'KILL', r['decision']


def test_67_net_wins_win():
    pk, cov = base()
    r = V.analyze(pk, cov, new_rows('snap_b3', wins=spread(67)) + curve_flat(), audit=AUD)
    assert r['primary']['d_exact'] == '67/3258' and r['primary']['d'] >= 0.0205
    assert r['primary']['se'] <= V.SE_LIMIT
    assert r['decision'] == 'WIN', (r['decision'], r.get('guards_failed'))


def test_67_wins_without_audit_not_advanced():
    pk, cov = base()
    r = V.analyze(pk, cov, new_rows('snap_b3', wins=spread(67)) + curve_flat(), audit=None)
    assert r['decision'] == 'not_advanced' and 'byte audit record missing' in r['guards_failed']


def test_missing_pair_no_verdict():
    pk, cov = base()
    rows = new_rows('snap_b3', wins=spread(67)) + curve_flat()
    rows = [r for r in rows if not (r['arm'] == 'snap_b3' and r['id'] == 'math|5' and r['k'] == 2)]
    r = V.analyze(pk, cov, rows, audit=AUD)
    assert r['status'] == 'no_verdict' and r['decision'] is None
    assert r['primary_missing_pairs'] == [dict(id='math|5', k=2, why='no_new_row')]


def test_review_example_omitted_pk_success_no_verdict():
    """review 1 issue 5: 67 / 3,257 must not become a WIN by dropping one PK-only success."""
    pk, cov = base()
    pk[0]['value'] = 1.0                               # math|0 k0: PK success
    rows = new_rows('snap_b3', wins=spread(67)) + curve_flat()
    rows = [r for r in rows if not (r['arm'] == 'snap_b3' and r['id'] == 'math|0' and r['k'] == 0)]
    r = V.analyze(pk, cov, rows, audit=AUD)
    assert r['status'] == 'no_verdict'


def test_preempted_row_is_missing():
    pk, cov = base()
    rows = new_rows('snap_b3', wins=spread(67)) + curve_flat()
    rows[10]['preempted'] = 1
    r = V.analyze(pk, cov, rows, audit=AUD)
    assert r['status'] == 'no_verdict' and r['primary_missing_pairs'][0]['why'] == 'preempted'


def test_duplicate_row_raises():
    pk, cov = base()
    rows = new_rows('snap_b3') + curve_flat(); rows.append(copy.deepcopy(rows[0]))
    try: V.analyze(pk, cov, rows, audit=AUD); assert False
    except V.JoinError: pass


def test_bin_losing_10_of_300_not_advanced():
    """67 net wins overall, but the 12-16K bin (100 items = 300 pairs) has 10 net losses (-3.33 points) -> WIN not advanced."""
    pk, cov = base()
    for r in pk:                                       # PK correct on the 10 bin pairs that the new arm loses
        i = int(r['id'].split('|')[1])
        if i < 10 and r['k'] == 0: r['value'] = 1.0
    losses = [(i, 0) for i in range(10)]
    rows = new_rows('snap_b3', wins=spread(77), losses=losses) + curve_flat()
    for r in rows:                                     # new arm: 0 on the loss pairs (pk 1 -> diff -1); others pk 0
        i = int(r['id'].split('|')[1])
        if r['arm'] == 'snap_b3' and i < 10 and r['k'] == 0: r['value'] = 0.0
    r = V.analyze(pk, cov, rows, audit=AUD)
    assert r['primary']['net_wins'] == 67 and r['primary']['d'] >= 0.0205
    assert r['bins']['12-16K']['n_items'] == 100 and abs(r['bins']['12-16K']['d'] - (-10 / 300)) < 1e-12
    assert r['decision'] == 'not_advanced' and any('12-16K' in g for g in r['guards_failed'])


def test_se_above_limit_precision_limited():
    """67 net wins with heavy discordance (wins and losses on many pairs) -> SE > 1.246 pt -> precision-limited, even though d >= 2.05."""
    pk, cov = base()
    # whole items move together (item-level discordance): 400 items win on all 3 seeds, 378 items lose on all 3, one extra single win
    W = [(i, k) for i in range(400) for k in range(3)] + [(1000, 0)]
    Lset = [(i, k) for i in range(400, 778) for k in range(3)]
    for r in pk:
        if (int(r['id'].split('|')[1]), r['k']) in set(Lset): r['value'] = 1.0
    rows = new_rows('snap_b3', wins=W) + curve_flat()
    Ls = set(Lset)
    for r in rows:
        if r['arm'] == 'snap_b3' and (int(r['id'].split('|')[1]), r['k']) in Ls: r['value'] = 0.0
    r = V.analyze(pk, cov, rows, audit=AUD)
    assert r['primary']['net_wins'] == 67
    assert r['primary']['se'] > V.SE_LIMIT, r['primary']['se']
    assert r['decision'] == 'precision_limited'


def test_holm_positive_curve_under_kill():
    """primary 66 net wins -> KILL; curve b4 +200 net wins at seed 0 (Holm-positive) -> 'that recipe open', KILL stands."""
    pk, cov = base()
    rows = new_rows('snap_b3', wins=spread(66))
    for arm in CURVE_OFF:
        rows += new_rows(arm, wins=([(i, 0) for i in range(400, 600)] if arm == 'snap_b4' else []), seeds=(0,))
    r = V.analyze(pk, cov, rows, audit=AUD)
    assert r['decision'] == 'KILL'
    assert r['open_recipes'] == ['snap_b4'] and r['curve']['snap_b4']['holm_reject'] and r['curve']['snap_b4']['lb_at_holm_level'] > 0
    assert 'recipes open' in r['action'] and 'retires only calibrated SnapKV-D b3' in r['action']
    assert not any(r['curve'][a]['holm_reject'] for a in CURVE_OFF if a != 'snap_b4')


def test_curve_incomplete_flagged_kill_unchanged():
    pk, cov = base()
    rows = new_rows('snap_b3', wins=spread(66)) + [r for r in curve_flat() if not (r['arm'] == 'rkv_b3' and r['id'] == 'math|1')]
    r = V.analyze(pk, cov, rows, audit=AUD)
    assert r['decision'] == 'KILL' and r['curve_incomplete'] == ['rkv_b3'] and r['curve']['rkv_b3']['holm_p'] == 1.0


def test_holm_procedure():
    rej, adj, lev = V.holm([0.001, 0.04, 0.012, 0.3, 0.02])
    assert rej == [True, False, True, False, False]       # 0.001 <= .01, 0.012 <= .0125, 0.02 > .0167 -> stop
    assert abs(adj[0] - 0.005) < 1e-12 and abs(adj[2] - 0.048) < 1e-12


def test_missing_covariate_no_verdict():
    pk, cov = base(); del cov['math|7']
    r = V.analyze(pk, cov, new_rows('snap_b3', wins=spread(67)) + curve_flat(), audit=AUD)
    assert r['status'] == 'no_verdict' and 'a0_len' in r['reason']


def test_run113_row_names_join():
    """run113 rows (arm 'EV3snap_audit', b, scorer, score115-style 'correct') map to snap_b3 / curve names."""
    pk, cov = base()
    rows = []
    for r in new_rows('snap_b3', wins=spread(67)) + curve_flat():
        b, sc = (int(r['arm'].split('_b')[1]), r['arm'].split('_b')[0])
        q = dict(r, arm=f'EV{b}{sc}_audit', b=b, scorer=sc, correct=r['value']); del q['value']; rows.append(q)
    r = V.analyze(pk, cov, rows, audit=AUD)
    assert r['decision'] == 'WIN' and r['primary']['net_wins'] == 67 and all(r['curve'][a]['complete'] for a in CURVE_OFF)
