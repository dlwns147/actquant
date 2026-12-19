"""E-0126 arms: E-0100 arms100 rows + state-plan rows. Call pre(row) BEFORE importing engine98y (sets E126_SPLAN), add() after arms100 is importable.
  S20 / S30      = U4 KV + E-0121 plan_S20 / plan_S30 (GGA+PW, widths {2..16} + fp32 heads)
  K3S20 / K3S30  = U3 KV + the same state plans;  K2S20 = U2 + S20
  S5 / K3S5 / K2S5 / K / K2 / R ... = arms100 unchanged (E126_SPLAN unset -> gga_plan.pt).
p3 (kvh126, KV widths per attention layer x KV head x K/V; env E126_KVH=1 set by pre()):
  JK128L16 = E-0121/E-0124 joint plan M128_L16384 (JNT): KV map kv_J128L16.json + state plan_J128L16
  JK96L8   = joint plan M96_L8192: kv_J96L8.json + plan_J96L8
  HU4 / HU3 / HU2 = U4 / U3 / U2 KV in the per-head layout (oracle rows: must equal R / K / K2 bitwise), fp32 state"""
import os, sys
R = os.environ.get('RLOOP', '/SSD/actquant_rloop/work/rloop') + '/experiments'
PD = os.environ.get('E126_PLANDIR', '')        # gs15: /SSD/actquant_rloop/E-0126/plans (copies; the gs15 rloop checkout has no E-0121 results)
PLANS = dict(S20=f'{R}/E-0121/results/plans/plan_S20.pt', S30=f'{R}/E-0121/results/plans/plan_S30.pt', F32=f'{R}/E-0121/results/plans/plan_F32.pt',
             J128L16=f'{R}/E-0121/results/anchors/plan_J128L16.pt', J96L8=f'{R}/E-0121/results/anchors/plan_J96L8.pt',
             A7=f'{R}/E-0136/plans2/plan_A7.pt', DB7=f'{R}/E-0159/plans/plan_DB7.pt', HX1017=f'{R}/E-0159/plans/plan_HX1017.pt', pa=f'{R}/E-0159/plans/plan_a.pt', pb=f'{R}/E-0159/plans/plan_b.pt', pc=f'{R}/E-0159/plans/plan_c.pt', pd=f'{R}/E-0159/plans/plan_d.pt', P7G=f'{R}/E-0159/plans/plan_G7.pt', G7=f'{R}/E-0136/plans2/plan_G7.pt', A12=f'{R}/E-0136/plans2/plan_A12.pt', G12=f'{R}/E-0136/plans2/plan_G12.pt')   # p11: E-0136 p2 plans (gs15 copies in E126_PLANDIR)
if PD: PLANS = {k: f'{PD}/' + v.rsplit('/', 1)[1] for k, v in PLANS.items()}
ROWS = {'S20': ('U4', 'S20'), 'S30': ('U4', 'S30'), 'K3S20': ('U3', 'S20'), 'K3S30': ('U3', 'S30'), 'K2S20': ('U2', 'S20'), 'K3F32': ('U3', 'F32'),
        'SJ128L16': ('U4', 'J128L16'), 'SJ96L8': ('U4', 'J96L8'),
        'K3A7': ('U3', 'A7'), 'K3DB7': ('U3', 'DB7'), 'K3HX1017': ('U3', 'HX1017'), 'K3a': ('U3', 'pa'), 'K3b': ('U3', 'pb'), 'K3c': ('U3', 'pc'), 'K3d': ('U3', 'pd'), 'K3G7c': ('U3', 'P7G'), 'K3G7': ('U3', 'G7'), 'K3A12': ('U3', 'A12'), 'K3G12': ('U3', 'G12')}   # p11
KVJ = dict(J128L16=f'{R}/E-0121/results/anchors/joint121_plans/kv_J128L16.json', J96L8=f'{R}/E-0121/results/anchors/joint121_plans/kv_J96L8.json')
if PD: KVJ = {k: f'{PD}/' + v.rsplit('/', 1)[1] for k, v in KVJ.items()}
KROWS = {'JK128L16': ('KH:' + KVJ['J128L16'], 'J128L16'), 'JK96L8': ('KH:' + KVJ['J96L8'], 'J96L8')}
HROWS = {'HU4': 'U4', 'HU3': 'U3', 'HU2': 'U2'}


def pre(row):
    if row in ROWS: os.environ['E126_SPLAN'] = PLANS[ROWS[row][1]]
    if row in KROWS: os.environ['E126_SPLAN'] = PLANS[KROWS[row][1]]; os.environ['E126_KVH'] = '1'
    if row in HROWS: os.environ['E126_KVH'] = '1'; os.environ['E126_KVH_FORCE'] = '1'


def add():
    sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
    import arms100
    for r, (kv, _) in ROWS.items(): arms100.ARMS[r] = (kv, None, 'S2_GGA_PW')
    for r, (kv, _) in KROWS.items(): arms100.ARMS[r] = (kv, None, 'S2_GGA_PW')
    for r, kv in HROWS.items(): arms100.ARMS[r] = (kv, None, None)
    if os.environ.get('E126_KVH') == '1': import kvh126   # noqa: F401  (after engine98y)
    if os.environ.get('E126_PACK', '1') == '1': import pack126   # noqa: F401  (p4: batched KV flush; after kvh126)
    if os.environ.get('E126_CONV', '1') == '1': import convk126   # noqa: F401  (p4: one-launch causal_conv1d_update)
    if os.environ.get('E126_PRETEST') == '1' or os.environ.get('E126_VJ', '1') == '1' or os.environ.get('E126_BP', '1') == '1': import pre126   # noqa: F401  (p7: vectorised state join, batched refill prefill, oracle)
    if os.environ.get('E126_LS', '0') != '0': import ls126; ls126.install()   # p10: K3-LS20 (late switch fp32 -> S plan; after pre126's join)
    if os.environ.get('E126_ATTC', '1') == '1': import attn126c; attn126c.mod(); attn126c.install()   # p8: CUDA split attention (after kvh126 / pre126)
    if os.environ.get('E126_TIM') == '1': import tim126   # noqa: F401  (p7 probe)
    return arms100
