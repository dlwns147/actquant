"""E-0126 arms: E-0100 arms100 rows + state-plan rows. Call pre(row) BEFORE importing engine98y (sets E126_SPLAN), add() after arms100 is importable.
  S20 / S30      = U4 KV + E-0121 plan_S20 / plan_S30 (GGA+PW, widths {2..16} + fp32 heads)
  K3S20 / K3S30  = U3 KV + the same state plans;  K2S20 = U2 + S20
  S5 / K3S5 / K2S5 / K / K2 / R ... = arms100 unchanged (E126_SPLAN unset -> gga_plan.pt)."""
import os, sys
R = os.environ.get('RLOOP', '/SSD/actquant_rloop/work/rloop') + '/experiments'
PD = os.environ.get('E126_PLANDIR', '')        # gs15: /SSD/actquant_rloop/E-0126/plans (copies; the gs15 rloop checkout has no E-0121 results)
PLANS = dict(S20=f'{R}/E-0121/results/plans/plan_S20.pt', S30=f'{R}/E-0121/results/plans/plan_S30.pt',
             J128L16=f'{R}/E-0121/results/anchors/plan_J128L16.pt', J96L8=f'{R}/E-0121/results/anchors/plan_J96L8.pt')
if PD: PLANS = {k: f'{PD}/' + v.rsplit('/', 1)[1] for k, v in PLANS.items()}
ROWS = {'S20': ('U4', 'S20'), 'S30': ('U4', 'S30'), 'K3S20': ('U3', 'S20'), 'K3S30': ('U3', 'S30'), 'K2S20': ('U2', 'S20'),
        'SJ128L16': ('U4', 'J128L16'), 'SJ96L8': ('U4', 'J96L8')}


def pre(row):
    if row in ROWS: os.environ['E126_SPLAN'] = PLANS[ROWS[row][1]]


def add():
    sys.path.insert(0, os.environ.get('E100C', '/SSD/actquant_rloop/work/rloop/experiments/E-0100/code'))
    import arms100
    for r, (kv, _) in ROWS.items(): arms100.ARMS[r] = (kv, None, 'S2_GGA_PW')
    return arms100
