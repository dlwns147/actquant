"""E-0169 p3: the forecasts' frame (numbers copied from the fixed text and E-0168 p4 / result.md; nothing from this trial's verdict). Writes results/lock/forecast_frame169.json.
Arms: G7, DB7, SHAM (E-0168 A1sham), RS (E-0168 B1), A1, A1c, B1, B1c.   orders: lower score = predicted better.
 eq8     : additive Eq. 8 error (E-0168 forecast.json orders.eq8; B1 and B1c keep the DB7 widths -> same value as DB7 = prediction ties; A1 / A1c take the Eq. 8 value of the plan p2 selects -> filled in at lock)
 a1      : A.md forecast  (MATH accuracy forecast, the better the lower: -acc)       b1 : B.md forecast
 rival_a : 'early search dominates': A1 = A1c = DB7                                     rival_b : 'cause wrong': B1 = B1c = DB7 + 1.25 pp (midpoint of 0-2.5)
 also 'prior_only' = the four measured arms alone (no information on the new arms: new arms tied at DB7).
MATH accuracies of the four measured arms: E-0168 p4 table (G7 25.43, DB7 53.23, SHAM 55.75, RS 54.62); Zebra 29.12 / 66.85 / 67.77 / 68.59; RULER 91.17 / 91.28 / 91.33 / 91.17."""
import json, sys
meas = dict(math=dict(G7=25.43, DB7=53.23, SHAM=55.75, RS=54.62), zebra=dict(G7=29.12, DB7=66.85, SHAM=67.77, RS=68.59), ruler=dict(G7=91.17, DB7=91.28, SHAM=91.33, RS=91.17),
            math_capped=dict(G7=73.92, DB7=45.00, SHAM=42.42, RS=43.28), zebra_capped=dict(G7=60.35, DB7=30.13, SHAM=29.12, RS=28.48))
F = dict(meas)
# A.md and B.md forecasts (fixed text, Prediction / Remedy sections)
A_math, A_zebra, A_ruler = (55.3, 3.0), (68.0, 4.0), (91.0, 1.0); A_ctl_math, A_ctl_zebra = 54.2, 67.4      # control under C1 (half the conditional gain)
B_math, B_zebra = (59.0, 4.0), (75.0, 5.0)
F['pred_acc'] = dict(math=dict(A1=list(A_math), B1=list(B_math)), zebra=dict(A1=list(A_zebra), B1=list(B_zebra)), ruler=dict(A1=list(A_ruler)))
F['pred_other'] = dict(A1c_C1=dict(math=A_ctl_math, zebra=A_ctl_zebra), A_rival=dict(A1='DB7 value', A1c='DB7 value', math=53.2, zebra=66.9), B_rival=dict(B1c_and_B1='DB7 + 0..2.5 pp', math=[53.23, 55.73], zebra=[66.85, 69.35]),
                       ordering_error_A1=[0.20, 0.10], B_cap_share='>= 5 pp below DB7 (B1)', A_falsifier='A1-A1c simultaneous upper < +1 pp MATH and ordering not improved', B_falsifier='B1-B1c simultaneous upper < +2 pp MATH or cap share not >= 3 pp below the control')
mathp = dict(meas['math']); mathp.update(A1=A_math[0], A1c=A_ctl_math, B1=B_math[0], B1c=meas['math']['DB7'] + 1.25)
F['orders'] = dict(
    eq8=dict(G7=12.625000920593152, DB7=1.868070085594301, SHAM=1.911314367569153, RS=1.8689469589154195, B1=1.868070085594301, B1c=1.868070085594301),   # A1, A1c: fill with the Eq. 8 value of the p2-selected plans at lock
    a1={a: -v for a, v in dict(meas['math'], A1=A_math[0], A1c=A_ctl_math, B1=meas['math']['DB7'], B1c=meas['math']['DB7']).items()},
    b1={a: -v for a, v in dict(meas['math'], A1=meas['math']['DB7'], A1c=meas['math']['DB7'], B1=B_math[0], B1c=meas['math']['DB7'] + 1.25).items()},
    rival_a={a: -v for a, v in dict(meas['math'], A1=meas['math']['DB7'], A1c=meas['math']['DB7'], B1=meas['math']['DB7'], B1c=meas['math']['DB7']).items()},
    rival_b={a: -v for a, v in dict(meas['math'], A1=meas['math']['DB7'], A1c=meas['math']['DB7'], B1=meas['math']['DB7'] + 1.25, B1c=meas['math']['DB7'] + 1.25).items()},
    prior_only={a: -v for a, v in dict(meas['math'], A1=meas['math']['DB7'], A1c=meas['math']['DB7'], B1=meas['math']['DB7'], B1c=meas['math']['DB7']).items()})
F['todo_at_lock'] = ['eq8 for A1 and A1c from the plans p2 selects (candidate table of E-0167/E-0159 Eq. 8 values)', 'arm names and plan files of the carry arms from p1', 'freeze (sha256) before any verdict row is opened']
F['note'] = 'a1 / b1 orders use the MATH accuracy forecast of the remedy and DB7 for the other remedy (no information); both are applied to MATH and to Zebra (the same ordering claim). rival_* are the registered rivals.'
json.dump(F, open(sys.argv[1], 'w'), indent=1); print('written', sys.argv[1])
