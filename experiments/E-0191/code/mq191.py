"""mq191.py: review 1223-1545 D2, CPU only. One write's error e on the matrix part M (what the re-encode was asked to store) and the queue part Q = U - M: e ~ a M + b Q, fitted on half of the texts and scored on the other, against e ~ gamma U and e ~ a M; and does the geometry predict the failed first trim (slope 0.97 -> 0.72)? gm_PLAN.jsonl.gain.npz"""
import numpy as np, sys, os
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/rep/'
for p in sys.argv[1:]:
    z = np.load(D + f'gm_{p}.jsonl.gain.npz'); a = z['acc'].sum(3); m = z['mat']
    def mom(ix): x, y = a[ix].sum(0), m[ix].sum(0); eU, UU, ee = x[..., 0], x[..., 1], x[..., 2]; eM, MM, MU = y[..., 0], y[..., 1], y[..., 2]; return eU, UU, ee, eM, MM, MU, eU - eM, UU - 2 * MU + MM, MU - MM
    H = [mom(np.arange(i, len(a), 2)) for i in (0, 1)]; al = mom(np.arange(len(a))); r = dict(U=0., M=0., MQ=0.); ab = []
    for i in (0, 1):
        eU, UU, ee, eM, MM, MU, eQ, QQ, MQ = H[i]; g, k = eU / UU, eM / np.maximum(MM, 1e-30); det = MM * QQ - MQ ** 2; ok = det > 1e-6 * MM * QQ; A = np.where(ok, (eM * QQ - eQ * MQ) / np.where(ok, det, 1), 0); B = np.where(ok, (eQ * MM - eM * MQ) / np.where(ok, det, 1), 0); ab.append((A, B)); t = H[1 - i]
        r['U'] = r['U'] + 2 * g * t[0] - g * g * t[1]; r['M'] = r['M'] + 2 * k * t[3] - k * k * t[4]; r['MQ'] = r['MQ'] + 2 * (A * t[3] + B * t[6]) - (A * A * t[4] + 2 * A * B * t[8] + B * B * t[7])
    eU, UU, ee, eM, MM, MU = al[:6]; g = eU / UU; act = ee > 1e-9 * UU; print('##', p, 'held-out share of |e|^2, %, median over heads:', {k: round(float(100 * np.median((v / ee)[act])), 3) for k, v in r.items()}, 'a, b median', [round(float(np.median((ab[0][i] + ab[1][i])[act] / 2)), 4) for i in (0, 1)], '|b|/|a| median', round(float(np.median(np.abs(ab[0][1] + ab[1][1])[act] / np.maximum(np.abs(ab[0][0] + ab[1][0])[act], 1e-9))), 3))
    pr = (g + (1 / (1 + g) - 1) * MU / UU); print('   first trim predicted: slope of the new gain on the old', round(float(np.polyfit(g.ravel(), pr.ravel(), 1)[0]), 3), ' gamma_U predicted by a <M,U>/<U,U>: corr', round(float(np.corrcoef((eM / np.maximum(MM, 1e-30) * MU / UU).ravel(), g.ravel())[0, 1]), 4), 'slope', round(float(np.polyfit(g.ravel(), (eM / np.maximum(MM, 1e-30) * MU / UU).ravel(), 1)[0]), 3))
    print('   |M|^2/|U|^2 layer median', np.round(np.median(MM / UU, 1), 2).tolist()); print('   matrix gain layer median', np.round(np.median(eM / np.maximum(MM, 1e-30), 1), 3).tolist())
