"""recinfo70.py: what the recorded histories (E-0187/out/rec) hold: writes, start count, plan, widths of layers 8-15 under the record's plan and under F1"""
import glob, os, torch
A = '/SSD/actquant_rloop/'; F = torch.load(A + 'E-0194/F1.pt', map_location='cpu', weights_only=False)['plan']; ks = sorted(F); print('F1 layers', ks, 'fields', [getattr(x, 'shape', type(x)) for x in F[ks[0]]])
for i, f in enumerate(sorted(glob.glob(A + 'E-0187/out/rec/*.pt'))):
    R = torch.load(f, map_location='cpu', weights_only=False, mmap=True)
    if i == 0:
        print({k: (type(v).__name__, getattr(v, 'shape', None) if hasattr(v, 'shape') else (v if isinstance(v, (int, str, float)) else len(v))) for k, v in R.items()}); print({k: v.shape for k, v in R['inputs'].items()}); print({k: getattr(v, 'shape', v) for k, v in R['init'][0].items()}); print({k: getattr(v, 'shape', v) for k, v in R['layers'][0].items()})
        for n, B in (('record', [[int(b) for b in R['layers'][j]['bits']] for j in range(24)]), ('F1', [[int(b) for b in F[k][0]] for k in ks])): print(n, 'layers 8-15', {b: sum(r.count(b) for r in B[8:16]) for b in (2, 3, 4, 6, 8)}, 'all', {b: sum(r.count(b) for r in B) for b in (2, 3, 4, 6, 8)})
        print('w equal', [bool(torch.allclose(R['layers'][j]['w'].float(), torch.as_tensor(F[ks[j]][1]).float())) for j in (0, 8, 15)] if len(F[ks[0]]) > 1 else None)
    print(os.path.basename(f)[4:], R['rid'], R['T'], R['init'][0]['TT0'], end=' ; ')
