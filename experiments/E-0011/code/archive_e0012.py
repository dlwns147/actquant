"""E-0011 audit fix 1: freeze the exact E-0012 inputs used by the secondary discordance comparison.
Copies E-0012/results/manifest.json and E-0012/results/raw/{knap,s0le}_<budget>.jsonl into
E-0011/results/e0012_inputs/ and writes SHA256SUMS. analyze.py reads only these archived copies and checks the hashes.
Usage: python archive_e0012.py <E-0012/results> <E-0011/results>"""
import glob, hashlib, os, shutil, sys
SRC, R = sys.argv[1], sys.argv[2]
DST = os.path.join(R, 'e0012_inputs'); os.makedirs(DST, exist_ok=True)
files = [os.path.join(SRC, 'manifest.json')] + [os.path.join(SRC, 'raw', f'{a}_{b}.jsonl') for a in ('knap', 's0le')
                                                for b in ('4.548', '5.155', '5.357', '5.762')]
lines = []
for f in files:
    assert os.path.exists(f), f
    d = os.path.join(DST, os.path.basename(f)); shutil.copy2(f, d)
    h = hashlib.sha256(open(d, 'rb').read()).hexdigest(); assert h == hashlib.sha256(open(f, 'rb').read()).hexdigest()
    lines.append(f'{h}  {os.path.basename(f)}')
open(os.path.join(DST, 'SHA256SUMS'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
