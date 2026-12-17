"""usage: mktags76.py <stage> <width list comma> [headfile]  (container, cwd E-0128): p76/tags/<stage>_L<j>.txt with S_<j>_<h>_<w> for all 32 heads (or the heads in headfile 'j h' lines), widths in the list."""
import sys
st = sys.argv[1]; ws = [int(x) for x in sys.argv[2].split(',')]
hs = [tuple(map(int, l.split())) for l in open(sys.argv[3]) if l.strip()] if len(sys.argv) > 3 else [(j, h) for j in range(24) for h in range(32)]
for j in range(24):
    t = [f'S_{j}_{h}_{w}' for (jj, h) in hs if jj == j for w in ws]
    if t: open(f'p76/tags/{st}_L{j}.txt', 'w').write('\n'.join(t) + '\n')
