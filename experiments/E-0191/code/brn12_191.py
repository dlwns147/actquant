"""brn12_191.py: the law of one write re-measured ON the compensated codec (step 17c). = brn11_191.py (step 10b; its source is run unchanged but for ONE expression) on the engine patched by
cmp191.py. brn11 reads the encoder's target from the kernel scratch; with the compensation the scratch holds the command X', so the target is read from cmp191's copy of the scratch taken between the
deployed launch and comp: the TRUE T (= what an exact write would store). M0, D = A - M0, E = T - A and em = stored - T are then brn11's, against the true T; output OUT.gain.npz in the same
format (gram [pairs, layers, heads, 4, 4]). In a sampled step the twin T and the exact row X are in mode 0 and are not touched by comp.
usage and env as brn11_191.py + E191_CMP=NAME"""
import os, sys
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D0)
import cmp191 as CM
CM.KEEP_T = True
f = os.path.join(D0, 'brn11_191.py'); src = open(f).read(); old = "c['T'].copy_(SS.reshape(-1)["; assert src.count(old) == 1, 'brn11_191.py has changed'
exec(compile(src.replace(old, "c['T'].copy_(CM.BUF['T'].reshape(-1)["), f, 'exec'), globals())
CM.finish(arg('--out'))
