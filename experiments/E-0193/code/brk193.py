"""brk193.py: br190 (HX1017 + quad + RSR state, KIVI g128 KV) with KV narrowing DURING generation. E193_UNTIL = JSON list, one cached length per attention layer in layer order; layer j keeps K and V at 3 bit while
cached tokens n < until[j]; at n >= until[j] its stored values are dequantized, requantized to 2 bit in place (engine98f._pack_rows, 'chain' kind) and later values are written at 2 bit. Usage as br190."""
import os, sys, json
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(D0, '..', '..', 'E-0190', 'code'), os.path.join(D0, '..', '..', 'E-0190', 'codeq')]
import br190 as BR
import engine98f as EF, gen98 as G98, score98 as S8
U = json.loads(os.environ['E193_UNTIL']); assert len(U) == 8 and all(u % 128 == 0 and u > 0 for u in U), U
k0 = G98.kv_specs


def kv_specs(label, pick, att, L):
    assert label == 'U3' and pick is None and len(att) == 8, (label, pick, att); return S8.specs_chain(att, [(3, 2)] * 8, [[u] for u in U])


G98.kv_specs = kv_specs; q0 = S8._fqK; N = dict(sw=0)


def fqK(x, w):
    if w == 2: N['sw'] += 1
    return q0(x, w)


S8._fqK = fqK
if __name__ == '__main__':
    BR.main(); print(f'[brk193] until {U}: {N["sw"]} layer switches with stored values requantized to 2 bit', flush=True)
