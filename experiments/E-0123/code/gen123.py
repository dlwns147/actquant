"""E-0123 p2: generated, non-verdict development prompts (task format: user message -> long reasoning -> final answer). Deterministic from the seed.
Not MATH verdict items, not E-0118 strata. Each item = dict(id, idx, user, gold, level, subject) (the row fields run123 reads).
kinds: modchain (apply ~40 modular-arithmetic steps, tracking a state), stackvm (simulate a small stack program), sched (count valid orderings under precedence constraints)
usage: python gen123.py <n> <out.json> [seed]"""
import json, random, sys
n = int(sys.argv[1]); out = sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 123
rng = random.Random(seed); items = []
def modchain(r):
    m = r.choice([97, 101, 103, 107, 109, 113]); x = r.randrange(2, m); ops = []; v = x
    for _ in range(r.randrange(36, 52)):
        k = r.choice(['add', 'mul', 'sq', 'sub', 'xor3'])
        c = r.randrange(2, 30)
        if k == 'add': v = (v + c) % m; ops.append(f'add {c}')
        elif k == 'mul': v = (v * c) % m; ops.append(f'multiply by {c}')
        elif k == 'sq': v = (v * v) % m; ops.append('square')
        elif k == 'sub': v = (v - c) % m; ops.append(f'subtract {c}')
        else: v = (v * v * v + c) % m; ops.append(f'cube then add {c}')
    steps = '\n'.join(f'{i + 1}. {o}' for i, o in enumerate(ops))
    return f'Start with x = {x}. After each step below, reduce the value modulo {m} (keep it in 0..{m - 1}). Apply the steps in order, one by one, checking each.\n{steps}\nWhat is the final value? Give the answer as \\boxed{{N}}.', v
def stackvm(r):
    st = []; prog = []
    for _ in range(r.randrange(30, 44)):
        if len(st) < 2 or r.random() < 0.45: c = r.randrange(1, 20); st.append(c); prog.append(f'PUSH {c}')
        else:
            k = r.choice(['ADD', 'MUL', 'SUB', 'MAX', 'DUP', 'SWAP'])
            if k == 'DUP': st.append(st[-1])
            elif k == 'SWAP': st[-1], st[-2] = st[-2], st[-1]
            else:
                b = st.pop(); a_ = st.pop(); st.append({'ADD': a_ + b, 'MUL': a_ * b, 'SUB': a_ - b, 'MAX': max(a_, b)}[k])
            prog.append(k)
    v = sum(st) % 1000
    return 'A stack machine runs this program (SUB pops b then a and pushes a-b; SWAP exchanges the top two; DUP copies the top):\n' + '\n'.join(prog) + '\nAfter it finishes, add up every number left on the stack and give the result modulo 1000 (a non-negative number) as \\boxed{N}. Trace the stack after every instruction.', v
def sched(r):
    k = r.randrange(6, 8); cons = set()
    while len(cons) < k + 2:
        a_, b = r.sample(range(k), 2)
        if a_ < b: cons.add((a_, b))
    import itertools
    cnt = sum(1 for p in itertools.permutations(range(k)) if all(p.index(a_) < p.index(b) for a_, b in cons))
    names = 'ABCDEFGH'
    return f'{k} tasks {", ".join(names[:k])} must be ordered in a sequence. Constraints (X before Y): ' + '; '.join(f'{names[a_]} before {names[b]}' for a_, b in sorted(cons)) + '. How many valid orderings are there? Reason carefully and give \\boxed{N}.', cnt
for i in range(n):
    r = random.Random(seed * 100003 + i); kind = ['modchain', 'stackvm', 'sched'][i % 3]
    u, g = {'modchain': modchain, 'stackvm': stackvm, 'sched': sched}[kind](r)
    items.append(dict(id=f'dev123_{i:04d}', idx=900000 + i, user=u, gold=str(g), level='dev', subject=kind))
json.dump(items, open(out, 'w'), indent=0); print(len(items), 'items ->', out)
