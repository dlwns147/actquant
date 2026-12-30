"""mk309.py (host): STEP 309, last gate of a PUBLISHED long-output task beyond maths for now (round i16; beside step 308, not before it): Tower of Hanoi of Shojaee et al., 'The Illusion of Thinking' (2506.06941), in the paper's variant with the solution algorithm given in the prompt (wording ours, after its appendix), thinking OFF, uncompressed Qwen3.5-4B W4
 why: the present place of every disk stands only in the model's own output; length set by the task (2^n - 1 moves); graded by a simulator, no judge
 8, 9, 10 disks, 48 texts each: the 6 (source, target) peg pairs x 8 seeds
FROZEN gate, a size passes: ends by itself >= 85 %, legal moves of the right solution before the first error 50 to 95 % of all (mean), median 3K to 16K tokens. Passed: uncompressed, X, best settled rival at .50 on fresh seeds; room = uncompressed - X >= 4 points, interval above 0. None passes: no further search for a published task without the user's word
Forecast (lead): 8 disks 60 %, 9 disks 40, 10 disks 20"""
import json
X=[]
for n in(8,9,10):
    for a in range(3):
        for b in range(3):
            if a==b: continue
            for s in range(8):
                c=3-a-b
                q=f"""I have a puzzle with {n} disks of different sizes and three pegs, numbered 0, 1 and 2. Disk 1 is the smallest and disk {n} the largest. At the start all disks are on peg {a}, sorted by size with disk 1 on top; pegs {b} and {c} are empty. The goal is to have all disks on peg {b}, sorted by size.

Rules:
- Only one disk can be moved at a time.
- Each move takes the top disk of one peg and puts it on top of another peg.
- A larger disk may never be placed on a smaller disk.

Use this algorithm:
ALGORITHM Solve(k, source, target, auxiliary, moves)
  IF k == 1: append [1, source, target] to moves; RETURN
  Solve(k-1, source, auxiliary, target, moves)
  append [k, source, target] to moves
  Solve(k-1, auxiliary, target, source, moves)
Call it as Solve({n}, {a}, {b}, {c}, moves).

Execute the algorithm step by step and write the complete list of all {2**n-1} moves, one move a line, in the form [disk, from peg, to peg]. Write every move, do not skip or summarize any, and write nothing else."""
                X.append(dict(id=f'hanoi|{n}|{a}{b}|{s}',task='hanoi',gold=[n,a,b],level=str(n),think=False,messages=[dict(role='user',content=q)],seed=3090000+len(X)))
json.dump(X,open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/tasks306/items_309.json','x'));print(len(X))
