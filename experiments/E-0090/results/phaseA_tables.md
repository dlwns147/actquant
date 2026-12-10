# E-0090 phase A (no-rotation hybrid KV reference), 200 items, cap 32K, capped = 0. Payload KiB/token is the formula value (not a measured peak).

| arm | n | acc | finish | cap 32K | acc given finish (post-treatment) | tokens mean / median | KV KiB/token | wrong answer | cap_or_open (no answer) |
|---|---|---|---|---|---|---|---|---|---|
| fp | 200 | 87.0 | 90.5 | 9.5% | 96.1 (181) | 12522 / 9190 | 32.0 | 7 | 19 |
| kv4 | 200 | 65.5 | 67.0 | 32.0% | 97.8 (134) | 18800 / 17267 | 10.02 | 3 | 66 |
| kv3 | 200 | 62.5 | 65.0 | 35.0% | 96.2 (130) | 19046 / 18518 | 8.03 | 5 | 70 |
| kv2 | 200 | 48.5 | 50.0 | 49.5% | 97.0 (100) | 21668 / 32391 | 6.03 | 3 | 100 |

## Paired differences in accuracy (row - column, points; bootstrap 95%; row-only/col-only; two-sided sign test)

| row | vs | diff [CI] | b/c | p |
|---|---|---|---|---|
| kv4 | fp | -21.5 [-28.0, -15.0] | 5/48 | 7.08e-10 |
| kv3 | fp | -24.5 [-31.0, -18.0] | 3/52 | 1.54e-12 |
| kv3 | kv4 | -3.0 [-9.0, +2.5] | 14/20 | 0.392 |
| kv2 | fp | -38.5 [-45.5, -31.5] | 3/80 | 1.97e-20 |
| kv2 | kv4 | -17.0 [-23.5, -10.5] | 8/42 | 1.16e-06 |
| kv2 | kv3 | -14.0 [-20.0, -8.5] | 6/34 | 8.36e-06 |

## Failure split by level (acc / finish / cap32K / no-answer-uncapped; n)

| level | n | fp | kv4 | kv3 | kv2 |
|---|---|---|---|---|---|
| Level 3 | 67 | 93 / 96 / 4% / 0% | 79 / 81 / 18% / 1% | 75 / 76 / 24% / 0% | 67 / 69 / 31% / 0% |
| Level 4 | 54 | 83 / 89 / 11% / 0% | 72 / 76 / 24% / 0% | 61 / 69 / 31% / 0% | 52 / 56 / 43% / 2% |
| Level 5 | 79 | 85 / 87 / 13% / 0% | 49 / 49 / 49% / 1% | 53 / 53 / 47% / 0% | 30 / 30 / 70% / 0% |

## By output-length bin (generated tokens; acc / finish; n) — bins by the arm's own length; capped rows fall in the last bin

| bin | fp | kv4 | kv3 | kv2 |
|---|---|---|---|---|
| 0-4000 | 100 / 100 (n 45) | 100 / 100 (n 22) | 100 / 100 (n 25) | 100 / 100 (n 22) |
| 4000-8000 | 96 / 100 (n 47) | 97 / 100 (n 36) | 100 / 100 (n 35) | 100 / 100 (n 30) |
| 8000-16000 | 93 / 100 (n 45) | 97 / 100 (n 39) | 89 / 100 (n 36) | 96 / 100 (n 23) |
| 16000-32768 | 95 / 100 (n 44) | 92 / 95 (n 39) | 97 / 100 (n 34) | 88 / 96 (n 26) |
| 32768-cap | 0 / 0 (n 19) | 0 / 0 (n 64) | 0 / 0 (n 70) | 0 / 0 (n 99) |

## Per subject (acc, n)

| subject | fp | kv4 | kv3 | kv2 |
|---|---|---|---|---|
| algebra | 95.7 (n 47) | 78.7 (n 47) | 78.7 (n 47) | 70.2 (n 47) |
| counting_and_probability | 90.5 (n 21) | 61.9 (n 21) | 57.1 (n 21) | 38.1 (n 21) |
| geometry | 90.0 (n 20) | 75.0 (n 20) | 50.0 (n 20) | 40.0 (n 20) |
| intermediate_algebra | 71.1 (n 38) | 42.1 (n 38) | 36.8 (n 38) | 7.9 (n 38) |
| number_theory | 95.5 (n 22) | 50.0 (n 22) | 59.1 (n 22) | 45.5 (n 22) |
| prealgebra | 91.4 (n 35) | 88.6 (n 35) | 88.6 (n 35) | 82.9 (n 35) |
| precalculus | 70.6 (n 17) | 47.1 (n 17) | 47.1 (n 17) | 35.3 (n 17) |

## Examples where arms disagree (3 per arm: the arm wrong/capped while fp correct, or the arm right while another quantized arm fails); tail 250 chars; median margin, mean log-prob from the raw rows

- **fp** math|2833 (Level 5) [arm wrong/capped, fp correct] acc 1 finish 1 · 17092 tokens, median margin 8.12, mean lp -0.24 · all arms acc: fp=1, kv4=0, kv3=0, kv2=0
  - tail: 'section $A \\cap B \\cap C$ is also $\\{(a,a,a)\\}$, size 100.\nUsing the PIE formula:\n\\[|A \\cup B \\cup C| = (10000 + 10000 + 10000) - (100 + 100 + 100) + 100\\]\n\\[= 30000 - 300 + 100 = 29,800.\\]\nBoth methods yield the same result.\n\n\\boxed{29800}<|im_end|>'
- **fp** math|2378 (Level 5) [arm wrong/capped, fp correct] acc 1 finish 1 · 32608 tokens, median margin 4.75, mean lp -0.35 · all arms acc: fp=1, kv4=0, kv3=0, kv2=0
  - tail: 'ersection point on the ray $F_2 P$ (since $P$ has $y > 0$ and $F_2$ is on the x-axis, the ray points into the upper half plane, intersecting the ellipse at $y > 0$). The other intersection point would be in the lower half plane.\n\n\\boxed{11}<|im_end|>'
- **fp** math|3964 (Level 4) [arm correct, another arm fails] acc 0 finish 0 · 32768 tokens, median margin 10.50, mean lp -0.24 · all arms acc: fp=0, kv4=1, kv3=0, kv2=0
  - tail: '\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.'
- **kv4** math|3783 (Level 3) [arm wrong/capped, fp correct] acc 0 finish 0 · 32768 tokens, median margin 7.50, mean lp -0.18 · all arms acc: fp=1, kv4=0, kv3=1, kv2=1
  - tail: 'c,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc,pc'
- **kv4** math|3279 (Level 5) [arm wrong/capped, fp correct] acc 0 finish 0 · 32768 tokens, median margin 6.12, mean lp -0.28 · all arms acc: fp=1, kv4=0, kv3=0, kv2=0
  - tail: ' 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。 。'
- **kv4** math|4728 (Level 3) [arm correct, another arm fails] acc 1 finish 1 · 20211 tokens, median margin 5.50, mean lp -0.31 · all arms acc: fp=1, kv4=1, kv3=0, kv2=0
  - tail: '1 \\]\n\\[ \\sin(1260^\\circ) = \\sin(3 \\cdot 360^\\circ + 180^\\circ) = 0 \\]\nSo the number is $-1 + 0i = -1$, which is a real number.\nSince we found that $n$ must be a multiple of 15, 15 is the smallest positive integer.\n\nAnswer is 15.\n\n\\boxed{15}<|im_end|>'
- **kv3** math|3294 (Level 3) [arm wrong/capped, fp correct] acc 0 finish 0 · 32768 tokens, median margin 5.12, mean lp -0.33 · all arms acc: fp=1, kv4=0, kv3=0, kv2=1
  - tail: '2010$.\n$2010 \\equiv 1 \\pmod{2009}$.\nSo we are summing $1, 2, \\dots, m$.\nSum is $m(m+1)/2$.\nIf $m$ is odd, $m+1$ is even. $m+1 = 2k$.\nSum is $m \\cdot k$.\nSo $\\equiv 0 \\pmod m$.\nWait. The residues were $1, \\dots, m-1, 0$.\nWait.\nIf we sum $1, 2, \\dots, '
- **kv3** math|134 (Level 5) [arm wrong/capped, fp correct] acc 0 finish 0 · 32768 tokens, median margin 4.50, mean lp -0.35 · all arms acc: fp=1, kv4=0, kv3=0, kv2=0
  - tail: '    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n    Wait.\n'
- **kv3** math|710 (Level 5) [arm correct, another arm fails] acc 1 finish 1 · 15942 tokens, median margin 8.25, mean lp -0.26 · all arms acc: fp=1, kv4=0, kv3=1, kv2=0
  - tail: ' Bracket 3 (10%): $\\$35{,}000 \\times 0.10 = \\$3{,}500$\n- Bracket 4 (15%): $\\$35{,}000 \\times 0.15 = \\$5{,}250$\n\nTotal Tax = $0 + 1{,}250 + 3{,}500 + 5{,}250 = 10{,}000$.\nThe calculation holds.\n\nFinal Answer is $\\$115{,}000$.\n\n\\boxed{115000}<|im_end|>'
- **kv2** math|1049 (Level 5) [arm wrong/capped, fp correct] acc 0 finish 0 · 32768 tokens, median margin 5.50, mean lp -0.31 · all arms acc: fp=1, kv4=0, kv3=0, kv2=0
  - tail: '= f(x_0)$.\n$x_2 = g(x_1) = x_0 - 1 = 11$.\n$x_3 = f(x_2)$.\n$x_4 = g(x_3)$.\nWait, $g(f(x_2))$.\nWait, $x_3 = f(11) = -1.2$.\nWait, $x_4 = g(-1.2) = \\frac{-2}{-0.2} = 10$.\nWait, $x_6 = g(f(f(11))) = g(f(-1.2))$?\nWait, $x_4 = 10$.\nWait, $x_5 = f(10) = -11/'
- **kv2** math|3524 (Level 5) [arm wrong/capped, fp correct] acc 0 finish 0 · 32768 tokens, median margin 6.00, mean lp -0.32 · all arms acc: fp=1, kv4=1, kv3=1, kv2=0
  - tail: 'st be factor of $P$.\n    $d = 2^a 3^b 5^c$.\n    $a \\le 10$ (even) -> 6 choices.\n    $b \\le 2$ (even) -> 2 choices ($0, 2$).\n    $c \\le 1$ (even) -> 1 choice ($0$).\n    Wait, does $b$ have to be even?\n    Wait, $d$ is a perfect square.\n    So $d = k^2'
- **kv2** math|3294 (Level 3) [arm correct, another arm fails] acc 1 finish 1 · 27047 tokens, median margin 5.00, mean lp -0.33 · all arms acc: fp=1, kv4=0, kv3=0, kv2=1
  - tail: ', $S = 2009 \\times 3014$.\n\nWe want to compute the residue of $S$ modulo $2009$.\nSince $S$ is a multiple of $2009$ (i.e., $S = 2009 \\times 3014$), we have:\n$$S \\equiv 0 \\pmod{2009}$$\n\nThus, the residue of $S$ modulo $2009$ is $0$.\n\n\\boxed{0}<|im_end|>'
