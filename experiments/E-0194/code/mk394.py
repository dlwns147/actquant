"""mk394.py (host): step 394, i31's second question (owed 71), prior k106 GO / GO: stochastic rounding of STALLED entries only, at 8 to 2 bit. KL on given texts, whole state held at one width, KV exact, Qwen3.5-4B, the 8 verdict texts of step 373
ARMS n nearest | z stalls only (published: 2612.29580 App. E, bf16 there) | g = z and lost part > (1 - decay) / 2 (Gemini, i31) at 8 6 4 3 2 bit, every write (1) and once in 9 (9); s4/1, s3/1 stochastic everywhere = POSITIVE CONTROL: must give back step 373's ratio to nearest (3 bit 25.9 [10.3, 64.8], 4 bit 23.9 [11.2, 51.0]), else nothing is read
FROZEN before output (KL summed over texts, simultaneous 95 % over the 10 cells): PASS = g / n or z / n <= .90 with the interval below 1 in at least one cell of the every-write rule and HIGHER in none: then Falcon-H1R and Nemotron with the same arms, then real queues. KILL = the same arm HIGHER in two cells or more: closed on Qwen, H1R not run (a rounding for all hybrids is asked). Else open, told so, no GPU on the others. The threshold is ours only if g / z <= .90 with its interval below 1; if z is as good, the published rule is what would be used
Forecast (lead): z and g HIGHER at 4, 3, 2 bit every write, level at 8 bit; g / z .8 to 1"""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';A=['exact']+[f'{k}{b}/{r}' for r in '19' for b in(8,6,4,3,2) for k in 'nzg']+['s4/1','s3/1']
for i in range(8): o=json.load(open(S+f'rq373_{i}.json'));o['arms']=A;json.dump(o,open(S+f'rq394_{i}.json','x'))
print(len(A),'rows')
