"""mk403.py [write] (host): step 403 (i35's branch 'state recovery >= 1.9 on Falcon', owed 84): is the content loss of the 8-bit starting state on Falcon-H1R-7B the BUILD-UP OF NEAREST ROUNDING'S ONE-SIDED ERROR (step 360: stochastic rounding leaves .031 of the KL), now in ANSWERS? Same rows, seeds, plans, 80 slots as the nearest arms on file; only the last rounding of the state codes differs (eng403.py, spec key sr)
 Z0s = an400_Z0 + sr (nothing lowered)   G2s = an398_G2 + sr (THE METHOD)   F4s = an400_F4 + sr (state fixed at GGA+PW mean 4 bit, KV on demand)   P4s = an398_P4 + sr (PM-KVQ on the same 4-bit state)
Stochastic rounding is published (2611.01864, 2612.29580): no claim. P4s is a DIAGNOSTIC beside the settled row P4, it replaces nothing. The plans' prices were taken under nearest
FROZEN 2027-01-01 before output; right % of 720 lines, 100 texts resampled, M = 1.9
 CAUSE: Z0s - Z0 >= 1.9, 95 % above 0 = confirmed in answers; upper end < 1.9 = refuted for answers; else open
 METHOD: G2s - G2, F4s - F4, P4s - P4 (98.33 % each): a form takes the rounding if >= 1.9 above 0
 ALLOCATION UNDER THE BETTER CODE: G2s - P4s and G2s - F4s (97.5 % each): >= 1.9 above 0 = our lead / the falling state stands with the same rounding on both sides
 beside: lines both wrote, quarters, written, Z0s against step 402's exact state XC (other card, 50 slots)
Forecast (lead): Z0s - Z0 +2.8, G2s - G2 +2, F4s - F4 +2.5, P4s - P4 +2.5, G2s - P4s +4, G2s - F4s 0"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a,b in(('Z0s','an400_Z0'),('G2s','an398_G2'),('F4s','an400_F4'),('P4s','an398_P4')):
    B=json.load(open(D+b+'.json'));assert len(B['rows'])==100 and B['slots']==80;print(a,b,'state events',sum(e[1]!='k' for e in B['rows'][0]['plan']['ev']),'KV events',sum(e[1]=='k' for e in B['rows'][0]['plan']['ev']))
    if 'write' in sys.argv: json.dump(dict(B,sr=1),open(D+f'an403_{a}.json','x'))
