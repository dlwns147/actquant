"""mk341.py (host): step 341, the STARTING codes of Falcon-H1R-7B taken apart in KL (step 338: C8 = state 8 bit + KV 4 bit without any cut makes .708 [.481, .797] of our queue's KL). Same 8 texts, given tokens, one batch a text:
exact | E8 = state 8 bit (fill), KV exact | Z4 = state exact, KV 4 bit | C8 = both | Z6, Z8 = state exact, KV 6 / 8 bit (diagnosis only: the user's KV menu is 2, 3, 4; in Z6, Z8 the prompt's KV stays exact, the prompts are short).
FROZEN 12-31 before output, KL summed to SP's reach, pooled, bootstrap over 8 texts: share of KL(C8): state = E8, KV = Z4, together = C8 - E8 - Z4. A part with share >= .5 and the interval above .33 = the part of the starting codes that costs KL on this model. Told beside: counters apart, Z6 / Z4, Z8 / Z4. This is KL on given texts, not answers: step 339 (Qwen counters) alone decides what is worked on."""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for i in range(8):
    J=json.load(open(P+f'rq338_h1r7_a50_{i}.json'));json.dump(dict(J,arms=[dict(name='exact'),dict(name='E8',state=8,ev=[]),dict(name='Z4',kv=4,ev=[]),dict(name='C8',state=8,kv=4,ev=[]),dict(name='Z6',kv=6,ev=[]),dict(name='Z8',kv=8,ev=[])]),open(P+f'rq341_h1r7_{i}.json','x'))
