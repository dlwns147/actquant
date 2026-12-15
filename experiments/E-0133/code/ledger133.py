"""E-0133 p1: allocation-unit ledger for the C-0166 exchange at 96 MB (CPU only; constants verbatim from E-0121 sched118.py / bytes116.py / state98f.M_PW).
64 fresh binding items = E-0118 strata118 minus pilot118 (120 dev picks); binding = prompt+A0 length reaches the first post-switch shortfall; seeded sample."""
import json, random, statistics as st
R = '../../'
M = 96_000_000
TOKB = lambda b: 8*4*256*2*b//8 + 8*4*256*4//128 + 8*4*4*2          # K3: 6656 B/token
RING, QRING, STAGE, G = 8_388_928, 2_097_152, 1_048_576, 128
FP32, CONV, SCR, S20 = 50_331_648, 1_179_648, 2_162_688, 19_999_840
NH, MPW, DK, DV = 768, 8, 128, 128
QUEUE = NH*MPW*(DK+DV+8) + 4*24                                    # 1,622,112 B: whole PW queue + counters (bytes_formula pw_m=8)
GRAN = G*TOKB(3)                                                   # one KV allocation granule (128 tokens, 3 b) = 851,968 B
kv = lambda b, n: RING + n*TOKB(b)
up = lambda n: -(-n//G)*G
S20_LAYER = S20//24
def cap_tokens(fixed, extra=0):
    B = M - fixed - QRING - STAGE - extra; n = 0
    while kv(3, n+G) <= B: n += G
    return n
pre = FP32 + CONV
# conversion peak at switch length n: fp32 state + KV(n) + codec scratch + one converted layer (in-place layer-by-layer) + next granule of KV
def conv_peak(n): return pre + QRING + STAGE + kv(3, n+G) + SCR + S20_LAYER
n_sw = 0
while conv_peak(n_sw+G) <= M: n_sw += G
post_fixed = S20 + SCR + CONV
n_post = cap_tokens(post_fixed)                                   # last token count (granule-rounded) that fits after the switch
# --- per-event release (bytes -> whole granules), for the 2 actions
merge_max_B = QUEUE                                               # upper bound: the entire queue slab dropped (steady state: queue is fixed M_PW=8 long, rolling update frees 0)
merge_units = merge_max_B // GRAN
refine_per_group_B = G*8*4*256*2*1//8                             # drop 1 b of one granule 3b->2b = 262,144 B
d = json.load(open(R+'E-0118/items/strata118.json'))['items']
pilot = {x['id'] for x in json.load(open(R+'E-0118/items/pilot118.json'))}
pool = [x for x in d if x['id'] not in pilot and x['prompt_len'] + x['a0_len'] > n_post + G]
random.Random(133).shuffle(pool); pick = pool[:64]
rows = []
for x in pick:
    L = x['prompt_len'] + x['a0_len']; ev = (up(L) - (n_post + G))//G + 1      # number of granule shortfall events after the switch
    rows.append(dict(id=x['id'], bin=x['bin'], P=x['prompt_len'], L=L, events=ev))
ev = [r['events'] for r in rows]
out = dict(M=M, gran_B=GRAN, queue_B=QUEUE, queue_granules=QUEUE/GRAN, n_switch=n_sw, conv_peak_at_switch=conv_peak(n_sw), n_post_cap=n_post, pool_binding=len(pool),
    fp32_cap_tokens=cap_tokens(pre), s20_state_freed=FP32-S20-SCR, merge_units_once=merge_units, merge_units_per_event_median=0 if min(ev) > 1 else None,
    refine_B_per_group=refine_per_group_B, refine_groups_needed_per_shortfall=GRAN/refine_per_group_B,
    events_median=st.median(ev), events_min=min(ev), events_max=max(ev), bins={b: sum(r['bin']==b for r in rows) for b in ('8-12K', '12-16K', '4-8K', '2-4K')}, rows=rows)
json.dump(out, open('../results/ledger133.json', 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'rows'})
