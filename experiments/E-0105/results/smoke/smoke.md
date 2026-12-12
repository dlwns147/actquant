# E-0105 unit tests (smoke items, cap 2,048, B 2, gs15 RTXPro6000, engine98i)

## (a) H_t, t = cap (never switched) vs S5: t_S5 vs t_Hcap

| item | tokens | first differing token | equal signals | switched |
|---|---|---|---|---|
| math|1462 | 2048 / 2048 | none | {'gen_ids': True, 'margins': True, 'lps': True, 'ents': True} | False |
| math|2069 | 2048 / 2048 | none | {'gen_ids': True, 'margins': True, 'lps': True, 'ents': True} | False |

## (b) H_t, t = 0 (fp32 from the prompt) vs R: t_R vs t_H0

| item | tokens | first differing token | equal signals | switched |
|---|---|---|---|---|
| math|1462 | 2048 / 2048 | none | {'gen_ids': True, 'margins': True, 'lps': True, 'ents': True} | True |
| math|2069 | 2048 / 2048 | none | {'gen_ids': True, 'margins': True, 'lps': True, 'ents': True} | True |

## (c) state at the switch step (H, t = 1024, eager, probe)

rows switched 2, handoffs 2, layer checks 48, all bitwise equal True, max |F - codec decode| 0.0, unchecked rows left 0 -> PASS

- t_S5: B 2 graph {'captured': 1, 'failed': None, 'replays': 2046} tok/s 47 peak 15.7 GiB tiers {'8': 2047} attn sdpa
- t_Hcap: B 2 graph {'captured': 1, 'failed': None, 'replays': 2046} tok/s 45 peak 21.7 GiB tiers {'8': 2047} attn sdpa
- t_R: B 2 graph {'captured': 1, 'failed': None, 'replays': 2046} tok/s 93 peak 19.9 GiB tiers {'8': 2047} attn sdpa
- t_H0: B 2 graph {'captured': 1, 'failed': None, 'replays': 2046} tok/s 46 peak 21.6 GiB tiers {'8': 2047} attn sdpa
- t_Hprobe: B 2 graph {'captured': 0, 'failed': None, 'replays': 0} tok/s 19 peak 21.6 GiB tiers {'8': 2047} attn sdpa

**overall: PASS**
