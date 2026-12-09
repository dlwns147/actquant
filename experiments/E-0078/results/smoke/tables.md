## 1. Per arm
| arm | group | n | acc | cap | loop | tokens mean | median | unfinished at T_s | failure types | margin median | entropy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kv4 | all | 2 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_after_think': 1, 'cap_open_think': 1} | 7.00 | 0.319 |
| kv2 | all | 2 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 2} | 7.00 | 0.319 |
| prog | all | 2 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 2} | 6.19 | 0.365 |
| kv4 | Level 2 | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_after_think': 1} | 9.75 | 0.186 |
| kv2 | Level 2 | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 9.00 | 0.223 |
| prog | Level 2 | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 8.12 | 0.272 |
| kv4 | Level 5 | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 4.25 | 0.453 |
| kv2 | Level 5 | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 5.00 | 0.415 |
| prog | Level 5 | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 4.25 | 0.457 |
| kv4 | algebra | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_after_think': 1} | 9.75 | 0.186 |
| kv2 | algebra | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 9.00 | 0.223 |
| prog | algebra | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 8.12 | 0.272 |
| kv4 | intermediate_algebra | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 4.25 | 0.453 |
| kv2 | intermediate_algebra | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 5.00 | 0.415 |
| prog | intermediate_algebra | 1 | 0.000 | 1.000 | 0.000 | 1536 | 1536 | 1.000 | {'cap_open_think': 1} | 4.25 | 0.457 |

### Paired, all problems
| pair | group | diff [95% CI] | x only | y only |
|---|---|---|---|---|
| kv4-kv2 | all | +0.000 [+0.000, +0.000] | 0 | 0 |
| prog-kv2 | all | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-prog | all | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-kv2 | Level 2 | +0.000 [+0.000, +0.000] | 0 | 0 |
| prog-kv2 | Level 2 | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-prog | Level 2 | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-kv2 | Level 5 | +0.000 [+0.000, +0.000] | 0 | 0 |
| prog-kv2 | Level 5 | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-prog | Level 5 | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-kv2 | algebra | +0.000 [+0.000, +0.000] | 0 | 0 |
| prog-kv2 | algebra | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-prog | algebra | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-kv2 | intermediate_algebra | +0.000 [+0.000, +0.000] | 0 | 0 |
| prog-kv2 | intermediate_algebra | +0.000 [+0.000, +0.000] | 0 | 0 |
| kv4-prog | intermediate_algebra | +0.000 [+0.000, +0.000] | 0 | 0 |

prog == kv4 token-for-token through T_s+1: 2 of 2

## 2. Survivors (n_tokens > T_s in KV4 and KV2)
| T_s | set | eligible | rate | proj/450 | acc kv4 | acc prog | acc kv2 | ceiling kv4-kv2 | gain prog-kv2 | kv2 failures | prog failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 300 registered | all | 2 | 1.000 | 450 | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] (0/0) | +0.000 [+0.000, +0.000] (0/0) | {'cap_open_think': 2} | {'cap_open_think': 2} |
| 300 registered | Level 2 | 1 | 1.000 | 450 | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] (0/0) | +0.000 [+0.000, +0.000] (0/0) | {'cap_open_think': 1} | {'cap_open_think': 1} |
| 300 registered | Level 5 | 1 | 1.000 | 450 | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] (0/0) | +0.000 [+0.000, +0.000] (0/0) | {'cap_open_think': 1} | {'cap_open_think': 1} |
| 300 registered | algebra | 1 | 1.000 | 450 | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] (0/0) | +0.000 [+0.000, +0.000] (0/0) | {'cap_open_think': 1} | {'cap_open_think': 1} |
| 300 registered | intermediate_algebra | 1 | 1.000 | 450 | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] (0/0) | +0.000 [+0.000, +0.000] (0/0) | {'cap_open_think': 1} | {'cap_open_think': 1} |

## 3. KV bytes per sequence
mean prompt 96 tokens. KV4 at 8K (prog max before the shrink) 4.81 MiB; after the shrink 3.44; KV2 at 16K 97.38; KV4 at 16K 161.62. prog whole-run peak 97.38. Largest T_s with KV4 peak <= KV2 16K peak: 9796.
packed real cache (longest prompt of the batch):
| arm | at | T | bits | packed B | formula B | codes | scales | FP window |
|---|---|---|---|---|---|---|---|---|
| kv4 | at_Ts | 436 | 4 | 5636096 | 5636096 | 3145728 | 786432 | 1703936 |
| kv4 | at_cap | 1671 | 4 | 17989632 | 17989632 | 13369344 | 3342336 | 1277952 |
| kv2 | at_Ts | 436 | 2 | 4063232 | 4063232 | 1572864 | 786432 | 1703936 |
| kv2 | at_cap | 1671 | 2 | 11304960 | 11304960 | 6684672 | 3342336 | 1277952 |
| prog | at_Ts | 436 | 4 | 5636096 | 5636096 | 3145728 | 786432 | 1703936 |
| prog | after_shrink | 436 | 2 | 4063232 | 4063232 | 1572864 | 786432 | 1703936 |
| prog | at_cap | 1671 | 2 | 11304960 | 11304960 | 6684672 | 3342336 | 1277952 |

## 4. Precision and cost
{"proxy": "paired sd of prog - kv2 on joint survivors", "sd": 0.0, "eligible_450": 450.0, "half_width": 0.0, "eligible_needed_for_0p027": 0.0, "cost_450x4_gpu_h": 16.40185268719991}

## Decision rule
{"ceiling": 0.0, "ceiling_lt_0p08": true, "proj_eligible": 450.0, "proj_lt_120": false, "outcome": "graveyard"}
