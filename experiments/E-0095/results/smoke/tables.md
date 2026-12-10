# E-0095 tables (finalize95.py; facts only)

| model | arm | endpoint | n | acc | cap | loop | tokens mean / median | to </think> median (n closed) | margin med | entropy med | failure types |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35_2b | ours | nothink | 2 | 0.500 | 0.500 | 0.000 | 757 / 757 | - (0) | 6.81 | 0.348 | correct 1, cap_nothink 1 |
| qwen35_2b | ours | think | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | - (0) | 2.75 | 0.800 | cap_open_think 2 |
| qwen35_2b | awqonly | nothink | 2 | 0.500 | 0.500 | 0.000 | 757 / 757 | - (0) | 6.81 | 0.348 | correct 1, cap_nothink 1 |
| qwen35_2b | awqonly | think | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | - (0) | 2.75 | 0.800 | cap_open_think 2 |
| qwen35_4b | ours | nothink | 2 | 1.000 | 0.000 | 0.000 | 426 / 426 | - (0) | 12.75 | 0.087 | correct 2 |
| qwen35_4b | ours | think | 2 | 0.000 | 1.000 | 0.000 | 1646 / 1646 | 985 (1) | 8.25 | 0.306 | cap_open_think 2 |
| qwen35_4b | awqonly | nothink | 2 | 1.000 | 0.000 | 0.000 | 426 / 426 | - (0) | 12.75 | 0.087 | correct 2 |
| qwen35_4b | awqonly | think | 2 | 0.500 | 0.500 | 0.000 | 1646 / 1646 | 985 (1) | 8.25 | 0.306 | correct 1, cap_open_think 1 |
| qwen3_1.7b | ours | nothink | 2 | 1.000 | 0.000 | 0.000 | 341 / 341 | - (0) | 11.75 | 0.136 | correct 2 |
| qwen3_1.7b | ours | think | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | 1807 (1) | 4.44 | 0.345 | cap_open_think 1, cap_after_think 1 |
| qwen3_1.7b | awqonly | nothink | 2 | 1.000 | 0.000 | 0.000 | 341 / 341 | - (0) | 11.75 | 0.136 | correct 2 |
| qwen3_1.7b | awqonly | think | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | 1807 (1) | 4.44 | 0.345 | cap_open_think 1, cap_after_think 1 |
| qwen3_4b | ours | nothink | 2 | 1.000 | 0.000 | 0.000 | 268 / 268 | - (0) | 13.00 | 0.129 | correct 2 |
| qwen3_4b | ours | think | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | - (0) | 3.69 | 0.401 | cap_open_think 2 |
| qwen3_4b | awqonly | nothink | 2 | 1.000 | 0.000 | 0.000 | 268 / 268 | - (0) | 13.00 | 0.129 | correct 2 |
| qwen3_4b | awqonly | think | 2 | 0.000 | 1.000 | 0.000 | 2048 / 2048 | - (0) | 3.69 | 0.401 | cap_open_think 2 |

## Paired ours - awqonly per model (95% paired bootstrap over items)

| model | endpoint | n | ours | awqonly | diff | 95% CI | ours-only / awqonly-only | discordance | cap diff (ours - awqonly) | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen35_4b | nothink | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 0.000 | +0.000 |  |
| qwen35_4b | think | 2 | 0.000 | 0.500 | -0.500 | [-1.000, +0.000] | 0 / 1 | 0.500 | +0.500 | UNRESOLVED |
| qwen35_2b | nothink | 2 | 0.500 | 0.500 | +0.000 | [+0.000, +0.000] | 0 / 0 | 0.000 | +0.000 |  |
| qwen35_2b | think | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 0.000 | +0.000 | NO HARM |
| qwen3_4b | nothink | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 0.000 | +0.000 |  |
| qwen3_4b | think | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 0.000 | +0.000 | NO HARM |
| qwen3_1.7b | nothink | 2 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 0.000 | +0.000 |  |
| qwen3_1.7b | think | 2 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0 / 0 | 0.000 | +0.000 | NO HARM |
