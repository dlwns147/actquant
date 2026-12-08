| model | L | mode | style | prefill GiB | decode GiB | prefill s | decode s | backend prefill | backend decode | math | exact | =fp greedy (1st div) | JSD→fp forced mean/max | packed=fake |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama | 16K | fake | chunked | 17.54 | 17.29 | 1.9 | 2.1 | prefill|square_causal|flash:32,stride|offset_masked|mem_efficient:224 | decode_fake|single_q|flash:2016 | 0 | False | no (0) | - | - |
| llama | 16K | fake | forced | 18.78 | 17.29 | 1.0 | 2.1 | prefill|square_causal|flash:32 | decode_fake|single_q|flash:2016 | 0 | True | no (33) | 0.0444/0.6772 | - |
| llama | 16K | fake | full | 18.78 | 17.29 | 1.2 | 2.1 | prefill|square_causal|flash:32 | decode_fake|single_q|flash:2016 | 0 | True | no (33) | - | - |
| llama | 16K | fp | full | 18.78 | 17.22 | 1.3 | 2.1 | plain|square_causal|flash:32 | plain|single_q|flash:2016 | 0 | True | - | - | - |
| llama | 16K | packed | chunked | 15.77 | 15.22 | 2.1 | 2.3 | prefill|square_causal|flash:32,stride|offset_masked|mem_efficient:224 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (0) | - | no (0) |
| llama | 16K | packed | forced | 17.02 | 15.21 | 1.1 | 2.4 | prefill|square_causal|flash:32 | decode_packed|single_q|kivi_gemv:2016 | 0 | True | no (33) | 0.0343/0.6860 | no (33) |
| llama | 16K | packed | full | 17.02 | 15.21 | 1.5 | 2.4 | prefill|square_causal|flash:32 | decode_packed|single_q|kivi_gemv:2016 | 0 | True | no (33) | - | no (33) |
| llama | 32K | fake | chunked | 20.03 | 19.60 | 5.3 | 3.3 | prefill|square_causal|flash:32,stride|offset_masked|mem_efficient:480 | decode_fake|single_q|flash:2016 | 0 | False | no (0) | - | - |
| llama | 32K | fake | forced | 22.60 | 19.60 | 2.5 | 3.3 | prefill|square_causal|flash:32 | decode_fake|single_q|flash:2016 | 0 | True | no (23) | 0.0233/0.3605 | - |
| llama | 32K | fake | full | 22.60 | 19.60 | 2.5 | 3.3 | prefill|square_causal|flash:32 | decode_fake|single_q|flash:2016 | 0 | True | no (23) | - | - |
| llama | 32K | fp | full | 22.60 | 19.47 | 2.4 | 3.0 | plain|square_causal|flash:32 | plain|single_q|flash:2016 | 0 | True | - | - | - |
| llama | 32K | packed | chunked | 16.48 | 15.43 | 6.0 | 2.4 | prefill|square_causal|flash:32,stride|offset_masked|mem_efficient:480 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (1) | - | no (0) |
| llama | 32K | packed | forced | 19.05 | 15.43 | 2.5 | 2.4 | prefill|square_causal|flash:32 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (2) | 0.0370/0.5401 | no (2) |
| llama | 32K | packed | full | 19.05 | 15.43 | 2.7 | 2.3 | prefill|square_causal|flash:32 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (2) | - | no (2) |
| llama | 64K | fake | chunked | 25.03 | 24.22 | 17.3 | 6.0 | prefill|square_causal|flash:32,stride|offset_masked|mem_efficient:992 | decode_fake|single_q|flash:2016 | 0 | False | no (0) | - | - |
| llama | 64K | fake | forced | 30.24 | 24.23 | 6.6 | 5.5 | prefill|square_causal|flash:32 | decode_fake|single_q|flash:2016 | 0 | False | no (1) | 0.1116/0.6931 | - |
| llama | 64K | fake | full | 30.24 | 24.23 | 6.6 | 5.5 | prefill|square_causal|flash:32 | decode_fake|single_q|flash:2016 | 0 | False | no (1) | - | - |
| llama | 64K | fp | full | 30.24 | 23.97 | 6.4 | 5.0 | plain|square_causal|flash:32 | plain|single_q|flash:2016 | 0 | True | - | - | - |
| llama | 64K | packed | chunked | 17.90 | 15.87 | 20.4 | 2.4 | prefill|square_causal|flash:32,stride|offset_masked|mem_efficient:992 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (0) | - | no (0) |
| llama | 64K | packed | forced | 23.11 | 15.87 | 6.7 | 2.4 | prefill|square_causal|flash:32 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (1) | 0.2089/0.6931 | no (33) |
| llama | 64K | packed | full | 23.11 | 15.87 | 6.8 | 2.4 | prefill|square_causal|flash:32 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (1) | - | no (3) |
| llama | 128K | fake | chunked | 35.03 | 33.47 | 67.3 | 9.9 | prefill|square_causal|flash:32,stride|offset_masked|mem_efficient:2016 | decode_fake|single_q|flash:2016 | 0 | False | no (0) | - | - |
| llama | 128K | fake | forced | 45.52 | 33.48 | 19.7 | 9.9 | prefill|square_causal|flash:32 | decode_fake|single_q|flash:2016 | 0 | False | no (1) | 0.1567/0.6931 | - |
| llama | 128K | fake | full | 45.52 | 33.48 | 19.8 | 9.9 | prefill|square_causal|flash:32 | decode_fake|single_q|flash:2016 | 0 | False | no (1) | - | - |
| llama | 128K | fp | full | 45.52 | 32.97 | 19.2 | 9.0 | plain|square_causal|flash:32 | plain|single_q|flash:2016 | 0 | True | - | - | - |
| llama | 128K | packed | chunked | 20.75 | 16.74 | 73.4 | 3.4 | prefill|square_causal|flash:32,stride|offset_masked|mem_efficient:2016 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (0) | - | no (0) |
| llama | 128K | packed | forced | 31.24 | 16.74 | 19.8 | 3.4 | prefill|square_causal|flash:32 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (1) | 0.1407/0.6906 | no (2) |
| llama | 128K | packed | full | 31.24 | 16.74 | 19.9 | 3.4 | prefill|square_causal|flash:32 | decode_packed|single_q|kivi_gemv:2016 | 0 | False | no (1) | - | no (2) |
| qwen3 | 16K | fake | chunked | 18.08 | 17.83 | 2.2 | 2.4 | prefill|square_causal|flash:36,stride|offset_masked|mem_efficient:252 | decode_fake|single_q|flash:2268 | 0 | False | no (0) | - | - |
| qwen3 | 16K | fake | forced | 19.14 | 17.83 | 1.2 | 2.4 | prefill|square_causal|flash:36 | decode_fake|single_q|flash:2268 | 0 | False | no (3) | 0.1531/0.6868 | - |
| qwen3 | 16K | fake | full | 19.14 | 17.83 | 1.3 | 2.4 | prefill|square_causal|flash:36 | decode_fake|single_q|flash:2268 | 0 | False | no (3) | - | - |
| qwen3 | 16K | fp | full | 19.14 | 17.76 | 2.1 | 3.9 | plain|square_causal|flash:36 | plain|single_q|flash:2268 | 0 | True | - | - | - |
| qwen3 | 16K | packed | chunked | 16.10 | 15.55 | 3.5 | 3.0 | prefill|square_causal|flash:36,stride|offset_masked|mem_efficient:252 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (0) | - | no (0) |
| qwen3 | 16K | packed | forced | 17.16 | 15.54 | 1.1 | 3.0 | prefill|square_causal|flash:36 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (5) | 0.0767/0.6862 | no (3) |
| qwen3 | 16K | packed | full | 17.16 | 15.54 | 1.5 | 3.0 | prefill|square_causal|flash:36 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (5) | - | no (3) |
| qwen3 | 32K | fake | chunked | 20.83 | 20.39 | 6.1 | 3.7 | prefill|square_causal|flash:36,stride|offset_masked|mem_efficient:540 | decode_fake|single_q|flash:2268 | 0 | False | no (0) | - | - |
| qwen3 | 32K | fake | forced | 23.02 | 20.40 | 2.8 | 3.7 | prefill|square_causal|flash:36 | decode_fake|single_q|flash:2268 | 0 | False | no (18) | 0.0877/0.6931 | - |
| qwen3 | 32K | fake | full | 23.02 | 20.40 | 2.8 | 3.7 | prefill|square_causal|flash:36 | decode_fake|single_q|flash:2268 | 0 | False | no (18) | - | - |
| qwen3 | 32K | fp | full | 23.02 | 20.27 | 3.8 | 6.4 | plain|square_causal|flash:36 | plain|single_q|flash:2268 | 0 | True | - | - | - |
| qwen3 | 32K | packed | chunked | 16.83 | 15.79 | 6.9 | 3.0 | prefill|square_causal|flash:36,stride|offset_masked|mem_efficient:540 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (0) | - | no (0) |
| qwen3 | 32K | packed | forced | 19.03 | 15.79 | 2.7 | 3.0 | prefill|square_causal|flash:36 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (17) | 0.0774/0.6925 | no (17) |
| qwen3 | 32K | packed | full | 19.03 | 15.79 | 2.8 | 3.0 | prefill|square_causal|flash:36 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (17) | - | no (17) |
| qwen3 | 64K | fake | chunked | 26.33 | 25.52 | 19.7 | 6.2 | prefill|square_causal|flash:36,stride|offset_masked|mem_efficient:1116 | decode_fake|single_q|flash:2268 | 0 | False | no (0) | - | - |
| qwen3 | 64K | fake | forced | 30.79 | 25.52 | 7.4 | 6.2 | prefill|square_causal|flash:36 | decode_fake|single_q|flash:2268 | 0 | False | no (1) | 0.2399/0.6877 | - |
| qwen3 | 64K | fake | full | 30.79 | 25.52 | 7.4 | 6.2 | prefill|square_causal|flash:36 | decode_fake|single_q|flash:2268 | 0 | False | no (1) | - | - |
| qwen3 | 64K | fp | full | 30.79 | 25.27 | 12.2 | 10.1 | plain|square_causal|flash:36 | plain|single_q|flash:2268 | 0 | False | - | - | - |
| qwen3 | 64K | packed | chunked | 18.31 | 16.28 | 22.9 | 3.0 | prefill|square_causal|flash:36,stride|offset_masked|mem_efficient:1116 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (0) | - | no (1) |
| qwen3 | 64K | packed | forced | 22.77 | 16.27 | 7.3 | 3.0 | prefill|square_causal|flash:36 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (2) | 0.2360/0.6926 | no (1) |
| qwen3 | 64K | packed | full | 22.77 | 16.27 | 7.4 | 3.0 | prefill|square_causal|flash:36 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (2) | - | no (1) |
| qwen3 | 128K | fake | chunked | 37.33 | 35.77 | 69.5 | 11.1 | prefill|square_causal|flash:36,stride|offset_masked|mem_efficient:2268 | decode_fake|single_q|flash:2268 | 0 | False | no (0) | - | - |
| qwen3 | 128K | fake | forced | 46.32 | 35.77 | 22.1 | 11.1 | prefill|square_causal|flash:36 | decode_fake|single_q|flash:2268 | 0 | False | no (2) | 0.1138/0.6891 | - |
| qwen3 | 128K | fake | full | 46.32 | 35.77 | 22.1 | 11.1 | prefill|square_causal|flash:36 | decode_fake|single_q|flash:2268 | 0 | False | no (2) | - | - |
| qwen3 | 128K | fp | full | 46.32 | 35.27 | 33.2 | 10.2 | plain|square_causal|flash:36 | plain|single_q|flash:2268 | 0 | True | - | - | - |
| qwen3 | 128K | packed | chunked | 21.26 | 17.26 | 82.8 | 3.8 | prefill|square_causal|flash:36,stride|offset_masked|mem_efficient:2268 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (0) | - | no (0) |
| qwen3 | 128K | packed | forced | 30.25 | 17.25 | 22.0 | 3.8 | prefill|square_causal|flash:36 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (2) | 0.1801/0.6930 | no (7) |
| qwen3 | 128K | packed | full | 30.25 | 17.25 | 22.0 | 3.8 | prefill|square_causal|flash:36 | decode_packed|single_q|kivi_gemv:2268 | 0 | False | no (2) | - | no (6) |

| model | mode | style | peak16 | peak32 | total ratio | above-weights ratio | pass (<=2.3) |
|---|---|---|---|---|---|---|---|
| llama | fake | chunked | 17.54 | 20.03 | 1.142 | 1.969 | True |
| llama | fake | forced | 18.78 | 22.60 | 1.203 | 2.001 | True |
| llama | fake | full | 18.78 | 22.60 | 1.203 | 2.001 | True |
| llama | fp | full | 18.78 | 22.60 | 1.203 | 2.000 | True |
| llama | packed | chunked | 15.77 | 16.48 | 1.045 | 1.880 | True |
| llama | packed | forced | 17.02 | 19.05 | 1.119 | 1.989 | True |
| llama | packed | full | 17.02 | 19.05 | 1.119 | 1.989 | True |
| qwen3 | fake | chunked | 18.08 | 20.83 | 1.152 | 1.976 | True |
| qwen3 | fake | forced | 19.14 | 23.02 | 1.203 | 2.001 | True |
| qwen3 | fake | full | 19.14 | 23.02 | 1.203 | 2.001 | True |
| qwen3 | fp | full | 19.14 | 23.02 | 1.203 | 2.001 | True |
| qwen3 | packed | chunked | 16.10 | 16.83 | 1.045 | 1.874 | True |
| qwen3 | packed | forced | 17.16 | 19.03 | 1.109 | 1.987 | True |
| qwen3 | packed | full | 17.16 | 19.03 | 1.109 | 1.987 | True |
