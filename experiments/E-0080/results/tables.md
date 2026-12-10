## Measured peak (GiB) vs E-0068's formula

| batch | ctx | KV | state | formula | prefill peak | decode peak | overall | overall/formula | decode/formula | resident (W/KV/state) | unexplained | tok/s | ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16K | 16 | fp32 | 3.51 | 3.76 | 3.67 | 3.76 | 1.073 | 1.046 | 2.99 / 0.50 / 0.05 | 0.25% | 8.9 | 112 |
| 1 | 16K | 16 | s8ef | 3.52 | 3.76 | 3.68 | 3.76 | 1.069 | 1.046 | 2.99 / 0.50 / 0.06 | 0.25% | 8.5 | 117 |
| 1 | 16K | 16 | pace48 | 3.47 | 3.69 | 3.63 | 3.69 | 1.065 | 1.048 | 2.99 / 0.50 / 0.01 | 0.27% | 6.2 | 161 |
| 1 | 16K | 2 | fp32 | 3.10 | 3.36 | 3.26 | 3.36 | 1.084 | 1.052 | 2.99 / 0.09 / 0.05 | 0.29% | 8.9 | 112 |
| 1 | 16K | 2 | s8ef | 3.11 | 3.36 | 3.27 | 3.36 | 1.079 | 1.052 | 2.99 / 0.09 / 0.06 | 0.29% | 8.5 | 117 |
| 1 | 16K | 2 | pace48 | 3.06 | 3.28 | 3.23 | 3.28 | 1.072 | 1.053 | 2.99 / 0.10 / 0.01 | 0.33% | 6.2 | 161 |
| 1 | 16K | 4 | fp32 | 3.16 | 3.42 | 3.32 | 3.42 | 1.082 | 1.051 | 2.99 / 0.16 / 0.05 | 0.28% | 9.1 | 110 |
| 1 | 16K | 4 | s8ef | 3.17 | 3.42 | 3.34 | 3.42 | 1.078 | 1.051 | 2.99 / 0.16 / 0.06 | 0.28% | 8.7 | 115 |
| 1 | 16K | 4 | pace48 | 3.12 | 3.35 | 3.29 | 3.35 | 1.071 | 1.052 | 2.99 / 0.16 / 0.01 | 0.32% | 6.4 | 157 |
| 1 | 16K | prog | fp32 | 3.10 | 3.36 | 3.26 | 3.36 | 1.084 | 1.052 | 2.99 / 0.09 / 0.05 | 0.29% | 9.1 | 110 |
| 1 | 16K | prog | s8ef | 3.11 | 3.36 | 3.27 | 3.36 | 1.079 | 1.052 | 2.99 / 0.09 / 0.06 | 0.29% | 8.7 | 115 |
| 1 | 16K | prog | pace48 | 3.06 | 3.28 | 3.23 | 3.28 | 1.072 | 1.053 | 2.99 / 0.10 / 0.01 | 0.33% | 6.4 | 157 |
| 1 | 32K | 16 | fp32 | 4.01 | 4.26 | 4.17 | 4.26 | 1.064 | 1.040 | 2.99 / 1.00 / 0.05 | 0.22% | 8.8 | 113 |
| 1 | 32K | 16 | s8ef | 4.02 | 4.26 | 4.18 | 4.26 | 1.061 | 1.040 | 2.99 / 1.00 / 0.06 | 0.21% | 8.4 | 119 |
| 1 | 32K | 16 | pace48 | 3.97 | 4.23 | 4.13 | 4.23 | 1.067 | 1.042 | 2.99 / 1.00 / 0.01 | 0.24% | 6.1 | 163 |
| 1 | 32K | 2 | fp32 | 3.19 | 3.47 | 3.35 | 3.47 | 1.086 | 1.051 | 2.99 / 0.19 / 0.05 | 0.28% | 8.9 | 113 |
| 1 | 32K | 2 | s8ef | 3.21 | 3.47 | 3.37 | 3.47 | 1.082 | 1.050 | 2.99 / 0.19 / 0.06 | 0.28% | 8.4 | 119 |
| 1 | 32K | 2 | pace48 | 3.16 | 3.44 | 3.32 | 3.44 | 1.089 | 1.052 | 2.99 / 0.19 / 0.01 | 0.32% | 6.0 | 166 |
| 1 | 32K | 4 | fp32 | 3.32 | 3.59 | 3.48 | 3.59 | 1.083 | 1.049 | 2.99 / 0.31 / 0.05 | 0.27% | 9.0 | 111 |
| 1 | 32K | 4 | s8ef | 3.33 | 3.59 | 3.49 | 3.59 | 1.079 | 1.049 | 2.99 / 0.31 / 0.06 | 0.27% | 8.6 | 117 |
| 1 | 32K | 4 | pace48 | 3.28 | 3.57 | 3.44 | 3.57 | 1.087 | 1.050 | 2.99 / 0.31 / 0.01 | 0.31% | 6.2 | 162 |
| 1 | 32K | prog | fp32 | 3.19 | 3.47 | 3.35 | 3.47 | 1.086 | 1.051 | 2.99 / 0.19 / 0.05 | 0.28% | 9.0 | 111 |
| 1 | 32K | prog | s8ef | 3.21 | 3.47 | 3.37 | 3.47 | 1.082 | 1.050 | 2.99 / 0.19 / 0.06 | 0.28% | 8.6 | 116 |
| 1 | 32K | prog | pace48 | 3.16 | 3.44 | 3.32 | 3.44 | 1.089 | 1.052 | 2.99 / 0.19 / 0.01 | 0.32% | 6.1 | 164 |
| 1 | 64K | 16 | fp32 | 5.01 | 5.39 | 5.17 | 5.39 | 1.078 | 1.032 | 2.99 / 2.00 / 0.05 | 0.17% | 8.6 | 117 |
| 1 | 64K | 16 | s8ef | 5.02 | 5.39 | 5.18 | 5.39 | 1.075 | 1.032 | 2.99 / 2.00 / 0.06 | 0.17% | 8.2 | 122 |
| 1 | 64K | 16 | pace48 | 4.97 | 5.39 | 5.13 | 5.39 | 1.085 | 1.033 | 2.99 / 2.00 / 0.01 | 0.19% | 6.0 | 165 |
| 1 | 64K | 2 | fp32 | 3.38 | 3.78 | 3.54 | 3.78 | 1.119 | 1.048 | 2.99 / 0.38 / 0.05 | 0.27% | 5.8 | 171 |
| 1 | 64K | 2 | s8ef | 3.39 | 3.78 | 3.55 | 3.78 | 1.114 | 1.048 | 2.99 / 0.38 / 0.06 | 0.27% | 6.6 | 152 |
| 1 | 64K | 2 | pace48 | 3.34 | 3.75 | 3.51 | 3.75 | 1.122 | 1.049 | 2.99 / 0.38 / 0.01 | 0.31% | 5.2 | 193 |
| 1 | 64K | 4 | fp32 | 3.63 | 4.03 | 3.79 | 4.03 | 1.110 | 1.044 | 2.99 / 0.63 / 0.05 | 0.25% | 8.8 | 114 |
| 1 | 64K | 4 | s8ef | 3.64 | 4.03 | 3.80 | 4.03 | 1.106 | 1.044 | 2.99 / 0.63 / 0.06 | 0.25% | 8.1 | 123 |
| 1 | 64K | 4 | pace48 | 3.59 | 4.00 | 3.76 | 4.00 | 1.114 | 1.045 | 2.99 / 0.63 / 0.01 | 0.28% | 5.8 | 172 |
| 1 | 64K | prog | fp32 | 3.38 | 3.78 | 3.54 | 3.78 | 1.119 | 1.048 | 2.99 / 0.38 / 0.05 | 0.27% | 8.1 | 124 |
| 1 | 64K | prog | s8ef | 3.39 | 3.78 | 3.55 | 3.78 | 1.114 | 1.048 | 2.99 / 0.38 / 0.06 | 0.27% | 7.5 | 133 |
| 1 | 64K | prog | pace48 | 3.34 | 3.75 | 3.51 | 3.75 | 1.122 | 1.049 | 2.99 / 0.38 / 0.01 | 0.31% | 5.2 | 194 |
| 1 | 128K | 16 | fp32 | 7.01 | 7.71 | 7.17 | 7.71 | 1.100 | 1.023 | 2.99 / 4.00 / 0.05 | 0.12% | 8.1 | 123 |
| 1 | 128K | 16 | s8ef | 7.02 | 7.71 | 7.18 | 7.71 | 1.098 | 1.023 | 2.99 / 4.00 / 0.06 | 0.12% | 7.8 | 128 |
| 1 | 128K | 16 | pace48 | 6.97 | 7.70 | 7.13 | 7.70 | 1.105 | 1.024 | 2.99 / 4.00 / 0.01 | 0.14% | 5.7 | 175 |
| 1 | 128K | 2 | fp32 | 3.76 | 4.47 | 3.92 | 4.47 | 1.189 | 1.043 | 2.99 / 0.75 / 0.05 | 0.24% | 8.2 | 121 |
| 1 | 128K | 2 | s8ef | 3.77 | 4.47 | 3.93 | 4.47 | 1.185 | 1.043 | 2.99 / 0.75 / 0.06 | 0.24% | 6.6 | 151 |
| 1 | 128K | 2 | pace48 | 3.72 | 4.43 | 3.88 | 4.43 | 1.191 | 1.044 | 2.99 / 0.75 / 0.01 | 0.28% | 5.0 | 201 |
| 1 | 128K | 4 | fp32 | 4.26 | 4.97 | 4.42 | 4.97 | 1.167 | 1.038 | 2.99 / 1.25 / 0.05 | 0.21% | 8.5 | 118 |
| 1 | 128K | 4 | s8ef | 4.27 | 4.97 | 4.43 | 4.97 | 1.163 | 1.038 | 2.99 / 1.25 / 0.06 | 0.21% | 7.0 | 142 |
| 1 | 128K | 4 | pace48 | 4.22 | 4.93 | 4.38 | 4.93 | 1.169 | 1.039 | 2.99 / 1.25 / 0.01 | 0.24% | 5.2 | 192 |
| 1 | 128K | prog | fp32 | 3.76 | 4.47 | 3.92 | 4.47 | 1.189 | 1.043 | 2.99 / 0.75 / 0.05 | 0.24% | 8.4 | 119 |
| 1 | 128K | prog | s8ef | 3.77 | 4.47 | 3.93 | 4.47 | 1.185 | 1.043 | 2.99 / 0.75 / 0.06 | 0.24% | 6.5 | 154 |
| 1 | 128K | prog | pace48 | 3.72 | 4.43 | 3.88 | 4.43 | 1.191 | 1.044 | 2.99 / 0.75 / 0.01 | 0.28% | 5.0 | 198 |
| 4 | 16K | 16 | fp32 | 5.15 | 6.06 | 5.31 | 6.06 | 1.177 | 1.032 | 2.99 / 2.00 / 0.19 | 0.17% | 35.8 | 112 |
| 4 | 16K | 16 | s8ef | 5.20 | 6.06 | 5.37 | 6.06 | 1.166 | 1.033 | 2.99 / 2.01 / 0.24 | 0.17% | 34.2 | 117 |
| 4 | 16K | 16 | pace48 | 5.00 | 5.56 | 5.18 | 5.56 | 1.112 | 1.036 | 2.99 / 2.01 / 0.04 | 0.25% | 24.7 | 162 |
| 4 | 16K | 2 | fp32 | 3.53 | 4.45 | 3.69 | 4.45 | 1.263 | 1.047 | 2.99 / 0.38 / 0.19 | 0.32% | 35.7 | 112 |
| 4 | 16K | 2 | s8ef | 3.58 | 4.45 | 3.74 | 4.45 | 1.245 | 1.046 | 2.99 / 0.38 / 0.24 | 0.31% | 33.9 | 118 |
| 4 | 16K | 2 | pace48 | 3.38 | 3.85 | 3.55 | 3.85 | 1.139 | 1.051 | 2.99 / 0.38 / 0.04 | 0.45% | 24.3 | 164 |
| 4 | 16K | 4 | fp32 | 3.78 | 4.70 | 3.94 | 4.70 | 1.245 | 1.044 | 2.99 / 0.63 / 0.19 | 0.29% | 36.1 | 111 |
| 4 | 16K | 4 | s8ef | 3.83 | 4.70 | 3.99 | 4.70 | 1.229 | 1.044 | 2.99 / 0.63 / 0.24 | 0.28% | 34.4 | 116 |
| 4 | 16K | 4 | pace48 | 3.63 | 4.11 | 3.80 | 4.11 | 1.133 | 1.048 | 2.99 / 0.63 / 0.04 | 0.41% | 25.1 | 159 |
| 4 | 16K | prog | fp32 | 3.53 | 4.45 | 3.69 | 4.45 | 1.263 | 1.047 | 2.99 / 0.38 / 0.19 | 0.32% | 36.2 | 111 |
| 4 | 16K | prog | s8ef | 3.58 | 4.45 | 3.74 | 4.45 | 1.245 | 1.046 | 2.99 / 0.38 / 0.24 | 0.31% | 32.7 | 122 |
| 4 | 16K | prog | pace48 | 3.38 | 3.85 | 3.55 | 3.92 | 1.160 | 1.051 | 2.99 / 0.38 / 0.04 | 0.45% | 24.9 | 160 |
| 4 | 32K | 16 | fp32 | 7.15 | 8.06 | 7.31 | 8.06 | 1.128 | 1.023 | 2.99 / 4.00 / 0.19 | 0.12% | 35.3 | 113 |
| 4 | 32K | 16 | s8ef | 7.20 | 8.06 | 7.37 | 8.06 | 1.120 | 1.024 | 2.99 / 4.01 / 0.24 | 0.12% | 33.6 | 119 |
| 4 | 32K | 16 | pace48 | 7.00 | 7.56 | 7.18 | 7.56 | 1.080 | 1.025 | 2.99 / 4.01 / 0.04 | 0.18% | 24.1 | 166 |
| 4 | 32K | 2 | fp32 | 3.90 | 4.83 | 4.07 | 4.83 | 1.237 | 1.042 | 2.99 / 0.75 / 0.19 | 0.29% | 35.2 | 114 |
| 4 | 32K | 2 | s8ef | 3.95 | 4.83 | 4.12 | 4.83 | 1.222 | 1.042 | 2.99 / 0.75 / 0.24 | 0.29% | 33.4 | 120 |
| 4 | 32K | 2 | pace48 | 3.75 | 4.22 | 3.92 | 4.22 | 1.125 | 1.046 | 2.99 / 0.76 / 0.04 | 0.41% | 23.9 | 167 |
| 4 | 32K | 4 | fp32 | 4.40 | 5.33 | 4.57 | 5.33 | 1.210 | 1.038 | 2.99 / 1.25 / 0.19 | 0.25% | 35.9 | 111 |
| 4 | 32K | 4 | s8ef | 4.45 | 5.33 | 4.62 | 5.33 | 1.197 | 1.037 | 2.99 / 1.26 / 0.24 | 0.24% | 34.2 | 117 |
| 4 | 32K | 4 | pace48 | 4.25 | 4.74 | 4.42 | 4.74 | 1.114 | 1.041 | 2.99 / 1.26 / 0.04 | 0.35% | 24.6 | 163 |
| 4 | 32K | prog | fp32 | 3.90 | 4.83 | 4.07 | 4.83 | 1.237 | 1.042 | 2.99 / 0.75 / 0.19 | 0.29% | 34.4 | 116 |
| 4 | 32K | prog | s8ef | 3.95 | 4.83 | 4.12 | 4.83 | 1.222 | 1.042 | 2.99 / 0.75 / 0.24 | 0.29% | 32.8 | 122 |
| 4 | 32K | prog | pace48 | 3.75 | 4.22 | 3.92 | 4.23 | 1.127 | 1.046 | 2.99 / 0.76 / 0.04 | 0.41% | 23.4 | 171 |
| 4 | 64K | 16 | fp32 | 11.15 | 12.06 | 11.31 | 12.06 | 1.082 | 1.015 | 2.99 / 8.00 / 0.19 | 0.08% | 29.9 | 134 |
| 4 | 64K | 16 | s8ef | 11.20 | 12.06 | 11.37 | 12.06 | 1.077 | 1.015 | 2.99 / 8.01 / 0.24 | 0.08% | 29.6 | 135 |
| 4 | 64K | 16 | pace48 | 11.00 | 11.62 | 11.18 | 11.62 | 1.056 | 1.016 | 2.99 / 8.01 / 0.04 | 0.11% | 20.2 | 198 |
| 4 | 64K | 2 | fp32 | 4.65 | 5.58 | 4.82 | 5.58 | 1.199 | 1.036 | 2.99 / 1.50 / 0.19 | 0.24% | 34.4 | 116 |
| 4 | 64K | 2 | s8ef | 4.70 | 5.58 | 4.87 | 5.58 | 1.187 | 1.035 | 2.99 / 1.50 / 0.24 | 0.24% | 30.5 | 131 |
| 4 | 64K | 2 | pace48 | 4.50 | 5.06 | 4.67 | 5.06 | 1.124 | 1.038 | 2.99 / 1.51 / 0.04 | 0.34% | 22.2 | 180 |
| 4 | 64K | 4 | fp32 | 5.65 | 6.58 | 5.82 | 6.58 | 1.164 | 1.029 | 2.99 / 2.50 / 0.19 | 0.19% | 32.5 | 123 |
| 4 | 64K | 4 | s8ef | 5.70 | 6.58 | 5.87 | 6.58 | 1.154 | 1.029 | 2.99 / 2.51 / 0.24 | 0.19% | 30.8 | 130 |
| 4 | 64K | 4 | pace48 | 5.50 | 6.07 | 5.67 | 6.07 | 1.104 | 1.031 | 2.99 / 2.51 / 0.04 | 0.27% | 22.9 | 175 |
| 4 | 64K | prog | fp32 | 4.65 | 5.58 | 4.82 | 5.58 | 1.199 | 1.036 | 2.99 / 1.50 / 0.19 | 0.24% | 29.1 | 138 |
| 4 | 64K | prog | s8ef | 4.70 | 5.58 | 4.87 | 5.58 | 1.187 | 1.035 | 2.99 / 1.50 / 0.24 | 0.24% | 26.6 | 150 |
| 4 | 64K | prog | pace48 | 4.50 | 5.06 | 4.67 | 5.06 | 1.124 | 1.038 | 2.99 / 1.51 / 0.04 | 0.34% | 19.0 | 210 |
| 4 | 128K | 16 | fp32 | 19.15 | 20.06 | 19.31 | 20.06 | 1.048 | 1.009 | 2.99 / 16.00 / 0.19 | 0.05% | 32.1 | 125 |
| 4 | 128K | 16 | s8ef | 19.20 | 20.06 | 19.37 | 20.06 | 1.045 | 1.009 | 2.99 / 16.01 / 0.24 | 0.05% | 25.2 | 159 |
| 4 | 128K | 16 | pace48 | 19.00 | 19.93 | 19.18 | 19.93 | 1.049 | 1.009 | 2.99 / 16.01 / 0.04 | 0.07% | 18.7 | 214 |
| 4 | 128K | 2 | fp32 | 6.15 | 7.08 | 6.32 | 7.08 | 1.151 | 1.027 | 2.99 / 3.00 / 0.19 | 0.19% | 32.4 | 124 |
| 4 | 128K | 2 | s8ef | 6.20 | 7.08 | 6.37 | 7.08 | 1.141 | 1.027 | 2.99 / 3.00 / 0.24 | 0.18% | 25.7 | 156 |
| 4 | 128K | 2 | pace48 | 6.00 | 6.85 | 6.17 | 6.85 | 1.140 | 1.029 | 2.99 / 3.01 / 0.04 | 0.26% | 19.5 | 205 |
| 4 | 128K | 4 | fp32 | 8.15 | 9.08 | 8.32 | 9.08 | 1.113 | 1.020 | 2.99 / 5.00 / 0.19 | 0.14% | 28.6 | 140 |
| 4 | 128K | 4 | s8ef | 8.20 | 9.08 | 8.37 | 9.08 | 1.107 | 1.020 | 2.99 / 5.01 / 0.24 | 0.13% | 22.7 | 176 |
| 4 | 128K | 4 | pace48 | 8.00 | 8.86 | 8.17 | 8.86 | 1.107 | 1.022 | 2.99 / 5.01 / 0.04 | 0.19% | 19.5 | 206 |
| 4 | 128K | prog | fp32 | 6.15 | 7.08 | 6.32 | 7.08 | 1.151 | 1.027 | 2.99 / 3.00 / 0.19 | 0.19% | 31.0 | 129 |
| 4 | 128K | prog | s8ef | 6.20 | 7.08 | 6.37 | 7.08 | 1.141 | 1.027 | 2.99 / 3.00 / 0.24 | 0.18% | 25.0 | 160 |
| 4 | 128K | prog | pace48 | 6.00 | 6.85 | 6.17 | 6.85 | 1.140 | 1.029 | 2.99 / 3.01 / 0.04 | 0.26% | 18.5 | 216 |
| 16 | 16K | 16 | fp32 | 11.72 | 15.27 | 12.05 | 15.27 | 1.302 | 1.028 | 2.99 / 8.02 / 0.77 | 0.07% | 143.3 | 112 |
| 16 | 16K | 16 | s8ef | 11.92 | 15.27 | 12.27 | 15.27 | 1.281 | 1.029 | 2.99 / 8.03 / 0.97 | 0.07% | 114.3 | 140 |
| 16 | 16K | 16 | pace48 | 11.13 | 13.25 | 11.50 | 13.25 | 1.191 | 1.034 | 2.99 / 8.05 / 0.18 | 0.21% | 84.7 | 189 |
| 16 | 16K | 2 | fp32 | 5.24 | 8.83 | 5.42 | 8.83 | 1.686 | 1.035 | 2.99 / 1.52 / 0.77 | 0.39% | 142.0 | 113 |
| 16 | 16K | 2 | s8ef | 5.43 | 8.83 | 5.69 | 8.83 | 1.625 | 1.048 | 2.99 / 1.52 / 0.97 | 0.37% | 133.3 | 120 |
| 16 | 16K | 2 | pace48 | 4.64 | 6.40 | 4.88 | 6.40 | 1.381 | 1.051 | 2.99 / 1.52 / 0.18 | 0.76% | 96.3 | 166 |
| 16 | 16K | 4 | fp32 | 6.24 | 9.82 | 6.42 | 9.82 | 1.575 | 1.029 | 2.99 / 2.52 / 0.77 | 0.30% | 145.1 | 110 |
| 16 | 16K | 4 | s8ef | 6.43 | 9.82 | 6.69 | 9.82 | 1.527 | 1.040 | 2.99 / 2.52 / 0.97 | 0.28% | 135.6 | 118 |
| 16 | 16K | 4 | pace48 | 5.64 | 7.46 | 5.88 | 7.46 | 1.323 | 1.043 | 2.99 / 2.53 / 0.18 | 0.60% | 98.0 | 163 |
| 16 | 16K | prog | fp32 | 5.24 | 8.83 | 5.42 | 8.83 | 1.686 | 1.035 | 2.99 / 1.52 / 0.77 | 0.39% | 136.3 | 117 |
| 16 | 16K | prog | s8ef | 5.43 | 8.83 | 5.69 | 8.83 | 1.625 | 1.048 | 2.99 / 1.52 / 0.97 | 0.37% | 130.9 | 122 |
| 16 | 16K | prog | pace48 | 4.64 | 6.40 | 4.88 | 6.69 | 1.442 | 1.051 | 2.99 / 1.52 / 0.18 | 0.76% | 94.8 | 169 |
| 16 | 32K | 16 | fp32 | 19.72 | 23.27 | 20.07 | 23.27 | 1.180 | 1.017 | 2.99 / 16.02 / 0.77 | 0.04% | 116.3 | 138 |
| 16 | 32K | 16 | s8ef | 19.92 | 23.27 | 20.28 | 23.27 | 1.168 | 1.018 | 2.99 / 16.03 / 0.97 | 0.04% | 93.8 | 171 |
| 16 | 32K | 16 | pace48 | 19.13 | 21.25 | 19.52 | 21.25 | 1.111 | 1.021 | 2.99 / 16.05 / 0.18 | 0.13% | 73.2 | 219 |
| 16 | 32K | 2 | fp32 | 6.74 | 10.33 | 6.92 | 10.33 | 1.533 | 1.027 | 2.99 / 3.02 / 0.77 | 0.30% | 140.0 | 114 |
| 16 | 32K | 2 | s8ef | 6.93 | 10.33 | 7.19 | 10.33 | 1.490 | 1.037 | 2.99 / 3.02 / 0.97 | 0.29% | 129.0 | 124 |
| 16 | 32K | 2 | pace48 | 6.14 | 7.90 | 6.38 | 7.90 | 1.288 | 1.039 | 2.99 / 3.02 / 0.18 | 0.58% | 92.2 | 174 |
| 16 | 32K | 4 | fp32 | 8.74 | 12.32 | 8.92 | 12.32 | 1.411 | 1.021 | 2.99 / 5.02 / 0.77 | 0.21% | 143.8 | 111 |
| 16 | 32K | 4 | s8ef | 8.93 | 12.32 | 9.19 | 12.32 | 1.380 | 1.029 | 2.99 / 5.02 / 0.97 | 0.21% | 129.5 | 124 |
| 16 | 32K | 4 | pace48 | 8.14 | 9.96 | 8.38 | 9.96 | 1.224 | 1.030 | 2.99 / 5.03 / 0.18 | 0.42% | 93.5 | 171 |
| 16 | 32K | prog | fp32 | 6.74 | 10.33 | 6.92 | 10.33 | 1.533 | 1.027 | 2.99 / 3.02 / 0.77 | 0.30% | 135.4 | 118 |
| 16 | 32K | prog | s8ef | 6.93 | 10.33 | 7.19 | 10.33 | 1.490 | 1.037 | 2.99 / 3.02 / 0.97 | 0.29% | 127.7 | 125 |
| 16 | 32K | prog | pace48 | 6.14 | 7.90 | 6.38 | 7.94 | 1.293 | 1.039 | 2.99 / 3.02 / 0.18 | 0.58% | 90.8 | 176 |
| 16 | 64K | 16 | fp32 | 35.72 | 39.27 | 36.10 | 39.27 | 1.099 | 1.011 | 2.99 / 32.02 / 0.77 | 0.02% | 81.0 | 197 |
| 16 | 64K | 16 | s8ef | 35.92 | 39.27 | 36.31 | 39.27 | 1.093 | 1.011 | 2.99 / 32.03 / 0.97 | 0.02% | 69.0 | 232 |
| 16 | 64K | 16 | pace48 | 35.13 | 37.25 | 35.55 | 37.25 | 1.061 | 1.012 | 2.99 / 32.05 / 0.18 | 0.07% | 57.1 | 280 |
| 16 | 64K | 2 | fp32 | 9.74 | 13.33 | 9.99 | 13.33 | 1.369 | 1.026 | 2.99 / 6.02 / 0.77 | 0.21% | 137.8 | 116 |
| 16 | 64K | 2 | s8ef | 9.93 | 13.33 | 10.19 | 13.33 | 1.342 | 1.026 | 2.99 / 6.02 / 0.97 | 0.21% | 116.2 | 138 |
| 16 | 64K | 2 | pace48 | 9.14 | 10.90 | 9.41 | 10.90 | 1.193 | 1.030 | 2.99 / 6.02 / 0.18 | 0.40% | 85.0 | 188 |
| 16 | 64K | 4 | fp32 | 13.74 | 17.32 | 13.99 | 17.32 | 1.261 | 1.018 | 2.99 / 10.02 / 0.77 | 0.14% | 141.4 | 113 |
| 16 | 64K | 4 | s8ef | 13.93 | 17.32 | 14.19 | 17.32 | 1.243 | 1.019 | 2.99 / 10.02 / 0.97 | 0.13% | 115.2 | 139 |
| 16 | 64K | 4 | pace48 | 13.14 | 14.96 | 13.41 | 14.96 | 1.139 | 1.021 | 2.99 / 10.03 / 0.18 | 0.26% | 85.7 | 187 |
| 16 | 64K | prog | fp32 | 9.74 | 13.33 | 9.99 | 13.33 | 1.369 | 1.026 | 2.99 / 6.02 / 0.77 | 0.21% | 132.3 | 121 |
| 16 | 64K | prog | s8ef | 9.93 | 13.33 | 10.19 | 13.33 | 1.342 | 1.026 | 2.99 / 6.02 / 0.97 | 0.21% | 112.4 | 142 |
| 16 | 64K | prog | pace48 | 9.14 | 10.90 | 9.41 | 10.90 | 1.193 | 1.030 | 2.99 / 6.02 / 0.18 | 0.40% | 80.8 | 198 |
| 16 | 128K | 16 | fp32 | 67.72 | 71.27 | 68.16 | 71.27 | 1.052 | 1.006 | 2.99 / 64.02 / 0.77 | 0.01% | 50.2 | 319 |
| 16 | 128K | 16 | s8ef | 67.92 | 71.27 | 68.38 | 71.27 | 1.049 | 1.007 | 2.99 / 64.03 / 0.97 | 0.01% | 45.1 | 355 |
| 16 | 128K | 16 | pace48 | 67.13 | 69.25 | 67.61 | 69.25 | 1.032 | 1.007 | 2.99 / 64.05 / 0.18 | 0.04% | 39.7 | 403 |
| 16 | 128K | 2 | fp32 | 15.74 | 19.33 | 16.18 | 19.33 | 1.228 | 1.028 | 2.99 / 12.02 / 0.77 | 0.13% | 117.7 | 136 |
| 16 | 128K | 2 | s8ef | 15.93 | 19.33 | 16.37 | 19.33 | 1.213 | 1.028 | 2.99 / 12.02 / 0.97 | 0.13% | 96.0 | 167 |
| 16 | 128K | 2 | pace48 | 15.14 | 16.90 | 15.60 | 16.90 | 1.117 | 1.031 | 2.99 / 12.02 / 0.18 | 0.24% | 73.6 | 217 |
| 16 | 128K | 4 | fp32 | 23.74 | 27.32 | 24.17 | 27.32 | 1.151 | 1.018 | 2.99 / 20.02 / 0.77 | 0.08% | 113.5 | 141 |
| 16 | 128K | 4 | s8ef | 23.93 | 27.32 | 24.37 | 27.32 | 1.142 | 1.019 | 2.99 / 20.02 / 0.97 | 0.08% | 93.6 | 171 |
| 16 | 128K | 4 | pace48 | 23.14 | 24.96 | 23.60 | 24.96 | 1.079 | 1.020 | 2.99 / 20.03 / 0.18 | 0.15% | 73.0 | 219 |
| 16 | 128K | prog | fp32 | 15.74 | 19.33 | 16.18 | 19.33 | 1.228 | 1.028 | 2.99 / 12.02 / 0.77 | 0.13% | 117.3 | 136 |
| 16 | 128K | prog | s8ef | 15.93 | 19.33 | 16.37 | 19.33 | 1.213 | 1.028 | 2.99 / 12.02 / 0.97 | 0.13% | 94.4 | 169 |
| 16 | 128K | prog | pace48 | 15.14 | 16.90 | 15.60 | 16.90 | 1.117 | 1.031 | 2.99 / 12.02 / 0.18 | 0.24% | 72.7 | 220 |

## KV4 -> KV2 saving (GiB): projected = formula difference

| batch | ctx | state | projected | prefill | decode | overall | overall/projected | prog (overall) saving vs KV4 | prog / projected |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 16K | fp32 | 0.06 | 0.06 | 0.06 | 0.06 | 0.992 | 0.06 | 0.992 |
| 1 | 16K | s8ef | 0.06 | 0.06 | 0.06 | 0.06 | 0.992 | 0.06 | 0.992 |
| 1 | 16K | pace48 | 0.06 | 0.07 | 0.06 | 0.07 | 1.056 | 0.07 | 1.056 |
| 1 | 32K | fp32 | 0.12 | 0.12 | 0.12 | 0.12 | 0.996 | 0.12 | 0.996 |
| 1 | 32K | s8ef | 0.12 | 0.12 | 0.12 | 0.12 | 0.996 | 0.12 | 0.996 |
| 1 | 32K | pace48 | 0.12 | 0.13 | 0.13 | 0.13 | 1.028 | 0.13 | 1.028 |
| 1 | 64K | fp32 | 0.25 | 0.25 | 0.25 | 0.25 | 0.998 | 0.25 | 0.998 |
| 1 | 64K | s8ef | 0.25 | 0.25 | 0.25 | 0.25 | 0.998 | 0.25 | 0.998 |
| 1 | 64K | pace48 | 0.25 | 0.25 | 0.25 | 0.25 | 1.014 | 0.25 | 1.014 |
| 1 | 128K | fp32 | 0.50 | 0.50 | 0.50 | 0.50 | 0.999 | 0.50 | 0.999 |
| 1 | 128K | s8ef | 0.50 | 0.50 | 0.50 | 0.50 | 0.999 | 0.50 | 0.999 |
| 1 | 128K | pace48 | 0.50 | 0.50 | 0.50 | 0.50 | 1.007 | 0.50 | 1.007 |
| 4 | 16K | fp32 | 0.25 | 0.25 | 0.25 | 0.25 | 0.992 | 0.25 | 0.992 |
| 4 | 16K | s8ef | 0.25 | 0.25 | 0.25 | 0.25 | 0.992 | 0.25 | 0.992 |
| 4 | 16K | pace48 | 0.25 | 0.26 | 0.25 | 0.26 | 1.056 | 0.19 | 0.773 |
| 4 | 32K | fp32 | 0.50 | 0.50 | 0.50 | 0.50 | 0.996 | 0.50 | 0.996 |
| 4 | 32K | s8ef | 0.50 | 0.50 | 0.50 | 0.50 | 0.996 | 0.50 | 0.996 |
| 4 | 32K | pace48 | 0.50 | 0.51 | 0.50 | 0.51 | 1.028 | 0.51 | 1.011 |
| 4 | 64K | fp32 | 1.00 | 1.00 | 1.00 | 1.00 | 0.998 | 1.00 | 0.998 |
| 4 | 64K | s8ef | 1.00 | 1.00 | 1.00 | 1.00 | 0.998 | 1.00 | 0.998 |
| 4 | 64K | pace48 | 1.00 | 1.01 | 1.00 | 1.01 | 1.014 | 1.01 | 1.014 |
| 4 | 128K | fp32 | 2.00 | 2.00 | 2.00 | 2.00 | 0.999 | 2.00 | 0.999 |
| 4 | 128K | s8ef | 2.00 | 2.00 | 2.00 | 2.00 | 0.999 | 2.00 | 0.999 |
| 4 | 128K | pace48 | 2.00 | 2.01 | 2.00 | 2.01 | 1.007 | 2.01 | 1.007 |
| 16 | 16K | fp32 | 1.00 | 0.99 | 1.00 | 0.99 | 0.992 | 0.99 | 0.992 |
| 16 | 16K | s8ef | 1.00 | 0.99 | 1.00 | 0.99 | 0.992 | 0.99 | 0.992 |
| 16 | 16K | pace48 | 1.00 | 1.05 | 1.00 | 1.05 | 1.056 | 0.77 | 0.773 |
| 16 | 32K | fp32 | 2.00 | 1.99 | 2.00 | 1.99 | 0.996 | 1.99 | 0.996 |
| 16 | 32K | s8ef | 2.00 | 1.99 | 2.00 | 1.99 | 0.996 | 1.99 | 0.996 |
| 16 | 32K | pace48 | 2.00 | 2.05 | 2.00 | 2.05 | 1.028 | 2.02 | 1.011 |
| 16 | 64K | fp32 | 4.00 | 3.99 | 4.00 | 3.99 | 0.998 | 3.99 | 0.998 |
| 16 | 64K | s8ef | 4.00 | 3.99 | 4.00 | 3.99 | 0.998 | 3.99 | 0.998 |
| 16 | 64K | pace48 | 4.00 | 4.05 | 4.00 | 4.05 | 1.014 | 4.05 | 1.014 |
| 16 | 128K | fp32 | 8.00 | 7.99 | 8.00 | 7.99 | 0.999 | 7.99 | 0.999 |
| 16 | 128K | s8ef | 8.00 | 7.99 | 8.00 | 7.99 | 0.999 | 7.99 | 0.999 |
| 16 | 128K | pace48 | 8.00 | 8.05 | 8.00 | 8.05 | 1.007 | 8.05 | 1.007 |

## Transients: shrink (prog, at N/2 tokens) and S8EF snapshot (GiB)

| KV | batch | ctx | phase | before | peak | after | transient over before | sec |
|---|---|---|---|---|---|---|---|---|
| 16 | 1 | 16K | snapshot | 3.54 | 3.56 | 3.56 | 0.02 | 0.00 |
| 16 | 1 | 32K | snapshot | 4.04 | 4.06 | 4.06 | 0.02 | 0.00 |
| 16 | 1 | 64K | snapshot | 5.04 | 5.06 | 5.06 | 0.02 | 0.00 |
| 16 | 1 | 128K | snapshot | 7.04 | 7.06 | 7.06 | 0.02 | 0.00 |
| 16 | 1 | 128K | snapshot_kv16_to_kv4 | 7.07 | 7.13 | 4.30 | 0.05 | 0.10 |
| 16 | 16 | 16K | snapshot | 11.78 | 12.07 | 11.98 | 0.29 | 0.00 |
| 16 | 16 | 32K | snapshot | 19.78 | 20.07 | 19.98 | 0.29 | 0.00 |
| 16 | 16 | 64K | snapshot | 35.78 | 36.07 | 35.98 | 0.29 | 0.00 |
| 16 | 16 | 128K | snapshot | 67.78 | 68.07 | 67.98 | 0.29 | 0.00 |
| 16 | 16 | 128K | snapshot_kv16_to_kv4 | 68.27 | 69.11 | 23.93 | 0.84 | 1.99 |
| 16 | 16 | 16K | snapshot | 16.63 | 16.92 | 16.83 | 0.29 | 0.00 |
| 16 | 16 | 16K | snapshot_kv16_to_kv4 | 17.12 | 17.96 | 11.28 | 0.84 | 0.26 |
| 16 | 1 | 16K | snapshot | 8.39 | 8.41 | 8.40 | 0.02 | 0.00 |
| 16 | 1 | 16K | snapshot_kv16_to_kv4 | 8.42 | 8.47 | 8.06 | 0.05 | 0.01 |
| 16 | 4 | 16K | snapshot | 5.19 | 5.26 | 5.24 | 0.07 | 0.00 |
| 16 | 4 | 32K | snapshot | 7.19 | 7.26 | 7.24 | 0.07 | 0.00 |
| 16 | 4 | 64K | snapshot | 11.19 | 11.26 | 11.24 | 0.07 | 0.00 |
| 16 | 4 | 128K | snapshot | 19.19 | 19.26 | 19.24 | 0.07 | 0.00 |
| 16 | 4 | 128K | snapshot_kv16_to_kv4 | 19.31 | 19.52 | 8.23 | 0.21 | 0.34 |
| 16 | 4 | 16K | snapshot | 10.04 | 10.11 | 10.09 | 0.07 | 0.00 |
| 16 | 4 | 16K | snapshot_kv16_to_kv4 | 10.16 | 10.37 | 8.70 | 0.21 | 0.05 |
| 2 | 1 | 16K | snapshot | 3.14 | 3.16 | 3.15 | 0.02 | 0.00 |
| 2 | 1 | 32K | snapshot | 3.23 | 3.25 | 3.24 | 0.02 | 0.00 |
| 2 | 1 | 64K | snapshot | 3.42 | 3.44 | 3.43 | 0.02 | 0.00 |
| 2 | 1 | 128K | snapshot | 3.79 | 3.81 | 3.81 | 0.02 | 0.00 |
| 2 | 16 | 16K | snapshot | 5.28 | 5.57 | 5.48 | 0.29 | 0.00 |
| 2 | 16 | 32K | snapshot | 6.78 | 7.07 | 6.98 | 0.29 | 0.00 |
| 2 | 16 | 64K | snapshot | 9.78 | 10.07 | 9.98 | 0.29 | 0.00 |
| 2 | 16 | 128K | snapshot | 15.78 | 16.07 | 15.98 | 0.29 | 0.00 |
| 2 | 16 | 16K | snapshot | 10.13 | 10.42 | 10.33 | 0.29 | 0.00 |
| 2 | 1 | 16K | snapshot | 7.99 | 8.00 | 8.00 | 0.02 | 0.00 |
| 2 | 4 | 16K | snapshot | 3.57 | 3.64 | 3.62 | 0.07 | 0.00 |
| 2 | 4 | 32K | snapshot | 3.94 | 4.01 | 3.99 | 0.07 | 0.00 |
| 2 | 4 | 64K | snapshot | 4.69 | 4.76 | 4.74 | 0.07 | 0.00 |
| 2 | 4 | 128K | snapshot | 6.19 | 6.26 | 6.24 | 0.07 | 0.00 |
| 2 | 4 | 16K | snapshot | 8.41 | 8.49 | 8.46 | 0.07 | 0.00 |
| 4 | 1 | 16K | snapshot | 3.20 | 3.22 | 3.21 | 0.02 | 0.00 |
| 4 | 1 | 32K | snapshot | 3.36 | 3.37 | 3.37 | 0.02 | 0.00 |
| 4 | 1 | 64K | snapshot | 3.67 | 3.69 | 3.68 | 0.02 | 0.00 |
| 4 | 1 | 128K | snapshot | 4.29 | 4.31 | 4.31 | 0.02 | 0.00 |
| 4 | 16 | 16K | snapshot | 6.28 | 6.57 | 6.48 | 0.29 | 0.00 |
| 4 | 16 | 32K | snapshot | 8.78 | 9.07 | 8.98 | 0.29 | 0.00 |
| 4 | 16 | 64K | snapshot | 13.78 | 14.07 | 13.98 | 0.29 | 0.00 |
| 4 | 16 | 128K | snapshot | 23.78 | 24.07 | 23.98 | 0.29 | 0.00 |
| 4 | 16 | 16K | snapshot | 11.13 | 11.42 | 11.33 | 0.29 | 0.00 |
| 4 | 1 | 16K | snapshot | 8.05 | 8.07 | 8.06 | 0.02 | 0.00 |
| 4 | 4 | 16K | snapshot | 3.82 | 3.89 | 3.87 | 0.07 | 0.00 |
| 4 | 4 | 32K | snapshot | 4.44 | 4.51 | 4.49 | 0.07 | 0.00 |
| 4 | 4 | 64K | snapshot | 5.69 | 5.76 | 5.74 | 0.07 | 0.00 |
| 4 | 4 | 128K | snapshot | 8.19 | 8.26 | 8.24 | 0.07 | 0.00 |
| 4 | 4 | 16K | snapshot | 8.66 | 8.74 | 8.71 | 0.07 | 0.00 |
| prog | 1 | 16K | shrink | 3.13 | 3.20 | 3.10 | 0.07 | 0.01 |
| prog | 1 | 16K | snapshot | 3.14 | 3.16 | 3.15 | 0.02 | 0.00 |
| prog | 1 | 32K | shrink | 3.21 | 3.28 | 3.14 | 0.07 | 0.02 |
| prog | 1 | 32K | snapshot | 3.23 | 3.25 | 3.24 | 0.02 | 0.00 |
| prog | 1 | 64K | shrink | 3.37 | 3.43 | 3.24 | 0.07 | 0.07 |
| prog | 1 | 64K | snapshot | 3.42 | 3.44 | 3.43 | 0.02 | 0.00 |
| prog | 1 | 128K | shrink | 3.68 | 3.74 | 3.42 | 0.07 | 0.08 |
| prog | 1 | 128K | snapshot | 3.79 | 3.81 | 3.81 | 0.02 | 0.00 |
| prog | 16 | 16K | shrink | 5.18 | 6.25 | 4.62 | 1.06 | 0.29 |
| prog | 16 | 16K | snapshot | 5.28 | 5.57 | 5.48 | 0.29 | 0.00 |
| prog | 16 | 32K | shrink | 6.43 | 7.50 | 5.37 | 1.06 | 0.37 |
| prog | 16 | 32K | snapshot | 6.78 | 7.07 | 6.98 | 0.29 | 0.00 |
| prog | 16 | 64K | shrink | 8.93 | 10.00 | 6.87 | 1.06 | 0.72 |
| prog | 16 | 64K | snapshot | 9.78 | 10.07 | 9.98 | 0.29 | 0.00 |
| prog | 16 | 128K | shrink | 13.93 | 15.00 | 9.87 | 1.06 | 1.42 |
| prog | 16 | 128K | snapshot | 15.78 | 16.07 | 15.98 | 0.29 | 0.00 |
| prog | 4 | 16K | shrink | 3.54 | 3.81 | 3.40 | 0.27 | 0.03 |
| prog | 4 | 16K | snapshot | 3.57 | 3.64 | 3.62 | 0.07 | 0.00 |
| prog | 4 | 32K | shrink | 3.85 | 4.12 | 3.59 | 0.27 | 0.07 |
| prog | 4 | 32K | snapshot | 3.94 | 4.01 | 3.99 | 0.07 | 0.00 |
| prog | 4 | 64K | shrink | 4.48 | 4.74 | 3.96 | 0.27 | 0.11 |
| prog | 4 | 64K | snapshot | 4.69 | 4.76 | 4.74 | 0.07 | 0.00 |
| prog | 4 | 128K | shrink | 5.73 | 5.99 | 4.71 | 0.27 | 0.22 |
| prog | 4 | 128K | snapshot | 6.19 | 6.26 | 6.24 | 0.07 | 0.00 |

## Live at the decode / prefill peak beyond the resident tensors (MiB)

- kv16 B1 16K fp32 prefill: peak 3.76 GiB (event replay 3.76), gdn_rule 230, kv_quant_append 112, model:forward 24, conv 16
- kv16 B1 16K fp32 decode: peak 3.67 GiB (event replay 3.67), kv_quant_append 129, w4_unpack 126, gdn_rule 48
- kv16 B1 16K s8ef decode: peak 3.68 GiB (event replay 3.68), w4_unpack 126, state_pack_unpack 61, kv_quant_append 2
- kv16 B1 16K pace48 decode: peak 3.63 GiB (event replay 3.63), w4_unpack 126
- kv16 B1 16K pace48 prefill: peak 3.69 GiB (event replay 3.69), w4_unpack 126, model:forward 35, kv_quant_append 32, state_pack_unpack 10
- kv16 B1 128K fp32 prefill: peak 7.71 GiB (event replay 7.71), kv_attention 648, kv_quant_append 112, gdn_rule 48, model:forward 25, model:apply_rotary_pos_emb 10
- kv16 B1 128K fp32 decode: peak 7.17 GiB (event replay 7.17), kv_quant_append 129, w4_unpack 126, gdn_rule 48
- kv16 B1 128K s8ef decode: peak 7.18 GiB (event replay 7.18), w4_unpack 126, state_pack_unpack 61, kv_quant_append 2
- kv16 B1 128K pace48 decode: peak 7.13 GiB (event replay 7.13), w4_unpack 126
- kv16 B1 128K pace48 prefill: peak 7.70 GiB (event replay 7.70), kv_attention 652, kv_quant_append 28, model:forward 23, state_pack_unpack 10, model:apply_rotary_pos_emb 9
- kv16 B16 16K fp32 prefill: peak 15.27 GiB (event replay 15.27), gdn_rule 3686, kv_quant_append 1792, model:forward 377, conv 257
- kv16 B16 16K fp32 decode: peak 12.05 GiB (event replay 12.05), kv_quant_append 1806, gdn_rule 768, kv_attention 277
- kv16 B16 16K s8ef decode: peak 12.27 GiB (event replay 12.27), state_pack_unpack 969, kv_attention 277, kv_quant_append 28
- kv16 B16 16K pace48 decode: peak 11.50 GiB (event replay 11.50), kv_attention 277, state_pack_unpack 20
- kv16 B16 16K pace48 prefill: peak 13.25 GiB (event replay 13.25), gdn_rule 950, kv_quant_append 448, model:forward 438, conv 233, state_pack_unpack 200
- kv16 B16 128K fp32 prefill: peak 71.27 GiB (event replay 71.27), gdn_rule 3686, kv_quant_append 1792, model:forward 377, conv 257
- kv16 B16 128K fp32 decode: peak 68.16 GiB (event replay 68.16), kv_quant_append 1806, gdn_rule 768, kv_attention 389
- kv16 B16 128K s8ef decode: peak 68.38 GiB (event replay 68.38), state_pack_unpack 969, kv_attention 389, kv_quant_append 28
- kv16 B16 128K pace48 decode: peak 67.61 GiB (event replay 67.61), kv_attention 389, state_pack_unpack 20
- kv16 B16 128K pace48 prefill: peak 69.25 GiB (event replay 69.25), gdn_rule 950, kv_quant_append 448, model:forward 438, conv 233, state_pack_unpack 200
- kv16 B16 16K fp32 prefill: peak 20.12 GiB (event replay 20.12), gdn_rule 3686, kv_quant_append 1792, model:forward 377, conv 257
- kv16 B16 16K fp32 decode: peak 16.90 GiB (event replay 16.90), kv_quant_append 1806, gdn_rule 768, kv_attention 277
- kv16 B16 16K s8ef decode: peak 17.11 GiB (event replay 17.11), state_pack_unpack 969, kv_attention 277, kv_quant_append 28
- kv16 B16 16K pace48 decode: peak 16.35 GiB (event replay 16.35), kv_attention 277, state_pack_unpack 20
- kv16 B16 16K pace48 prefill: peak 18.10 GiB (event replay 18.10), gdn_rule 950, kv_quant_append 448, model:forward 438, conv 233, state_pack_unpack 200
- kv16 B1 16K fp32 prefill: peak 8.61 GiB (event replay 8.61), gdn_rule 230, kv_quant_append 112, model:forward 24, conv 16
- kv16 B1 16K fp32 decode: peak 8.41 GiB (event replay 8.41), kv_quant_append 113, gdn_rule 48, kv_attention 17
- kv16 B1 16K s8ef decode: peak 8.42 GiB (event replay 8.42), state_pack_unpack 61, kv_attention 17, kv_quant_append 2
- kv16 B1 16K pace48 decode: peak 8.37 GiB (event replay 8.37), kv_attention 17, state_pack_unpack 1
- kv16 B1 16K pace48 prefill: peak 8.50 GiB (event replay 8.50), kv_attention 92, kv_quant_append 28, model:forward 23, state_pack_unpack 10, model:apply_rotary_pos_emb 9
- kv16 B4 16K fp32 prefill: peak 6.06 GiB (event replay 6.06), gdn_rule 922, kv_quant_append 448, model:forward 94, conv 64
- kv16 B4 16K fp32 decode: peak 5.31 GiB (event replay 5.31), kv_quant_append 516, gdn_rule 192, w4_unpack 126
- kv16 B4 16K s8ef decode: peak 5.37 GiB (event replay 5.37), state_pack_unpack 242, w4_unpack 126, kv_quant_append 8
- kv16 B4 16K pace48 decode: peak 5.18 GiB (event replay 5.18), w4_unpack 126, state_pack_unpack 2
- kv16 B4 16K pace48 prefill: peak 5.56 GiB (event replay 5.56), gdn_rule 237, kv_quant_append 112, model:forward 109, conv 58, state_pack_unpack 50
- kv16 B4 128K fp32 prefill: peak 20.06 GiB (event replay 20.06), gdn_rule 922, kv_quant_append 448, model:forward 94, conv 64
- kv16 B4 128K fp32 decode: peak 19.31 GiB (event replay 19.31), kv_quant_append 516, gdn_rule 192, w4_unpack 126
- kv16 B4 128K s8ef decode: peak 19.37 GiB (event replay 19.37), state_pack_unpack 242, w4_unpack 126, kv_quant_append 8
- kv16 B4 128K pace48 decode: peak 19.18 GiB (event replay 19.18), w4_unpack 126, state_pack_unpack 2
- kv16 B4 128K pace48 prefill: peak 19.93 GiB (event replay 19.93), kv_attention 674, kv_quant_append 112, model:forward 92, state_pack_unpack 39, model:apply_rotary_pos_emb 36
- kv16 B4 16K fp32 prefill: peak 10.91 GiB (event replay 10.91), gdn_rule 922, kv_quant_append 448, model:forward 94, conv 64
- kv16 B4 16K fp32 decode: peak 10.11 GiB (event replay 10.11), kv_quant_append 452, gdn_rule 192, kv_attention 69
- kv16 B4 16K s8ef decode: peak 10.16 GiB (event replay 10.16), state_pack_unpack 242, kv_attention 69, kv_quant_append 7
- kv16 B4 16K pace48 decode: peak 9.97 GiB (event replay 9.97), kv_attention 69, state_pack_unpack 5
- kv16 B4 16K pace48 prefill: peak 10.41 GiB (event replay 10.41), gdn_rule 237, kv_quant_append 112, model:forward 109, conv 58, state_pack_unpack 50
- kv2 B1 16K fp32 prefill: peak 3.36 GiB (event replay 3.36), gdn_rule 230, model:forward 24, kv_quant_append 22, conv 16
- kv2 B1 16K fp32 decode: peak 3.26 GiB (event replay 3.26), w4_unpack 126, gdn_rule 4
- kv2 B1 16K s8ef decode: peak 3.27 GiB (event replay 3.27), w4_unpack 126, state_pack_unpack 5
- kv2 B1 16K pace48 decode: peak 3.23 GiB (event replay 3.23), w4_unpack 126
- kv2 B1 16K pace48 prefill: peak 3.28 GiB (event replay 3.28), kv_attention 149, model:forward 23, state_pack_unpack 10, model:apply_rotary_pos_emb 9, kv_quant_append 6
- kv2 B1 128K fp32 prefill: peak 4.47 GiB (event replay 4.47), kv_attention 654, gdn_rule 48, model:forward 25, kv_quant_append 22, model:apply_rotary_pos_emb 10
- kv2 B1 128K fp32 decode: peak 3.92 GiB (event replay 3.92), w4_unpack 126, gdn_rule 4
- kv2 B1 128K s8ef decode: peak 3.93 GiB (event replay 3.93), w4_unpack 126, state_pack_unpack 5
- kv2 B1 128K pace48 decode: peak 3.88 GiB (event replay 3.88), w4_unpack 126
- kv2 B1 128K pace48 prefill: peak 4.43 GiB (event replay 4.43), kv_attention 653, model:forward 23, state_pack_unpack 10, model:apply_rotary_pos_emb 9, kv_quant_append 6
- kv2 B16 16K fp32 prefill: peak 8.83 GiB (event replay 8.83), gdn_rule 3686, model:forward 377, kv_quant_append 347, conv 257
- kv2 B16 16K fp32 decode: peak 5.42 GiB (event replay 5.42), w4_unpack 126, gdn_rule 64
- kv2 B16 16K s8ef decode: peak 5.69 GiB (event replay 5.69), state_pack_unpack 210, gdn_rule 32
- kv2 B16 16K pace48 decode: peak 4.88 GiB (event replay 4.88), state_pack_unpack 103, gdn_rule 32, state_gdn_replay 32
- kv2 B16 16K pace48 prefill: peak 6.40 GiB (event replay 6.40), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 95
- kv2 B16 128K fp32 prefill: peak 19.33 GiB (event replay 19.33), gdn_rule 3686, model:forward 377, kv_quant_append 347, conv 257
- kv2 B16 128K fp32 decode: peak 16.18 GiB (event replay 16.18), kv_attention 389, gdn_rule 96
- kv2 B16 128K s8ef decode: peak 16.37 GiB (event replay 16.37), kv_attention 389, state_pack_unpack 121
- kv2 B16 128K pace48 decode: peak 15.60 GiB (event replay 15.60), kv_attention 389, state_pack_unpack 20
- kv2 B16 128K pace48 prefill: peak 16.90 GiB (event replay 16.90), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 95
- kv2 B16 16K fp32 prefill: peak 13.68 GiB (event replay 13.68), gdn_rule 3686, model:forward 377, kv_quant_append 347, conv 257
- kv2 B16 16K fp32 decode: peak 10.24 GiB (event replay 10.24), gdn_rule 130
- kv2 B16 16K s8ef decode: peak 10.54 GiB (event replay 10.54), state_pack_unpack 210, gdn_rule 32
- kv2 B16 16K pace48 decode: peak 9.72 GiB (event replay 9.72), state_pack_unpack 103, gdn_rule 32, state_gdn_replay 32
- kv2 B16 16K pace48 prefill: peak 11.25 GiB (event replay 11.25), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 95
- kv2 B1 16K fp32 prefill: peak 8.21 GiB (event replay 8.21), gdn_rule 230, model:forward 24, kv_quant_append 22, conv 16
- kv2 B1 16K fp32 decode: peak 7.99 GiB (event replay 7.99), gdn_rule 8
- kv2 B1 16K s8ef decode: peak 8.01 GiB (event replay 8.01), state_pack_unpack 13, gdn_rule 2
- kv2 B1 16K pace48 decode: peak 7.96 GiB (event replay 7.96), state_pack_unpack 6, gdn_rule 2, state_gdn_replay 2
- kv2 B1 16K pace48 prefill: peak 8.13 GiB (event replay 8.13), kv_attention 149, model:forward 23, state_pack_unpack 10, model:apply_rotary_pos_emb 9, kv_quant_append 6
- kv2 B4 16K fp32 prefill: peak 4.45 GiB (event replay 4.45), gdn_rule 922, model:forward 94, kv_quant_append 87, conv 64
- kv2 B4 16K fp32 decode: peak 3.69 GiB (event replay 3.69), w4_unpack 126, gdn_rule 16
- kv2 B4 16K s8ef decode: peak 3.74 GiB (event replay 3.74), w4_unpack 126, state_pack_unpack 20
- kv2 B4 16K pace48 decode: peak 3.55 GiB (event replay 3.55), w4_unpack 126, state_pack_unpack 2
- kv2 B4 16K pace48 prefill: peak 3.85 GiB (event replay 3.85), gdn_rule 237, model:forward 109, conv 58, state_pack_unpack 50, kv_quant_append 24
- kv2 B4 128K fp32 prefill: peak 7.08 GiB (event replay 7.08), gdn_rule 922, model:forward 94, kv_quant_append 87, conv 64
- kv2 B4 128K fp32 decode: peak 6.32 GiB (event replay 6.32), w4_unpack 126, gdn_rule 16
- kv2 B4 128K s8ef decode: peak 6.37 GiB (event replay 6.37), w4_unpack 126, state_pack_unpack 20
- kv2 B4 128K pace48 decode: peak 6.17 GiB (event replay 6.17), w4_unpack 126, state_pack_unpack 2
- kv2 B4 128K pace48 prefill: peak 6.85 GiB (event replay 6.85), kv_attention 674, model:forward 92, state_pack_unpack 39, model:apply_rotary_pos_emb 36, kv_quant_append 24
- kv2 B4 16K fp32 prefill: peak 9.30 GiB (event replay 9.30), gdn_rule 922, model:forward 94, kv_quant_append 87, conv 64
- kv2 B4 16K fp32 decode: peak 8.44 GiB (event replay 8.44), gdn_rule 32
- kv2 B4 16K s8ef decode: peak 8.52 GiB (event replay 8.52), state_pack_unpack 52, gdn_rule 8
- kv2 B4 16K pace48 decode: peak 8.31 GiB (event replay 8.31), state_pack_unpack 26, gdn_rule 8, state_gdn_replay 8
- kv2 B4 16K pace48 prefill: peak 8.70 GiB (event replay 8.70), gdn_rule 237, model:forward 109, conv 58, state_pack_unpack 50, kv_quant_append 24
- kv4 B1 16K fp32 prefill: peak 3.42 GiB (event replay 3.42), gdn_rule 230, kv_quant_append 36, model:forward 24, conv 16
- kv4 B1 16K fp32 decode: peak 3.32 GiB (event replay 3.32), w4_unpack 126, gdn_rule 4
- kv4 B1 16K s8ef decode: peak 3.34 GiB (event replay 3.34), w4_unpack 126, state_pack_unpack 5
- kv4 B1 16K pace48 decode: peak 3.29 GiB (event replay 3.29), w4_unpack 126
- kv4 B1 16K pace48 prefill: peak 3.35 GiB (event replay 3.35), kv_attention 149, model:forward 23, state_pack_unpack 10, kv_quant_append 9, model:apply_rotary_pos_emb 9
- kv4 B1 128K fp32 prefill: peak 4.97 GiB (event replay 4.97), kv_attention 654, gdn_rule 48, kv_quant_append 36, model:forward 25, model:apply_rotary_pos_emb 10
- kv4 B1 128K fp32 decode: peak 4.42 GiB (event replay 4.42), w4_unpack 126, gdn_rule 4
- kv4 B1 128K s8ef decode: peak 4.43 GiB (event replay 4.43), w4_unpack 126, state_pack_unpack 5
- kv4 B1 128K pace48 decode: peak 4.38 GiB (event replay 4.38), w4_unpack 126
- kv4 B1 128K pace48 prefill: peak 4.93 GiB (event replay 4.93), kv_attention 653, model:forward 23, state_pack_unpack 10, kv_quant_append 9, model:apply_rotary_pos_emb 9
- kv4 B16 16K fp32 prefill: peak 9.82 GiB (event replay 9.82), gdn_rule 3686, kv_quant_append 570, model:forward 377, conv 257
- kv4 B16 16K fp32 decode: peak 6.42 GiB (event replay 6.42), w4_unpack 126, gdn_rule 64
- kv4 B16 16K s8ef decode: peak 6.69 GiB (event replay 6.69), state_pack_unpack 210, gdn_rule 32
- kv4 B16 16K pace48 decode: peak 5.88 GiB (event replay 5.88), state_pack_unpack 103, gdn_rule 32, state_gdn_replay 32
- kv4 B16 16K pace48 prefill: peak 7.46 GiB (event replay 7.46), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 150
- kv4 B16 128K fp32 prefill: peak 27.32 GiB (event replay 27.32), gdn_rule 3686, kv_quant_append 570, model:forward 377, conv 257
- kv4 B16 128K fp32 decode: peak 24.17 GiB (event replay 24.17), kv_attention 389, gdn_rule 96
- kv4 B16 128K s8ef decode: peak 24.37 GiB (event replay 24.37), kv_attention 389, state_pack_unpack 121
- kv4 B16 128K pace48 decode: peak 23.60 GiB (event replay 23.60), kv_attention 389, state_pack_unpack 20
- kv4 B16 128K pace48 prefill: peak 24.96 GiB (event replay 24.96), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 150
- kv4 B16 16K fp32 prefill: peak 14.67 GiB (event replay 14.67), gdn_rule 3686, kv_quant_append 570, model:forward 377, conv 257
- kv4 B16 16K fp32 decode: peak 11.24 GiB (event replay 11.24), gdn_rule 130
- kv4 B16 16K s8ef decode: peak 11.54 GiB (event replay 11.54), state_pack_unpack 210, gdn_rule 32
- kv4 B16 16K pace48 decode: peak 10.73 GiB (event replay 10.73), state_pack_unpack 103, gdn_rule 32, state_gdn_replay 32
- kv4 B16 16K pace48 prefill: peak 12.31 GiB (event replay 12.31), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 150
- kv4 B1 16K fp32 prefill: peak 8.27 GiB (event replay 8.27), gdn_rule 230, kv_quant_append 36, model:forward 24, conv 16
- kv4 B1 16K fp32 decode: peak 8.05 GiB (event replay 8.05), gdn_rule 8
- kv4 B1 16K s8ef decode: peak 8.07 GiB (event replay 8.07), state_pack_unpack 13, gdn_rule 2
- kv4 B1 16K pace48 decode: peak 8.02 GiB (event replay 8.02), state_pack_unpack 6, gdn_rule 2, state_gdn_replay 2
- kv4 B1 16K pace48 prefill: peak 8.20 GiB (event replay 8.20), kv_attention 149, model:forward 23, state_pack_unpack 10, kv_quant_append 9, model:apply_rotary_pos_emb 9
- kv4 B4 16K fp32 prefill: peak 4.70 GiB (event replay 4.70), gdn_rule 922, kv_quant_append 142, model:forward 94, conv 64
- kv4 B4 16K fp32 decode: peak 3.94 GiB (event replay 3.94), w4_unpack 126, gdn_rule 16
- kv4 B4 16K s8ef decode: peak 3.99 GiB (event replay 3.99), w4_unpack 126, state_pack_unpack 20
- kv4 B4 16K pace48 decode: peak 3.80 GiB (event replay 3.80), w4_unpack 126, state_pack_unpack 2
- kv4 B4 16K pace48 prefill: peak 4.11 GiB (event replay 4.11), gdn_rule 237, model:forward 109, conv 58, state_pack_unpack 50, kv_quant_append 37
- kv4 B4 128K fp32 prefill: peak 9.08 GiB (event replay 9.08), gdn_rule 922, kv_quant_append 142, model:forward 94, conv 64
- kv4 B4 128K fp32 decode: peak 8.32 GiB (event replay 8.32), w4_unpack 126, gdn_rule 16
- kv4 B4 128K s8ef decode: peak 8.37 GiB (event replay 8.37), w4_unpack 126, state_pack_unpack 20
- kv4 B4 128K pace48 decode: peak 8.17 GiB (event replay 8.17), w4_unpack 126, state_pack_unpack 2
- kv4 B4 128K pace48 prefill: peak 8.86 GiB (event replay 8.86), kv_attention 674, model:forward 92, state_pack_unpack 39, kv_quant_append 37, model:apply_rotary_pos_emb 36
- kv4 B4 16K fp32 prefill: peak 9.55 GiB (event replay 9.55), gdn_rule 922, kv_quant_append 142, model:forward 94, conv 64
- kv4 B4 16K fp32 decode: peak 8.69 GiB (event replay 8.69), gdn_rule 32
- kv4 B4 16K s8ef decode: peak 8.77 GiB (event replay 8.77), state_pack_unpack 52, gdn_rule 8
- kv4 B4 16K pace48 decode: peak 8.56 GiB (event replay 8.56), state_pack_unpack 26, gdn_rule 8, state_gdn_replay 8
- kv4 B4 16K pace48 prefill: peak 8.96 GiB (event replay 8.96), gdn_rule 237, model:forward 109, conv 58, state_pack_unpack 50, kv_quant_append 37
- kvprog B1 16K fp32 prefill_kv4_half: peak 3.34 GiB (event replay 3.34), gdn_rule 230, kv_quant_append 36, model:forward 24, conv 16
- kvprog B1 16K pace48 prefill_kv4_half: peak 3.28 GiB (event replay 3.28), w4_unpack 126, model:forward 38
- kvprog B1 16K fp32 prefill: peak 3.36 GiB (event replay 3.36), gdn_rule 230, model:forward 24, kv_quant_append 22, conv 16
- kvprog B1 16K fp32 decode: peak 3.26 GiB (event replay 3.26), w4_unpack 126, gdn_rule 4
- kvprog B1 16K s8ef decode: peak 3.27 GiB (event replay 3.27), w4_unpack 126, state_pack_unpack 5
- kvprog B1 16K pace48 decode: peak 3.23 GiB (event replay 3.23), w4_unpack 126
- kvprog B1 16K pace48 prefill: peak 3.28 GiB (event replay 3.28), kv_attention 149, model:forward 23, state_pack_unpack 10, model:apply_rotary_pos_emb 9, kv_quant_append 6
- kvprog B1 128K fp32 prefill_kv4_half: peak 4.03 GiB (event replay 4.03), kv_attention 338, gdn_rule 48, kv_quant_append 36, model:forward 25, model:apply_rotary_pos_emb 10
- kvprog B1 128K pace48 prefill_kv4_half: peak 4.03 GiB (event replay 4.03), kv_attention 342, model:forward 25, model:apply_rotary_pos_emb 10, state_pack_unpack 1
- kvprog B1 128K fp32 prefill: peak 4.47 GiB (event replay 4.47), kv_attention 654, gdn_rule 48, model:forward 25, kv_quant_append 22, model:apply_rotary_pos_emb 10
- kvprog B1 128K fp32 decode: peak 3.92 GiB (event replay 3.92), w4_unpack 126, gdn_rule 4
- kvprog B1 128K s8ef decode: peak 3.93 GiB (event replay 3.93), w4_unpack 126, state_pack_unpack 5
- kvprog B1 128K pace48 decode: peak 3.88 GiB (event replay 3.88), w4_unpack 126
- kvprog B1 128K pace48 prefill: peak 4.43 GiB (event replay 4.43), kv_attention 653, model:forward 23, state_pack_unpack 10, model:apply_rotary_pos_emb 9, kv_quant_append 6
- kvprog B16 16K fp32 prefill_kv4_half: peak 8.57 GiB (event replay 8.57), gdn_rule 3686, kv_quant_append 570, model:forward 377, conv 257
- kvprog B16 16K pace48 prefill_kv4_half: peak 6.69 GiB (event replay 6.69), gdn_rule 962, model:forward 473, conv 257, state_pack_unpack 38
- kvprog B16 16K fp32 prefill: peak 8.83 GiB (event replay 8.83), gdn_rule 3686, model:forward 377, kv_quant_append 347, conv 257
- kvprog B16 16K fp32 decode: peak 5.42 GiB (event replay 5.42), w4_unpack 126, gdn_rule 64
- kvprog B16 16K s8ef decode: peak 5.69 GiB (event replay 5.69), state_pack_unpack 210, gdn_rule 32
- kvprog B16 16K pace48 decode: peak 4.88 GiB (event replay 4.88), state_pack_unpack 103, gdn_rule 32, state_gdn_replay 32
- kvprog B16 16K pace48 prefill: peak 6.40 GiB (event replay 6.40), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 95
- kvprog B16 128K fp32 prefill_kv4_half: peak 17.32 GiB (event replay 17.32), gdn_rule 3686, kv_quant_append 570, model:forward 377, conv 257
- kvprog B16 128K pace48 prefill_kv4_half: peak 15.44 GiB (event replay 15.44), gdn_rule 962, model:forward 473, conv 257, state_pack_unpack 38
- kvprog B16 128K fp32 prefill: peak 19.33 GiB (event replay 19.33), gdn_rule 3686, model:forward 377, kv_quant_append 347, conv 257
- kvprog B16 128K fp32 decode: peak 16.18 GiB (event replay 16.18), kv_attention 389, gdn_rule 96
- kvprog B16 128K s8ef decode: peak 16.37 GiB (event replay 16.37), kv_attention 389, state_pack_unpack 121
- kvprog B16 128K pace48 decode: peak 15.60 GiB (event replay 15.60), kv_attention 389, state_pack_unpack 20
- kvprog B16 128K pace48 prefill: peak 16.90 GiB (event replay 16.90), gdn_rule 950, model:forward 438, conv 233, state_pack_unpack 200, kv_quant_append 95
- kvprog B4 16K fp32 prefill_kv4_half: peak 4.39 GiB (event replay 4.39), gdn_rule 922, kv_quant_append 142, model:forward 94, conv 64
- kvprog B4 16K pace48 prefill_kv4_half: peak 3.92 GiB (event replay 3.92), gdn_rule 240, model:forward 118, conv 64, state_pack_unpack 10
- kvprog B4 16K fp32 prefill: peak 4.45 GiB (event replay 4.45), gdn_rule 922, model:forward 94, kv_quant_append 87, conv 64
- kvprog B4 16K fp32 decode: peak 3.69 GiB (event replay 3.69), w4_unpack 126, gdn_rule 16
- kvprog B4 16K s8ef decode: peak 3.74 GiB (event replay 3.74), w4_unpack 126, state_pack_unpack 20
- kvprog B4 16K pace48 decode: peak 3.55 GiB (event replay 3.55), w4_unpack 126, state_pack_unpack 2
- kvprog B4 16K pace48 prefill: peak 3.85 GiB (event replay 3.85), gdn_rule 237, model:forward 109, conv 58, state_pack_unpack 50, kv_quant_append 24
- kvprog B4 128K fp32 prefill_kv4_half: peak 6.58 GiB (event replay 6.58), gdn_rule 922, kv_quant_append 142, model:forward 94, conv 64
- kvprog B4 128K pace48 prefill_kv4_half: peak 6.20 GiB (event replay 6.20), kv_attention 398, model:forward 101, model:apply_rotary_pos_emb 40, state_pack_unpack 5
- kvprog B4 128K fp32 prefill: peak 7.08 GiB (event replay 7.08), gdn_rule 922, model:forward 94, kv_quant_append 87, conv 64
- kvprog B4 128K fp32 decode: peak 6.32 GiB (event replay 6.32), w4_unpack 126, gdn_rule 16
- kvprog B4 128K s8ef decode: peak 6.37 GiB (event replay 6.37), w4_unpack 126, state_pack_unpack 20
- kvprog B4 128K pace48 decode: peak 6.17 GiB (event replay 6.17), w4_unpack 126, state_pack_unpack 2
- kvprog B4 128K pace48 prefill: peak 6.85 GiB (event replay 6.85), kv_attention 674, model:forward 92, state_pack_unpack 39, model:apply_rotary_pos_emb 36, kv_quant_append 24

## Decode with W4 unpacked once (BF16 weights, control; throughput only)

- kv16 fp32 B1 16K: 30.6 tok/s, 33 ms/step
- kv16 s8ef B1 16K: 26.4 tok/s, 38 ms/step
- kv16 pace48 B1 16K: 12.2 tok/s, 82 ms/step
- kv2 fp32 B1 16K: 31.3 tok/s, 32 ms/step
- kv2 s8ef B1 16K: 26.7 tok/s, 38 ms/step
- kv2 pace48 B1 16K: 12.1 tok/s, 83 ms/step
- kv4 fp32 B1 16K: 31.3 tok/s, 32 ms/step
- kv4 s8ef B1 16K: 26.5 tok/s, 38 ms/step
- kv4 pace48 B1 16K: 12.1 tok/s, 83 ms/step
- kv16 fp32 B4 16K: 119.5 tok/s, 33 ms/step
- kv16 s8ef B4 16K: 102.6 tok/s, 39 ms/step
- kv16 pace48 B4 16K: 47.5 tok/s, 84 ms/step
- kv2 fp32 B4 16K: 122.9 tok/s, 33 ms/step
- kv2 s8ef B4 16K: 104.3 tok/s, 38 ms/step
- kv2 pace48 B4 16K: 47.7 tok/s, 84 ms/step
- kv4 fp32 B4 16K: 122.8 tok/s, 33 ms/step
- kv4 s8ef B4 16K: 105.3 tok/s, 38 ms/step
- kv4 pace48 B4 16K: 47.7 tok/s, 84 ms/step
- kv16 fp32 B16 16K: 323.7 tok/s, 49 ms/step
- kv16 s8ef B16 16K: 244.7 tok/s, 65 ms/step
- kv16 pace48 B16 16K: 143.4 tok/s, 112 ms/step
- kv2 fp32 B16 16K: 496.2 tok/s, 32 ms/step
- kv2 s8ef B16 16K: 385.0 tok/s, 42 ms/step
- kv2 pace48 B16 16K: 182.6 tok/s, 88 ms/step
- kv4 fp32 B16 16K: 497.9 tok/s, 32 ms/step
- kv4 s8ef B16 16K: 382.9 tok/s, 42 ms/step
- kv4 pace48 B16 16K: 180.4 tok/s, 89 ms/step

## Out of memory / incomplete


## Correctness (8 prompts)

{'prompt_len': 129, 'train_idx': [97, 583, 1230, 1462, 1588, 2239, 2272, 2340], 'w4_values_differing': 0}, steps 512

| arm | storage packed_deq vs f32: bit-identical steps / max diff | final cache values differing (K, V, state) | kernel vs dequantized: max / median diff, argmax agree | f32 vs sdpa attention: max, agree | packed vs E-0068 path: max / p99 / median diff, agree | flips | max sdpa margin at a flip | free-run first divergence |
|---|---|---|---|---|---|---|---|---|
| kv16_fp32 | 1.0000 / 0 | 0, 0, 0 | 4.13 / 0.141, 0.9978 | 10.5, 0.9976 | 10.4 / 0.954 / 0.156, 0.9968 | 13 | 0.125 | [315, 43, 343, 338, None, 252, 5, 284] |
| kv16_s8ef | 1.0000 / 0 | 0, 0, 0 | 14.5 / 0.219, 0.9951 | 12, 0.9951 | 14.2 / 1.98 / 0.227, 0.9956 | 18 | 0.125 | [206, 43, 148, None, 288, 252, 52, 56] |
| kv16_pace48 | 1.0000 / 0 | 0, 0, 0 | 13.2 / 0.938, 0.9893 | 14.4, 0.9839 | 13.7 / 6.72 / 0.969, 0.9875 | 51 | 0.375 | [254, 28, 19, 56, 76, 103, 52, 161] |
| kv4_fp32 | 1.0000 / 0 | 0, 0, 0 | 12.5 / 0.234, 0.9958 | 4.43, 0.9973 | 12 / 1.45 / 0.234, 0.9966 | 14 | 0.25 | [313, 151, 384, None, None, 171, 503, 239] |
| kv4_s8ef | 1.0000 / 0 | 0, 0, 0 | 11.1 / 0.312, 0.9966 | 17.5, 0.9973 | 13.5 / 2.55 / 0.312, 0.9958 | 17 | 0.25 | [448, 43, 279, 117, 196, 302, None, 200] |
| kv4_pace48 | 1.0000 / 0 | 0, 0, 0 | 14.2 / 1, 0.9873 | 13.5, 0.9854 | 14.5 / 6.14 / 1, 0.9883 | 48 | 0.5 | [112, 28, 19, 19, 98, 225, 52, 117] |
| kv2_fp32 | 1.0000 / 0 | 0, 0, 0 | 10.8 / 0.5, 0.9929 | 9.06, 0.9919 | 10.9 / 2.53 / 0.512, 0.9951 | 20 | 0.625 | [200, 291, 198, 290, 187, 117, 59, 106] |
| kv2_s8ef | 1.0000 / 0 | 0, 0, 0 | 15.9 / 0.609, 0.9905 | 11.7, 0.9905 | 15.4 / 4.02 / 0.625, 0.9910 | 37 | 0.5 | [155, 191, 99, 150, 348, 149, 59, 241] |
| kv2_pace48 | 1.0000 / 0 | 0, 0, 0 | 14.3 / 1.31, 0.9814 | 15.2, 0.9814 | 16.8 / 7.74 / 1.33, 0.9861 | 57 | 0.625 | [113, 28, 128, 150, 147, 193, 140, 56] |
| kvprog_fp32 | 1.0000 / 0 | 0, 0, 0 | 10.2 / 0.364, 0.9951 | 10.2, 0.9958 | 10.3 / 2.57 / 0.363, 0.9958 | 17 | 0.375 | [404, 151, 262, None, None, 171, 335, 239] |
| kvprog_s8ef | 1.0000 / 0 | 0, 0, 0 | 12.5 / 0.486, 0.9946 | 13, 0.9932 | 12.8 / 3.92 / 0.484, 0.9937 | 26 | 0.25 | [319, 43, 347, 117, 196, 302, 371, 200] |
| kvprog_pace48 | 1.0000 / 0 | 0, 0, 0 | 14.2 / 1.15, 0.9851 | 14, 0.9868 | 14.3 / 6.81 / 1.12, 0.9858 | 58 | 1 | [112, 28, 19, 19, 98, 225, 52, 117] |
