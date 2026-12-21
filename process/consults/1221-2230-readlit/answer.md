**가장 가까운 선행연구는 SQuat입니다.** KV 캐시에 쓸 때 프롬프트의 query로 미래 읽기 방향을 추정하고, key 양자화 오차가 그 방향에 거의 남지 않도록 합니다. Gated DeltaNet(GDN)에서는 **SketchSSM**이 실제 상태 읽기에 가까운 저차원 기저를 오프라인에서 구하고, **Joint KV-Cache and Recurrent-State Quantization**이 매 토큰 상태 쓰기에 오차 피드백을 적용합니다. 확인한 문헌에서 세 요소를 결합해 **현재 시퀀스의 다음 읽기 부분공간을 매 쓰기 시점에 추정하고, 그 방향의 재양자화 오차를 줄인 GDN 코덱**은 찾지 못했습니다. [SQuat](https://arxiv.org/abs/2503.24358) · [SketchSSM](https://arxiv.org/abs/2609.33051) · [Joint KV+State](https://arxiv.org/abs/2611.38968)

## 1. 가중치 양자화에서 출력 오차를 줄이는 연구

- **OBQ / GPTQ — 같은 출력 오차 원리.** 가중치 오차를 \(E\), 보정 입력을 \(X\)라 두면 층 출력 오차는 \(\|EX\|_F^2\)입니다. 헤시안은 \(2XX^\top\)으로, 평균을 빼지 않은 입력의 2차 모멘트에 비례합니다. 따라서 입력이 거의 밟지 않는 방향에서는 같은 크기의 가중치 오차도 출력에 덜 드러납니다. OBQ와 GPTQ는 이 정보를 써서 한 가중치를 반올림할 때 아직 양자화하지 않은 가중치를 보정합니다. 읽기 방향은 오프라인 보정 입력에서 얻고, 가중치는 추론 전에 양자화합니다. [OBQ](https://arxiv.org/abs/2208.11580) · [GPTQ](https://arxiv.org/abs/2210.17323)
- **Shlezinger·Eldar 등의 task-based quantization — 같은 설계 원리, 다른 대상.** 센서 입력 전체를 정밀하게 복원하는 대신, 최종적으로 추정할 변수에 유용한 선형 조합을 양자화 전에 골라 제한된 비트를 씁니다. 신호와 목표 변수의 통계로 읽기에 중요한 방향을 미리 정하는 사례입니다. 토큰별 미래 query나 재귀 상태 쓰기는 다루지 않습니다. [Hardware-Limited Task-Based Quantization](https://arxiv.org/abs/1807.08305)

## 2. KV 캐시에서 query를 이용하는 연구

| 논문 | 무엇을 보존하며, 미래 읽기를 언제 추정하는가 |
|---|---|
| **SQuat** | **같은 직교화 목표.** 현재 프롬프트의 query에 SVD를 적용해 응답 query의 부분공간을 근사합니다. 그 방향에서 복원한 key와 원래 key의 차이가 작아지도록 저비트 코드를 반복적으로 조정합니다. **캐시 압축 전에 현재 요청의 미래 읽기 부분공간을 추정하는 직접적인 선례**입니다. 대상은 미래 query가 읽는 KV key입니다. [SQuat §3](https://arxiv.org/html/2503.24358) |
| **ThinK** | query와 key의 크기를 함께 사용해 attention 점수에 덜 기여할 **key 채널**을 프리필부터 잘라냅니다. 관측한 query로 캐시를 줄인다는 점이 가깝습니다. 선택하는 방향은 원래 좌표축이고, 양자화 잔차를 회전된 부분공간에 직교시키는 단계는 없습니다. [ThinK](https://arxiv.org/abs/2407.21018) |
| **Loki / SparQ** | 둘 다 **현재 query로 읽을 토큰을 고른 뒤**, 선택한 토큰에 전체 차원으로 attention을 계산합니다. Loki는 미리 정한 **key PCA** 좌표에서 후보를 고르고, SparQ는 현재 query에서 절댓값이 큰 좌표를 사용합니다. 둘 다 읽기 시점에 동작합니다. [Loki](https://arxiv.org/abs/2406.02542) · [SparQ](https://arxiv.org/abs/2312.04985) |
| **Eigen Attention / Palu** | Eigen Attention은 보정 데이터의 **Q와 K를 함께 SVD**해 고정 기저를 만들고 V에는 별도 기저를 씁니다. Palu는 **K/V 투영 가중치**를 저랭크로 분해해 잠재 벡터를 저장합니다. 두 방법 모두 쓰기 전에 압축 좌표계를 정해 두며, 요청별 다음 query 창을 예측하는 단계는 없습니다. [Eigen Attention](https://arxiv.org/abs/2408.05646) · [Palu](https://arxiv.org/abs/2407.21118) |
| **KVQuant / QJL / PolarQuant** | KVQuant는 key 채널별·RoPE 이전 양자화, 민감도를 반영한 비균일 코드북, 이상치 분리로 저장 오차를 줄입니다. QJL은 무작위 투영과 부호 양자화로 **query–key 내적의 불편 추정량**을 만듭니다. PolarQuant는 무작위 전처리 뒤 극좌표의 각도 분포를 이용합니다. 세 방법 모두 요청별 미래 query 부분공간을 추정하지 않습니다. [KVQuant](https://arxiv.org/abs/2401.18079) · [QJL](https://arxiv.org/abs/2406.03482) · [PolarQuant](https://arxiv.org/abs/2502.02617) |
| **Expected Attention / LookaheadKV / Read What Matters** | Expected Attention은 미래 query의 **분포**에서 KV 항목별 기대 attention을 계산합니다. LookaheadKV는 실제 응답 생성 없이 대리 query를 만들어 KV 항목의 보존 여부를 정합니다. 두 방법 모두 미래 읽기의 대리 신호를 일찍 얻지만 결과물은 **항목 점수**입니다. Read What Matters는 현재 query가 도착한 뒤 저장된 비트 중 어디를 더 정밀하게 읽을지 고릅니다. [Expected Attention](https://arxiv.org/abs/2510.00636) · [LookaheadKV](https://arxiv.org/abs/2603.10899) · [Read What Matters](https://arxiv.org/abs/2610.11245) |

## 3. 재귀 상태 양자화와 압축

- **STEPQuant — 가장 가까운 읽기 민감도 기반 양자화.** 한 스텝의 상태 전이를 거슬러 본 query \(g=A^\top q\)의 제곱을 행별로 평균 내어 스케일을 맞춥니다. 오차가 오래 남는 정도도 비트 배분에 반영합니다. 실제 읽기 방향을 사용하지만, 배포에 쓰는 것은 **좌표별 평균 민감도와 고정 배분**입니다. 현재 쓰기의 잔차에서 향후 여러 query가 함께 읽는 방향을 구하거나 제거하지 않습니다. [STEPQuant §3 및 부록 C](https://arxiv.org/html/2609.38169)
- **GGA + Pure-Write — 미래 손실을 쓰는 더 직접적인 배분 기준.** GGA는 보정 시퀀스에서 미래 예측 손실을 상태 쓰기까지 역전파하고, 제곱 그래디언트와 후보 양자화 오차를 결합해 헤드별 비트를 정합니다. 배포 시에는 그 배분을 고정합니다. Pure-Write는 최근 쓰기를 FP8 벡터 쌍으로 따로 유지하다가 오래된 상태에 합칩니다. E‑0185에서 주어진 정적 Fisher 점수의 순위 실패를 GGA 전체나 Pure-Write의 실패로 확대할 근거는 없습니다. [GGA §4 및 부록 B](https://arxiv.org/html/2610.39931) · [E‑0185 실험 요약](./PROMPT.md)
- **SketchSSM — 가장 가까운 GDN 읽기 부분공간.** 상태 전이를 반영한 유효 query를 모아, 상태 읽기 출력 오차를 줄이는 고정 기저를 오프라인에서 구합니다. 쓰기에는 전체 상태를 사용하고, 읽을 때 실제 query와 현재 상태에 맞춰 작은 스케치의 결합 계수를 정합니다. 따라서 **미리 학습한 읽기 기저**는 있지만, 매 쓰기의 저비트 잔차를 미래 읽기에서 숨기는 실험은 아닙니다. [SketchSSM §3](https://arxiv.org/html/2609.33051)
- **SPARE / Shared Value Basis — 저랭크 상태의 직접적인 선례.** SPARE는 보정 상태의 2차 모멘트에서 헤드별 고정 기저를 구해 축소 상태에서 재귀 연산을 수행합니다. *Shared Value Basis*는 값 방향에 공유 기저와 요청별 적응 잔차를 두고 그 계수를 양자화합니다. 둘 다 상태 표현을 줄입니다. 특히 후자의 적응 잔차는 **값 축에서 새 쓰기를 보존**하며, query가 읽는 키 축의 미래 부분공간을 추정하는 기능은 없습니다. [SPARE](https://arxiv.org/abs/2611.07552) · [Shared Value Basis](https://arxiv.org/abs/2612.02307)
- **PACE / DAMP / Weyl dither / Quamba — 오차의 빈도·수명·분포를 다루는 방법.** PACE는 최근 토큰을 버퍼링해 반올림 횟수를 줄이고 상태 열 안에서 스케일을 공유합니다. DAMP는 감쇠를 이용해 비트를 배분합니다. Weyl dither는 결정론적 저불일치 수열로 반올림 오차 누적을 줄입니다. Quamba 계열은 선택적 SSM의 저정밀 추론을 다루며 Quamba2는 8비트 상태 캐시를 사용합니다. 이 방법들은 쓰기 전에 미래 query 부분공간을 계산하지 않습니다. [PACE](https://arxiv.org/abs/2610.29545) · [DAMP](https://arxiv.org/abs/2608.27513) · [Weyl dither](https://arxiv.org/abs/2609.39185) · [Quamba](https://arxiv.org/abs/2410.13229) · [Quamba2](https://arxiv.org/abs/2503.22879)

## 4. 오차 피드백과 읽히지 않는 방향으로의 오차 이동

- **ΣΔ — 같은 오차 성형 원리.** 이전 반올림 오차를 다음 양자화에 되먹여, 재구성기가 통과시키는 대역이나 방향에서 오차가 작아지게 합니다. 유한 프레임 연구에서는 이 목적에 맞춰 복원 연산자도 설계합니다. 보호할 읽기 연산자가 설계에 주어지는 경우이며, 생성 중 미래 GDN query를 추정하지 않습니다. [ΣΔ와 유한 프레임 복원](https://arxiv.org/abs/1803.02921)
- **GPTQ / Qronos — 오차를 보정하는 순서가 다릅니다.** GPTQ는 같은 층에서 아직 반올림하지 않은 가중치로 이미 생긴 반올림 오차를 보정합니다. Qronos는 양자화된 앞 층에서 들어오는 입력으로 원래 층 출력을 재현하도록 가중치를 맞춥니다. 두 방법의 보정은 추론 전 가중치 양자화 과정에서 이루어집니다. [GPTQ](https://arxiv.org/abs/2210.17323) · [Qronos](https://arxiv.org/abs/2505.11695)
- **Joint KV+State — 같은 모델과 매 토큰 쓰기, 다른 보정 신호.** Qwen3.5에서 KV append와 GDN 상태 쓰기를 함께 양자화하고, 상태의 직전 반올림 잔차를 다음 쓰기 전에 더합니다. 작은 업데이트가 반올림으로 계속 사라지는 현상을 줄이는 방법입니다. 같은 Qwen3.5‑4B의 KV4/S6에서 보고한 추가 NLL은 피드백 없이 0.091 nat, 피드백을 쓰면 0.044 nat입니다. 이 보정에는 미래 query 추정이나 부분공간 투영이 들어가지 않습니다. [Joint KV+State §4.3 및 §6.2](https://arxiv.org/html/2611.38968)

## 5. 헤드의 query 부분공간은 텍스트가 바뀌어도 유지되는가

- **직접 증거는 SQuat의 Figure 2입니다.** Llama‑3.1‑8B‑Instruct의 한 Math‑500 사례에서 30차원 기저로 정규화된 query를 투영했을 때 논문이 보고한 편차는 약 0.2입니다. 같은 프롬프트만 쓰거나 다른 Math‑500 시퀀스로 기저를 만들어도 편차가 거의 늘지 않았고, QuALITY 시퀀스에서 만든 기저는 편차가 조금 더 컸습니다. 같은 종류의 텍스트 사이에서 기저가 옮겨갈 수 있다는 증거와, 도메인이 바뀌면 적합도가 떨어질 수 있다는 증거가 함께 있습니다. [SQuat §3.2, Figure 2](https://arxiv.org/html/2503.24358)
- **오프라인 기저의 전이 성능은 Eigen Attention과 SketchSSM에서도 확인됩니다.** Eigen Attention은 WikiText에서 맞춘 Q/K 공동 기저를 여러 평가에 사용합니다. SketchSSM은 WikiText‑2에서 맞춘 유효 query 기저를 다른 도메인에 적용하고, 실제 query가 도착했을 때 계수를 다시 맞춥니다. 이는 고정 기저가 읽기 출력을 근사하는 데 쓸 수 있다는 증거입니다. Loki의 여러 데이터셋 결과는 **key**에 관한 증거입니다. 셋 모두 Qwen3.5‑4B GDN의 매번 달라지는 다음 64개 읽기에서 상위 8개 방향을 얼마나 잘 맞히는지는 직접 측정하지 않습니다. [Eigen Attention](https://arxiv.org/html/2408.05646) · [SketchSSM](https://arxiv.org/html/2609.33051) · [Loki](https://arxiv.org/html/2406.02542)
- **GDN에서는 어느 query를 비교하는지가 중요합니다.** 고정된 후속 토큰 경로에서, 쓰기 \(t\)의 오차를 나중에 읽는 방향은 원래 query \(q_u\)에 그 사이 상태 전이의 전치행렬을 적용한 방향입니다. 따라서 원래 query의 PCA가 텍스트 사이에서 잘 맞더라도, 특정 쓰기의 오차에 민감한 방향까지 잘 맞는지는 별도 문제입니다. E‑0185에서 최근 64개 query를 사용한 추정이 실패했다는 결과는 그 추정기에 대한 직접 증거입니다. [SketchSSM §3.2](https://arxiv.org/html/2609.33051) · [E‑0185 실험 요약](./PROMPT.md)

## 가장 가까운 세 편과 남는 차이

1. **SQuat**은 프롬프트에서 미래 읽기 부분공간을 추정하고 양자화 잔차를 그 바깥으로 밀어내는 가장 가까운 선례입니다. GDN에서 매 토큰 같은 상태를 다시 쓰면서 생기는 잔차의 누적은 다루지 않습니다. [SQuat](https://arxiv.org/abs/2503.24358)
2. **SketchSSM**은 GDN의 상태 전이를 반영한 유효 query와 저랭크 읽기 기저를 가장 직접적으로 다룹니다. 측정 대상은 스케치로 읽기 출력을 복원하는 성능입니다. 매 쓰기에서 같은 에너지의 양자화 잔차를 읽히는 방향과 그 밖의 방향에서 각각 제거하는 개입은 다루지 않습니다. [SketchSSM](https://arxiv.org/abs/2609.33051)
3. **Joint KV+State**는 같은 Qwen3.5‑4B에서 매 토큰의 재양자화와 오차 피드백을 검증합니다. 피드백 이득을 다음 query가 읽는 특정 저랭크 방향에 귀속시키지는 않습니다. [Joint KV+State](https://arxiv.org/abs/2611.38968)

**E‑0185가 더한 결과는 쓰기마다 오차의 어느 방향이 손상을 일으키는지 직접 개입해 측정한 것입니다.** 다음 64개 읽기를 사후에 보고 정한 랭크 8 방향은 읽기 에너지의 80%를 담으면서 쓰기 잔차 에너지의 3.2%만 차지했습니다. 그 성분을 매번 제거하면 손상의 87%가 회복됐고, 코덱 안에서 다시 양자화해도 78%가 회복됐습니다. 같은 에너지의 무작위·비읽기 방향을 제거하거나 한 번만 제거했을 때는 회복이 거의 없었습니다. 최근 64개 query로 만든 쓰기 시점 추정은 실패했고, 정적 헤드 점수는 같은 바이트 예산의 교환 순위를 틀렸습니다. 따라서 이 실험에서 확인한 것은 **실제 미래 읽기를 알 때 어느 오차를 줄여야 하는가**이며, 그 방향을 생성 전에 맞히는 방법은 별도로 입증해야 합니다. [E‑0185 실험 요약](./PROMPT.md)