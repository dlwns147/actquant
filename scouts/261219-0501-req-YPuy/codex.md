| 분야 | 법칙·모델 | 우리 문제에 대입하면 | 해결하는 약점 | 판단 |
|---|---|---|---|---|
| 양자화·민감도 | GGA Eq. 8 + PW-S8 | FP 상태의 폭별 반올림 오차에 미래 토큰 손실의 writeback gradient를 곱한다. 실제 바이트를 제약으로 head별 폭을 고른다. | 상태 오차의 크기만으로는 놓치는 head별 중요도를 반영한다. | **현행 기준.** 공개 Qwen3.5-4B 비교에서 같은 PW-S8을 쓴 STEP보다 69.83% 대 63.67%였다. [GGA+PW, §4.2 및 표 7](https://arxiv.org/html/2610.39931v1) |
| 제어·신호처리 | 관측 가능성 Gramian, STEPQuant | erase와 decay를 통과한 상태 오차를 미래 \(q_t\)로 읽는다. 폭은 오차의 크기를, 바이트는 폭의 조합을 제한한다. | 오차가 얼마나 오래 남고 어느 방향에서 읽히는지 설명한다. | 새 후보에서 제외. 고정 입력에서 단일 주입의 readout 에너지는 이론으로 계산된다. 실제 재양자화와 RMS 이후의 유한한 읽기 실패는 별개다. [STEPQuant, 명제 1 및 부록 B](https://arxiv.org/html/2609.38169v2), [Low-Bit Recurrent States, §2–3](https://arxiv.org/html/2609.30950v1) |
| 수치해석·동역학 | 반복 반올림 오차, scale–state feedback | 쓰기마다 현재 old state가 다음 scale을 정한다. 폭이 좁으면 격자가 상태와 함께 움직이고 오차가 누적되거나 상쇄된다. | FP 궤적의 단발성 반올림으로 빠지는 피드백을 설명한다. | 메커니즘으로 채택. norm 안정성을 폭 비용으로 쓰는 경로는 제외. FP scale을 빌려 폭주를 없앤 공개 개입에서도 초과 NLL의 약 3분의 2가 남았다. PACE의 주기 변경은 고정 codec 조건 밖이다. [When Dynamic Scaling Fails, §5–8](https://arxiv.org/html/2610.15139v1), [LoReS, 명제 3](https://arxiv.org/html/2611.01864v1), [PACE, §1 및 §6](https://arxiv.org/html/2610.29545v1) |
| 시스템 식별·저장 채널 | **실제 write를 바꾼 뒤 읽기에서 두 경우를 구별하는 비용** | 같은 key·erase·후속 입력 아래 value 하나만 바꾼다. PW queue를 지난 뒤 실제 RMS·gate·projection에서 어느 write였는지 판별한다. 폭별 판별 손실로 동일 바이트 계획을 선택한다. | 큰 상태 오차와 실제로 읽을 수 있는 정보의 소실을 구분한다. | **유일한 후보.** Reservoir computing의 입력 복원 실험이 출발점이다. 여기서는 decoder를 새로 학습하지 않고 실제 read 경로와 FP에서 정한 판별 경계를 고정한다. [Dambre et al., 정리 4·7](https://pmc.ncbi.nlm.nih.gov/articles/PMC3400147/) |
| 확률과정·언어 생성 | 유한 시간 도달 확률, 의미 단위 출력 분포 | 저장 폭이 생성 경로와 종료를 바꾼다. 정답을 내고 끝나는 경로의 확률이 최종 성능을 정한다. | 토큰 손실과 16,384 토큰 이내 정답이라는 목표의 차이를 직접 표현한다. | 폭 비용 후보에서 제외. 종료확률에는 정답 여부가 없고, 의미 분포에는 정답 의미의 방향이 없다. 프로젝트의 `vsp1`, `cst1`, `fpt1`, `tbr1`도 이 연결을 별도로 요구한다. [Bellemare et al.](https://proceedings.mlr.press/v70/bellemare17a.html), [Kuhn et al., §4](https://arxiv.org/html/2302.09664v3) |

**결정은 Eq. 8 유지다.** 다음 수학 검토에 올릴 후보는 하나다. 같은 크기의 상태 오차라도 **이미 쓴 내용을 나중에 구별해 읽을 수 없게 만드는 폭**에는 더 높은 비용을 매긴다. 이 비용이 실제 Qwen에서 Eq. 8과 반대인 동일 바이트 교환을 만드는지는 아직 확인되지 않았다. 첫 관문에서 그 교환이 나오지 않으면 후보를 접는다.

## Eq. 8이 잘하는 것과 폭 결정을 바꿀 수 있는 약점

Eq. 8의 writeback adjoint는 기준 경로에서 이미 끝난 현재 read를 빼고 미래 손실의 민감도를 반영한다. 한 번의 보정으로 768개 head의 폭 후보를 비교할 수 있고, 넓은 범위의 계획에서 정확도와의 순위상관은 0.90이었다. 같은 96개 그룹 단위의 9.08 MB 비교에서도 gradient 비용이 output-distance 비용보다 \(5.7\pm1.4\)%p 앞섰다. 7 MB 그룹 비교에서는 \(9.2\pm2.2\)%p 앞섰고, write 방향 손실 점수는 14%p 뒤졌다. 이 결과들은 gradient를 제거하는 것 자체에 이점이 없음을 보여준다. [GGA, §4.2](https://arxiv.org/html/2610.39931v1), [프로젝트 관측 기록](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0501-req-YPuy/pk/process/observations.md)

| 약점 | 수학과 프로젝트 증거 | 폭 결정에 미치는 영향 |
|---|---|---|
| **대각 제곱은 실제 손실의 이차항과 다르다.** | 고정 경로에서 방향미분은 \(G^\top e\)다. 이를 제곱해도 \((G^\top e)^2\)에는 좌표 간 교차항이 남고, 실제 손실의 Taylor 전개에는 \(G^\top e\)와 Hessian이 따로 들어간다. Eq. 8은 시간·좌표별 \((G_i e_i)^2\)를 합친다. E-0075에서 시간 공분산과 bias를 복원하자 폭 배치는 바뀌었으나 held-out 손실 예측은 개선되지 않았다. | 폭을 바꿀 수 있다. 교차항 복원만으로 더 좋은 폭을 고른다는 증거는 없다. |
| **FP 상태에서 재는 국소 오차는 배포된 codec의 유한한 오차와 다르다.** | 고정 입력에서도 실제 반올림 잔차는 이전 오차가 들어간 상태와 그 상태의 scale에 의존한다. E-0139의 독립 주입식 가격은 실제 replay 가격보다 130–270배 컸다. E-0142의 미종료 7 MB 생성에서 4,096 토큰 시점 층별 상대 오차는 0.26–1.26이었고, 한 층의 최대 head norm 비 중앙값은 3,824였다. 같은 prefix에서 FP 재구성과 이후 FP 유지를 함께 적용하자 정확도가 29.9%p 회복됐다. | 저폭 head의 가격을 바꿀 수 있는 근거다. 개입은 상태 전체와 이후 정밀도를 함께 바꿨으므로 특정 head의 승격 효과는 식별하지 못했다. RMS 때문에 raw norm 비를 read 손실로 바로 바꿀 수도 없다. [E-0142 p1](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0501-req-YPuy/pk/e142_p1.md), [STEPQuant 명제 1](https://arxiv.org/html/2609.38169v2), [scale yoking 개입](https://arxiv.org/html/2610.15139v1) |
| **head별 가격의 합은 전체 계획의 응답을 보장하지 않는다.** | head 출력이 합쳐진 뒤의 비선형 처리와 이후 입력·gate 변화는 단위 점수에 없다. E-0128 p24b에서 전체 계획 거리는 단위 비용 합의 0.14–0.68이었다. 한편 정확도 순위상관은 live readout의 gradient 가중 버전 0.681, 비가중 버전 0.482였다. | 단위 비용이 비슷한 교환에서 중요하다. 전체 계획 replay도 상관 0.715였고 Eq. 8 대비 차이의 구간은 \([-0.146,+0.357]\)이었다. replay는 강한 비교 자료지만 더 좋은 폭 선택기로 입증되지 않았다. [E-0155 p2](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0501-req-YPuy/pk/e155_p2.md) |
| **보정의 길이와 목적함수가 다르다.** | 유한 길이 보정은 긴 기억의 기여를 잘라낼 수 있다. 공개 Corrected Fisher는 이 효과를 retrieval pruning에서 확인했다. 우리 E-0138에서는 2K에서 16K로 늘린 Eq. 8이 오히려 18.75%p 낮은 계획을 골랐다. 7 MB에서는 Eq. 8이 H7을 HG7·HX1017보다 선호했으나 실제 정확도는 각각 15.6·17.9%p 반대였고, 계획 간 정확도 차이는 주로 cap 도달에서 왔다. | 이미 폭 결정을 뒤집는 약점이다. 긴 텍스트를 더 보는 것과 필요한 정보를 보존하는 폭을 고르는 것은 다른 문제다. 공개 BF16 반올림 개입도 종료가 수치 오차에 민감함을 보였지만, 우리 INT2–4에서 어떤 write가 원인인지는 알려주지 않는다. [E-0153 p4](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0501-req-YPuy/pk/e153_p4.md), [Corrected Fisher](https://arxiv.org/abs/2612.12939), [Lost in Rounding, §6](https://arxiv.org/html/2611.12127v1) |
| **보정과 배포의 K3 경로 차이** | K3는 이후 head 입력과 adjoint를 바꿀 수 있다. E-0144의 K3 보정은 3–4%의 head 폭을 바꿨다. 두 텍스트에서 상관은 0.683·0.660으로, K3를 끈 0.638·0.666에 일관되게 앞서지 않았다. E-0155 전체 replay의 K3 on/off 계획 순위상관은 0.997이었다. | 일부 폭은 바뀐다. 현재 증거는 K3 경로 차이를 7 MB에서의 주된 오순위 원인으로 지지하지 않는다. [프로젝트 관측 기록](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0501-req-YPuy/pk/process/observations.md), [E-0155 p2](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0501-req-YPuy/pk/e155_p2.md) |

## 후보 1. 과거 write의 판별 가능성을 보존하는 폭 비용

**가설.** 폭을 낮출 때 어떤 head에서는 read가 많이 움직여도 저장된 두 내용을 구별할 수 있다. 다른 head에서는 read 변화가 작아도 두 내용이 같은 판별 영역으로 들어간다. 두 번째 head에 바이트를 주는 편이 7 MB 장기 생성에서 유리하다는 것이 경쟁 가설이다. E-0142의 복구와 E-0153의 cap 패턴은 이 가설을 시험할 이유를 준다. 어느 write가 소실됐는지까지 보여주지는 않는다.

**모델.** \(\beta_t\)를 erase 계수, \(b_h\)를 저장 폭으로 쓴다. W4/K3, FP32 recurrent-state 기준의 비벤치마크 trace에서 \(a_t,\beta_t,k_t,v_t,q_t\)와 read gate를 수집한다. head \(h\)의 시점 \(\tau\)에서 실제 \(v_\tau\)와 직전의 실제 \(v_{\tau-1}\)를 두 가능한 payload로 사용한다. 두 경로의 \(a,\beta,k\)와 이후의 모든 입력은 같다. 이 선택은 실제 value의 크기와 좌표 구조를 보존하지만, 현재 key와 직전 value의 결합이 자연스럽다는 보장은 없다.

\(X^i_{h,t}(b_h)\)는 payload \(i\in\{0,1\}\)의 old state와 PW-S8 queue다. \(F_{b_h}\)는 실제 codec 전이로, erase \(a_t(I-\beta_t k_t k_t^\top)\), write \(\beta_t k_t v_t^\top\), queue의 전파·병합, 현재 old state에서 scale을 다시 구하는 단계까지 포함한다. \(S(X)\)는 현재 read가 보는 합성 상태이고 \(W_h\)는 해당 head의 output projection이다.

\[
 X^i_{h,t}(b_h)=F_{b_h}\!\left(X^i_{h,t-1}(b_h);a_t,\beta_t,k_t,v_t^i\right),
 \qquad
 y^i_b=W_h\!\left[g_t\odot\operatorname{RMSNorm}
       \!\left(q_t^\top S(X^i_{h,t}(b_h))\right)\right].
\]

FP32 state 경로의 두 read를 \(y^0_\star,y^1_\star\)라 하고 \(d=y^1_\star-y^0_\star,\ m=(y^0_\star+y^1_\star)/2\)로 둔다. 고정 판별기는 \(d^\top(y-m)\)의 부호로 payload를 고른다. 오판정 손실은 1, 동점은 \(1/2\)이다. \(\|d\|^2\)는 오판정 시 두 **기준** read 중 틀린 것을 재구성하는 제곱 손실이다. FP에서 구별되지 않는 probe는 기여가 0이다.

\[
 C_{\rm write}(h,b_h)=
 \mathbb E_{\text{trace},\tau,t}\!
 \left[\frac{\|d\|^2}{2}
   \sum_{i=0}^{1}\ell\!\left((2i-1)d^\top(y^i_b-m)\right)\right],
 \qquad
 \widehat b=\arg\min_{\sum_h M_h(b_h)=B}\sum_h C_{\rm write}(h,b_h).
\]

\(M_h\)는 packed ledger의 payload·scale·pivot·queue 바이트다. 이 합은 무작위로 고른 한 head의 probe를 복원하는 비용이다. 생성 정확도나 전체 네트워크 손실의 분해를 가정하지 않는다. 모든 폭은 자기 폭의 history에서 시작하며 공통 2-bit base는 쓰지 않는다.

**증명 계획과 가정 점검.** 최근접 FP prototype 판별을 전개하면 위 부호 규칙과 오판정 비용이 나온다. \(d\neq0\)에서 \(\|y_b^i-y_\star^i\|<\|d\|/2\)이면 판별 손실은 정확히 0이다. 따라서 유한 probe 집합에서 작은 오차의 극한은 Eq. 8의 이차식으로 돌아가지 않는다. 반대로 같은 queue·코드·scale로 두 경로가 합쳐지면, 이후 입력을 고정한 동안 그 write를 다시 구별할 수 없다. 검토에서는 **실제 저장 상태의 합류**와 **read 경계만 넘은 경우**를 구분한다. queue 경계에서 packed oracle과 일치하는지, \(\|d\|\)와 판별 margin이 수치 오차보다 큰지, trace를 반으로 갈라도 교환 부호가 같은지를 확인한다. 고정 suffix에서의 인과 비교는 설계로 성립한다. 자유 생성에서도 그 write가 중요한지, 고립 head의 판별 손실이 downstream에서 보상되는지는 검증 대상이다. 이 지점이 `irl1`의 선형·가우시안 MSE, `lup1`·`rwe1`의 실현 readout 오차, `csx1`의 상태 에너지 제약과 다르다. [기존 유도 목록](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0501-req-YPuy/pk/derivations.jsonl)

**동일 바이트 교환.** 예를 들어 A에서 2→3 bit가 합쳐진 두 read를 다시 구별하게 만들고, B에서는 두 폭 모두 올바른 판별 영역에 남는다고 하자. Eq. 8의 비용 감소가 A에서 1, B에서 4인 경우 Eq. 8은 \((A2,B3)\), 이 모델은 \((A3,B2)\)를 고른다. 이는 서로 다른 결정을 내리는 조건의 예이며 실측값은 아니다. 실제 첫 검사에서는 E-0142의 recurrent layer 22, head 16을 A로 두고, packed ledger에서 2↔3 교환이 정확히 같은 바이트인 B만 검사한다. 보정 trace의 독립된 두 절반에서 모두 역순인 교환 하나를 동결한다. 이 교환 검사에는 Eq. 8 계획의 폭 배치를 사용하지 않는다. 실제 역순 교환이 없으면 H7/HG7의 사후 결과를 근거로 후보를 살리지 않는다.

**가장 싼 판정.** 비벤치마크 16K trace 24개에서 4K 이후 512 토큰 간격으로 16회 fork하고, fork당 512 토큰을 replay한다. 읽기는 stride 32로 채점하므로 첫 read는 write가 8-entry queue를 지난 뒤다. 네트워크는 128-token chunk 경로에서 입력을 캡처하고, head replay만 매 write를 실행한다. 원래 payload 경로를 재사용하면 \(24(16{,}384+16\cdot512)\cdot768\cdot6\approx2.72\times10^9\) head-transition이다. 6개 경로는 다섯 폭과 FP32다. head가 \(128\times128\)이면 약 \(4.45\times10^{13}\) element-update다. 판별 내적은 \(W_h^\top W_h\)로 128차원에서 계산할 수 있다. 실효 처리량 \(2\times10^9\) element-update/s를 가정하면 replay는 약 6.2 GPU-h다. 캡처와 smoke를 포함해 8 GPU-h, 4 GPU에서 한 4시간 cycle을 목표로 한다. 처리량과 oracle 일치는 한 trace smoke에서 확인해야 한다.

교환 부호가 재현되면 두 점수로 **독립적으로** 고른 정확히 7 MB인 두 계획을 동결한다. 기존 Eq. 8/GGA+PW 계획을 비교군으로 두고, 새 MATH 200문항에서 동일한 문항별 seed, W4/K3, codec, 16,384 cap, finalize87로 채점한다. 1차 추정량은 문항별쌍 정확도 차이다. 두 arm의 불일치율이 35%라고 가정하면 95% 반폭은 약 8.2%p이고, 최악의 정규근사 반폭은 13.9%p다. 35%는 비용 산정을 위한 가정이다. 두 arm 합산 최악의 생성량은 655만 토큰이다. arm당 실효 200 tok/s라면 각각 4.55 GPU-h이며, 4개 동일 GPU에 나누면 생성 시간은 약 2.3시간이다. 큐 대기와 실제 처리량은 확인되지 않았다. 기존 E-0153 패널의 210쌍은 120문항을 공유하므로 독립 표본으로 취급하지 않는다. [E-0153 p4](/login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0501-req-YPuy/pk/e153_p4.md)

**선택 기준.** 새 문항의 paired 95% 구간 하한이 0을 넘으면 이 모델을 full derivation과 다음 예산의 동결 검증에 올린다. 상한이 0 이하면 Eq. 8을 선택한다. 구간이 0을 포함하면 현행 배치를 유지하고 우열은 미결로 기록한다. 종료율, 종료한 답의 정확도, norm과 margin, 그리고 같은 replay에서 얻는 readout MSE는 기전 진단에 쓴다. 실제 역순 교환, score의 처리량, fresh verdict는 아직 없다. E-0128·E-0138·E-0139·E-0144·E-0154의 원시 배열과 실행 로그는 확인하지 못해 첨부 요청과 관측 기록에 의존했다. `grounding.md`는 제공된 디렉터리에 없었다.

```gaps
gaps:
- title: "과거 write의 FP 판별 경계를 보존하는 head별 정밀도"
  root_question: "같은 저장 바이트에서, 과거 write를 구별해 읽는 능력을 보존하면 국소 next-token loss 민감도를 보존할 때보다 장기 생성 정답률이 높아지는가?"
  contribution: "유한 codec의 개별 write 판별 비용이 gradient 배치보다 높은 capped accuracy를 달성하면, hybrid 모델 배포자는 큰 상태 오차보다 읽을 수 있는 기억을 잃는 head에 정밀도를 우선 배정할 근거를 얻는다."
  source_type: "bridge"
  source: "Dambre et al. 정리 4·7은 구동계 입력 복원의 원리를 제공한다. 빼면 개입의 이론 근거가 사라진다. E-0142 p1 §3은 유한 오차와 상태 복구 효과의 근거다. 빼면 저폭에서 국소 근사를 벗어날 직접 근거가 약해진다. E-0153 p2/p4와 E-0155 p2 표 17 이후는 endpoint와 replay rival의 근거다. 빼면 같은 바이트에서 겨룰 이유와 가장 강한 측정 대안을 잃는다."
  thesis: "D1-math / G-80 / G-81 state-first"
  hypothesis: "실제 PW-S8 전이에서 value 하나를 두 실제 payload로 바꾼 후, queue에서 빠진 write를 고정 FP prototype 판별기로 읽는다. 폭별 기대 비용은 prototype 간 제곱거리로 가중한 오판정률이다. 국소적인 read 오차가 커도 경계를 유지하는 폭보다, 작은 오차로 경계를 넘는 폭을 먼저 승격하면 7 MB capped accuracy가 오른다."
  rival: "같은 codec·head 단위·packed bytes의 Eq. 8/GGA+PW. Eq. 8은 gradient 비용을 더 크게 줄이는 배치를 고른다. 실제 역순 교환과 새 문항의 양의 paired accuracy 하한이 함께 나오면 Eq. 8 배치의 동등 이상 성능을 배제한다. Whole-plan replay와 live readout은 진단 비교다."
  estimand: "새 MATH 문항에서 두 동결 7 MB 계획의 문항별쌍 finalize87 정확도 차이"
  poc: "증명은 최근접 prototype 경계, 반거리의 무오류 한계, packed 상태 합류 이후 구별 불가를 유도한다. 비벤치마크 24 trace, 폭당 768 heads, 16 write forks/trace, 512-token fork, read stride 32. 한 trace에서 packed parity와 처리량을 확인하고 두 절반에서 역순 교환 하나를 동결한다. 이후 fresh MATH 200문항, 두 독립 계획, 동일 seed, cap 16384, finalize87. 각 단계 한 cycle 목표다."
  win_kill: "독립 보정 절반에서 같은 역순 교환이 없으면 후보를 접는다. 교환이 재현되면 paired 95% CI 하한 > 0일 때 full derivation과 다음 예산 검증으로 진입한다. 상한 <= 0이면 Eq. 8을 선택한다. 0을 포함하면 현행 배치를 유지하고 판정은 미결이다."
  secondary: "cap 도달률, 종료한 답의 정확도, packed 상태 합류율, norm과 read margin, 같은 trace의 live readout MSE"
  arithmetic: "보정은 FP reference 포함 2.72e9 head-transition과 약 4.45e13 element-update. 가정한 처리량에서 replay 6.2 GPU-h, 캡처와 smoke 포함 8 GPU-h 목표. verdict 각 arm 최대 3.277M generated tokens와 4.55 GPU-h at 200 tok/s. n=200에서 discordance 0.35를 가정하면 95% 반폭 약 8.2%p, 최악의 정규근사 반폭 13.9%p. 기존 5.7·9.2%p는 E-0128의 group-based gradient 대 output-distance 개입이며 이 후보의 기대 효과로 사용하지 않는다."
```

```searches
searches:
- {query: "GGA pure-write STEPQuant PACE LoReS observability Gramian recurrent state quantization", where: "arXiv primary papers", hits: ["arXiv:2610.39931", "arXiv:2609.38169", "arXiv:2610.29545", "arXiv:2611.01864", "arXiv:2609.30950"], open: "Fixed-codec per-head selection for W4/K3 and long-generation capped accuracy"}
- {query: "scale-state feedback recurrent state quantization yoking; bf16 recurrent state makes hybrid models think longer; memory length corrected Fisher pruning", where: "arXiv primary papers", hits: ["arXiv:2610.15139", "arXiv:2611.12127", "arXiv:2612.12939"], open: "Which naturally occurring writes cease to be readable at a given deployed width"}
- {query: "information processing capacity dynamical systems fading memory input reconstruction Dambre", where: "Scientific Reports / PMC", hits: ["doi:10.1038/srep00514"], open: "Finite write interventions through the actual frozen model read interface"}
- {query: "distributional Bellman return distribution; semantic invariance sequence probability", where: "PMLR / arXiv", hits: ["PMLR:70/bellemare17a", "arXiv:2302.09664"], open: "A benchmark-free link from a terminal observable to correct completion under changed state precision"}
refs:
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-19"}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169v2", checked: "2026-12-19"}
- {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/html/2610.29545v1", checked: "2026-12-19"}
- {id: "arXiv:2611.01864", title: "Quantizing Recurrent Language Models Is Easier Than You Think", url: "https://arxiv.org/html/2611.01864v1", checked: "2026-12-19"}
- {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", url: "https://arxiv.org/html/2609.30950v1", checked: "2026-12-19"}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale–State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139v1", checked: "2026-12-19"}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", url: "https://arxiv.org/html/2611.12127v1", checked: "2026-12-19"}
- {id: "arXiv:2612.12939", title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention", url: "https://arxiv.org/abs/2612.12939", checked: "2026-12-19"}
- {id: "doi:10.1038/srep00514", title: "Information Processing Capacity of Dynamical Systems", url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC3400147/", checked: "2026-12-19"}
- {id: "PMLR:70/bellemare17a", title: "A Distributional Perspective on Reinforcement Learning", url: "https://proceedings.mlr.press/v70/bellemare17a.html", checked: "2026-12-19"}
- {id: "arXiv:2302.09664", title: "Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation", url: "https://arxiv.org/html/2302.09664v3", checked: "2026-12-19"}
papers:
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", date: "2026-10", result: "Eq. 8 uses a squared writeback adjoint; 4B GGA+PW 69.83 vs STEP+PW 63.67", assumption: "FP calibration snapshots and diagonal cost", endpoint: "Seven-task macro accuracy", open: "Equal-byte W4/K3 INT2–4 exchanges", contradicts: ""}
- {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", date: "2026-09", result: "Prop. 1 propagates errors; App. B gives single-injection readout Gramian", assumption: "Identical inputs and gates; contraction under normalized keys and bounded gates", endpoint: "Readout error and quantized task performance", open: "Codec-dependent write distinguishability", contradicts: ""}
- {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", date: "2026-10", result: "Buffered periodic rounding reduces re-encoding error", assumption: "Changes rounding schedule and buffer; thinking disabled for generation tests", endpoint: "Task scores, including MATH-500 at 1024 tokens", open: "Fixed-PW codec and 16K completion", contradicts: ""}
- {id: "arXiv:2611.01864", title: "Quantizing Recurrent Language Models Is Easier Than You Think", date: "2026-11", result: "Prop. 3 retains RTN cross terms and cancels them in expectation under conditional unbiasedness", assumption: "Scalar decay and the proposition's fixed propagation model", endpoint: "Accumulated state squared error", open: "INT2–4 dynamic-scale deterministic codec with generation feedback", contradicts: "Independent deterministic rounding injections"}
- {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", date: "2026-09", result: "Gramian weights reduce excess NLL in simulated per-token low-bit storage", assumption: "Decay-based error propagation and readout MSE", endpoint: "Excess NLL", open: "Exact-codec generated answers", contradicts: ""}
- {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale–State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", date: "2026-10", result: "Scale yoking removes norm runaway while much excess NLL remains", assumption: "GDN-0.8B/2B forced text with the authors' quantizers", endpoint: "Norm and excess NLL", open: "Which same-codec width exchanges preserve useful writes", contradicts: "Norm stability suffices as functional criterion"}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", date: "2026-11", result: "Same-width stochastic rounding restores Qwen3.5-9B's FP32 accuracy and near-FP32 cap count", assumption: "BF16 state and tested samplers", endpoint: "Accuracy, generation length, cap hits", open: "Transfer to fixed INT2–4 PW-S8", contradicts: "Precision resolution alone explains BF16 length failure"}
- {id: "arXiv:2612.12939", title: "Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention", date: "2026-12", result: "Abstract reports memory-length correction of finite-window Fisher for retrieval pruning", assumption: "GDN-1.3B and channel pruning", endpoint: "Retrieval", open: "Whether the truncation model transfers to low-bit writeback and generated answers", contradicts: ""}
- {id: "doi:10.1038/srep00514", title: "Information Processing Capacity of Dynamical Systems", date: "2012-07", result: "Bounds summed reconstruction capacities of orthogonal input functions by the number of accessible outputs", assumption: "Output readout class and orthogonality; fading memory plus full rank for equality", endpoint: "Input-function reconstruction", open: "Fixed read geometry and finite codec-induced decision failures", contradicts: ""}
- {id: "PMLR:70/bellemare17a", title: "A Distributional Perspective on Reinforcement Learning", date: "2017-08", result: "Bellman equation on the distribution of a defined return", assumption: "Specified transition and reward laws", endpoint: "Return distribution", open: "Benchmark-free reward that identifies correctness", contradicts: ""}
- {id: "arXiv:2302.09664", title: "Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation", date: "2023-02", result: "Aggregates equivalent sequences and improves QA uncertainty estimation", assumption: "Sampled generations and contextual entailment classifier", endpoint: "Uncertainty about QA correctness", open: "Identifying the correct meaning and a per-head byte decision under a cap", contradicts: ""}
```