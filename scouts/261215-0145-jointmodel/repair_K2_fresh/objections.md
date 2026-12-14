# Objections to K2
## Pre-gate attack (other scout seat; PROCESS.md step 1 "Pre-gate attack"; answer as a repair, not counted as the post-gate repair)
The rival can produce the reversal on these units. A history that is simply worse leaves more reasoning still to do, and the receiver ordering at a fixed cap already depends on how much generation is left. No trajectory-specific representation is needed.

**The case.** Take the frozen direction where the state-heavy receiver wins after the state-heavy writer (d1 > 0) and loses after the KV-heavy writer (d2 < 0).

1. **Different blocks, generic cause.** A compressed-state writer mostly damages termination (E-0064; E-0100 "almost all through unfinished thinking"). So, as an illustration, 60% of its blocks still need more than 8K tokens after the block. The fp32-state writer's blocks stay A0-like, and 70% close within 4K. This is the rival's "one writer gives the better history" account.
2. **The ordering flips with remaining length.**
   - At one cap (160 MB), compressed state minus fp32 state (SPK − PK) is +2.2 in the 2–4K bin and −4.4 in the 8–12K bin (E-0118 p1, line 11).
   - Outside a fixed cap the gap is wider: K3S5 scores 0.94–0.96 below 8K but 0.66 at 8–16K, while KV4 + fp32 holds 0.85 (E-0108, line 21).
   - The best cell changes with the length a budget allows (E-0108 re-read, line 20).
3. **Resulting numbers.**
   - After the fp32-state (state-heavy) writer, with short remainders: state-heavy receiver 72%, KV-heavy receiver 79%.
   - After the KV-heavy writer, with long remainders: state-heavy receiver 61%, KV-heavy receiver 52%.
   - That gives d2 = +9 and −d1 = +7, so min(−d1, d2) = +7. Both lower bounds can clear +5, since the half-width is about 4.3 at n = 556.

The magnitudes are illustrative. The measured equal-cap bin gaps are ±2–4 pt, but they cross zero at the right boundary.

**Which clause fails.** Every byte and path check passes. Each clause of the WIN rule fires, yet the cause is a model indexed only by the remaining horizon, which the candidate's "cap, length and current codec" rule does not include. That model would make the same choice for any block with the same expected remainder.

**Repair.** Match or stratify on the A0-referenced remaining length at the block end (or distance to `</think>`). Require the reversal within remaining-length strata.

```attack
The rival produces the reversal through remaining generation length, without any trajectory-specific representation. Generic damage: a compressed-state writer mainly impairs termination (E-0064; E-0100 "almost all through unfinished thinking"), so its blocks leave long remainders (illustrative: 60% need >8K more tokens), while fp32-state-writer blocks stay A0-like (70% close within 4K). The receiver ordering already flips with remaining length at a fixed cap: at 160 MB, SPK − PK (compressed vs fp32 state) is +2.2 in the 2-4K bin and −4.4 at 8-12K (E-0118 p1, line 11). Outside a cap: K3S5 0.94-0.96 below 8K vs 0.66 at 8-16K, while KV4+fp32 holds 0.85 (E-0108, line 21); the best cell changes with the length a budget permits (line 20). Resulting illustrative numbers: after the fp32-state writer (short remainders), state-heavy receiver 72% vs KV-heavy 79% (d1 = −7); after the KV-heavy writer (long remainders), 61% vs 52% (d2 = +9). min(−d1, d2) = +7, so both lower bounds can exceed +5 at n = 556 (half-width ~4.3). Measured equal-cap bin gaps are only ±2-4 pt; the magnitudes are illustrative, but the sign crossing is measured. Byte/path checks pass and every WIN clause fires, yet the cause is a horizon-indexed model (expected remaining tokens), which the candidate's "cap, length and current codec" decision rule omits and which would choose the same for any history with the same remainder. Repair: match or stratify on A0-referenced remaining length (or distance to </think>) at the block end, and require the reversal within strata.
```


## Value gate round 1 — Codex gate (quoted)
"K2"
  verdict: PARK
  class: moderate
  pattern: ""
  parent: ""
  missing: "실제 두 작성 블록에서 출발한 공통 A0의 잔여 길이 차이가 설명할 수 있는 역전의 상한이, 확보 가능한 문제 수에서 5점 역전을 판정할 만큼 작은가. 가장 싼 측정은 1문제 재생 확인 후 64개 개발 문제에서 두 블록 각각의 A0 후속 생성을 같은 난수로 짝지어 실행하고, 사전에 고정한 길이 변수와 미종료 상태의 불일치율 상한 및 적격 쌍 수를 함께 산출하는 것이다. 8,192토큰 잔여·1,000 tok/s 가정에서 한 쌍씩의 참조 생성은 최대 0.29 GPU-h다. 원안의 작성·수신 비용을 비례 적용하면 약 1.46 GPU-h가 추가된다. 유효한 편향 상한과 문제별 짝분산을 적용한 판정이 전체 64 GPU-h 안에 가능하면 교차 시험을 진행한다. 상한이 너무 크거나 적격 쌍이 부족하면 이 범위에서 중단한다. 성긴 길이 구간의 일치율만으로는 진행하지 않는다."
  searched: "2026-12-15. 기존 검색 재사용(2026-12-15 원문 확인) '2612.11997 compression non-termination identical prefixes; cache quantization termination forced answer', 'hybrid recurrent state KV cache joint allocation, precision history, Qwen3.5, long decode'. 추가 검색 'writer reader reasoning remaining length KV state quantization trajectory reversal after:2026-12-14', 'Remaining Count Probe reasoning length github 2607.05316'."
  nearest: "arXiv:2612.11997 본문 writer–reader swap 및 공개 범위 부록, arXiv:2607.05316 §2·표 3·그림 2 및 github.com/mamerzouk/llm-output-length의 train_offline.py와 evaluate_probes.py, arXiv:2610.34350 §5.1 그림 2·표 1, arXiv:2611.38968 §4.2. 내부 E-0111 locked/unreviewed, 이력상 audit pass(kill), E-0118 p6 미확정."
  shown: "2612.11997은 같은 접두사에서 압축 모델의 루프 진입이 늘어남을 보였다. 작성기와 수신기를 교차한 수치는 저자 요청으로만 제공되며 대상은 밀집 모델과 압축 모델이다. 2607.05316의 Llama-3.1-8B/GSM8K 자연 종료 표본에서 잔여 길이 예측 MAE는 34.5토큰이고 중앙값 기준은 70.2다. 2610.34350은 뒤의 199토큰을 유지해도 첫 토큰 교체가 잔여 추론 길이를 바꾼다고 보였다. E-0111에서 144.83 MB의 PK와 LS는 60.3%와 60.7%였고 기존 다섯 정책의 문제별 교차검증 선택은 PK 대비 −0.2점 [−1.2,+1.0]이었다. 이 선택은 작성 블록 이후의 정보를 사용하지 않았다."
  open: "동일 문제·위치·최대 메모리에서 실제 작성 블록별 공통 참조 잔여 길이의 차이로 설명할 수 있는 범위를 넘어서 두 수신 배분의 순위가 양방향으로 5점 이상 바뀌는가. 미공개 교차 실험은 대상과 배분이 달라 이 질문을 결정하지 않는다."
  reason: "수정안은 잔여 길이만으로도 생길 수 있는 역전을 승리에서 제외하므로 원래의 반례는 해소된다. 다만 그 보정이 가능한지는 아직 모른다. 잔여 길이만의 함수인 수신기 정확도 차이가 [−1,1]에 있으면 두 역사에서 부호를 뒤집은 이득 중 작은 값은 두 잔여 길이 분포의 총변동거리 이하이다. 같은 난수로 짝지은 두 참조 길이의 불일치 확률은 그 거리의 보수적 상한을 준다. 이 계산은 문제별로 적용한 뒤 평균해야 하며 예측값의 평균 오차만으로 대체할 수 없다. 64쌍에서 불일치가 0이어도 단측 95% 상한은 약 4.6점이므로 개발 화면만으로 5점 역전을 인증할 수는 없다. 제안의 556문제와 20% 불일치 가정에서는 보정 전 동시 반폭이 약 4.3점이다. 실제 7점 역전을 판정하려면 보정 전에도 약 2,510문제가 필요하고 작성·수신만 약 57.3 GPU-h다. 59회 참조 생성의 149 GPU-h는 특정 검증법의 비용으로 모든 설계의 하한은 아니다. 따라서 기각보다 타당성 측정이 맞다. 이 결과가 바꾸는 결정은 배분기에 궤적 정보를 추가할 연구 가치이며 실제 배분법의 우위까지 증명하지는 않는다."
  contribution: "승리하면 잔여 길이만으로 공동 배분을 결정하는 모형이 놓치는 생성 이력의 효과를 보이고 궤적 기반 배분 연구를 정당화한다. 패배하면 해당 작성기 쌍·상한·시점에서 5점 이상의 양방향 역전을 근거로 궤적 정보를 요구하는 주장을 폐기한다."
  repair: "공통 참조의 잔여 길이를 자연 종료 시점과 상한 미종료 표시로 명시하고 그 관측 범위에 결론을 한정한다. 전체 잔여 길이 분포를 대상으로 하려면 검열된 꼬리까지 포함한 보수적 상한을 사용한다."
  accept_if: ""
  design: "개발 64문제에서 수신 결과를 보기 전에 길이 변수와 적격 조건을 고정한다. 작성 블록 두 개 각각에 공통 A0, KV 중심 수신기, 상태 중심 수신기와 적격한 공통 최선 배분을 적용한다. 공개 길이 예측기는 선별 비용을 줄이는 데만 쓰고 독립 참조로 오차를 검증한다. 위의 불일치 상한과 동시 신뢰구간을 합친 뒤 양방향 하한이 모두 +5점을 넘는 결과를 64 GPU-h 안에서 식별할 수 있을 때만 본시험으로 간다. 한 방향의 상한이 +5점 미만이면 해당 역전 주장을 폐기한다. 나머지는 보류하며 공통 배분이나 길이만 쓰는 배분이 실용적으로 동등하면 더 싼 쪽을 유지한다."

- id: 

## Value gate round 1 — Claude gate (quoted)
"K2", verdict: REJECT, class: incremental, pattern: "measurement-only", parent: "E-0111 (method contest, pass(kill))", missing: "", searched: "2026-12-14 재사용: 'hybrid recurrent state KV cache joint allocation, precision history, Qwen3.5, long decode'(1101), 'arxiv dynamic KV cache quantization irreversible precision promotion replay path dependence...'(1129); 2026-12-15 'autoregressive reasoning token perturbation trajectory recovery quantization first divergence'(1138)", nearest: "arXiv:2607.05316 Remaining Count Probe §2; arXiv:2612.11997 writer-reader 선례; 내부 E-0111 교차적합 항목별 오라클 −0.002 [−0.012, +0.010], A0 길이 사분위 오라클 −0.005 [−0.015, +0.017] @144.83 MB", shown: "144.83 MB에서는 항목별 레시피 선택도, 남은 길이(A0 길이) 조건 선택도 PK를 넘는 이득을 내지 못한다", open: "다른 상한(E-0118 160 MB 길이 구간 부호 반전)에서 이력 조건 분할의 회고적 상한", reason: "작성자가 WIN을 내렸고 '인과 검정만으로는 할당기가 나오지 않는다'고 명시했다. 어떤 결과든 할당 결정은 바뀌지 않는다. 같은 결정에 대해 E-0111의 항목별 오라클 상한이 이미 0 근처다. 작성자 산술로도 7점 반전을 판정하려면 대조당 약 2,510쌍이 필요하고, 남은 길이 검증만 약 149 GPU-h로 64 GPU-h 상한을 넘는다.", contribution: "승: 같은 메모리·위치에서도 생성 이력이 남은 길이를 넘어 최적 KV/state 분할을 뒤집는다 / 패: 이 쌍·상한에서 반전 요구는 은퇴한다. 어느 쪽도 출시 레시피를 바꾸지 않으므로 증분이다", repair: "먼저 D-009 상한을 보일 것: E-0118 다중 상한 행에서 이력 또는 길이 조건 항목별 오라클이 고정 최선 셀보다 ≥ +3점인 상한이 있는지 CPU로 계산. 있으면 그 상한에서 이력 또는 길이 조건 온라인 분할 전환 방법을 PK, 최선 정적 셀과 같은 바이트로 겨루는 방법 질문으로 다시 낼 것", accept_if: "", design: ""}
- {id: 
