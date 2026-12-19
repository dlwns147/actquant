# Research review 1220-0635 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: first review: the kit just brought the project's own review (user 12-20).
Reviewers: codex, claude (Gemini's share today is used (19 calls, 8 % a day left of 54 %): Gemini sits out).

Answer every finding in ONE decisions.jsonl row at the next regular check: {"review": "process/review/1220-0635", "taken": ["F1"], "not": {"F2": "why, with the file"}}. A finding not taken goes to the next plan (process/review/open.md, read by both plan authors and the referee).

## F1
- claim: The score being optimised is termination, but the cost-model target still prices teacher-forced divergence; the user's modelling request (G-82, G-94) stays unanswered while empirical selectors and codecs run
- evidence: readings/E-0168-p4/results/extra.md:5,19: conditional correctness 96.3-97.5 % in all arms, DB7-G7 +27.8 all in capped items (-28.9); reading.md:25 caps 42-74 %; DEC-1220-e: 'a win is a codec gain, not the cost model'
- consequence: another round of Eq. 8 / JSD / replay variants that order plans by a quantity the benchmark does not score
- fix: the replan's math target becomes a finish-probability (end-token hazard) model, checked first on the 10 plans' cap outcomes already on file

## F2  NOW: the running step may be invalid
- claim: G-99 이후 두 실험의 수집 및 판정 코드가 장입력 미측정을 일관되게 처리하지 않는다.
- evidence: E-0169/code/collect169_p4.py:28, analysis169_p4.py:18, E-0170/code/collect170.py:23, analysis170.py:41. 양쪽 모두 600개 요구, 누락 판정은 반대.
- consequence: 장출력 분석이 막히거나 동일한 미측정 상태가 상반된 결론을 만든다.
- fix: G-99 적용을 별도 기록하고 장출력만 완전성 검사한다. 장입력 판정은 양쪽 모두 NA로 둔다.

## F3  NOW: the running step may be invalid
- claim: E-0169의 순위 판정은 동일 계획을 서로 다른 예측으로 중복 평가한다.
- evidence: E-0169/results/lock/forecast_p4_169.json, code/analysis169.py:34–49. DB7=A1인데 53.23과 55.3, 실제 10쌍을 15쌍으로 평가.
- consequence: 순위 개선을 종료율 모델의 예측력으로 오인할 수 있고 DB7 대비 승리는 불가능하다.
- fix: 동결 분석은 보존하고 고유 계획별 실제 selector 점수와 동률을 별도 분석한다. A1의 추가 선택 이득은 0으로 기록한다.

## F4
- claim: Idea-cycle trials are locked with go lines their own forecasts cannot reach, so the cycle cannot produce an advance
- evidence: process/ideas/1219-1822-G_80-S1-2/select.md:21,25: advance needs >= sham+4 = 59.75 MATH; forecasts A1 55.3, B1 59; select.md:17 power 67 % at +4; E-0169 p4.md:6-7 A1 tied at 869/1024 -> A1 = DB7, about 19 GPU-h of selector work (report.md:16)
- consequence: each replan round spends ~50 GPU-h on contests among near-DB7 plans whose spread (<= 2.5 pp, SE ~1) the design cannot resolve
- fix: the gate rejects any arm whose frozen forecast does not clear its own advance line, or whose selector statistic has no estimated resolution

## F5
- claim: 선택 시험의 예상 효과와 승리 조건이 맞지 않았다.
- evidence: process/ideas/1219-1822-G_80-S1-2/trial.md. 예상 +1.1%p, SE 1.22%p, 최종 반폭 3.14%p, sham 대비 예상 −0.45%p.
- consequence: 제안자가 예상한 결과가 그대로 나와도 승리할 수 없는 시험을 반복한다.
- fix: 선택 전에 예상 효과를 각 필수 대조군 및 동시 신뢰구간과 비교하고 승리 가능성이 없으면 기전 시험으로 분류한다.

## F6
- claim: E-0170's dither costs about a quarter of throughput, so a win would break G-97's hardware-friendly condition unless reported with it
- evidence: E-0170/report.md:4: 3,648 -> 2,768 tok/s (-24 %), state kernels 21.0 -> 29.6 ms (+41 %); goal_sources G-97: user gave no number
- consequence: an accuracy gain gets credited as a hardware-friendly codec when it moves further from the 6k tok/s bar
- fix: report accuracy next to the tok/s ratio in the E-0170 reading and ask the user for the allowed slowdown

## I1 (idea)
- 홀수 단계에 균등 subtractive dither를 적용하고 짝수 단계에 원래 격자로 복귀해 무입력 누적 잡음을 억제한다.
- test: E-0170의 두 기존 capture에서 RTN·IID·quad와 비교한다. 63단계 초기 악화가 남거나 255·511단계에서 양쪽 모두 RTN 대비 20% 감소를 유지하지 못하면 폐기한다.; cost: 기존 replay 기준 약 2~5 GPU분, 정확도 실행 없음.

## I2 (idea)
- Re-prefill refresh: every R tokens rebuild the GDN state by re-prefilling prompt plus text so far through the full-precision path and encode it once; zero extra bytes, compute only. Replaces ~2,000 accumulated re-encodes with one restoration error
- test: 200 non-verdict MATH items x 2 seeds, DB7 vs DB7 + refresh at R = 2048 by stop-and-resubmit in the existing whole-prompt-prefill engine; the idea is wrong if the cap share falls by less than 1/3 of the DB7 vs fp32-state gap; report the tok/s overhead; cost: about 3 GPU-h, no new kernel

