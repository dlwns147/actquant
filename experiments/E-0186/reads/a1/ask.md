# Question
Addendum C (results/prereg.md, frozen; files /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0186/out/pilotC_qwen9_b8.jsonl and /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0186/out/pilotC_qwen9_hx_b3.jsonl, histories 9-12): under the 3-bit codec, do residuals of successive writes partly cancel in what is read, and does past-read removal V destroy that cancellation (accumulated read error up while the independent per-write error goes down)? SUPPORTED explains the V reversal by accumulation; RETIRED points to downstream sensitivity; is the sum carried by a few heads?

# Runs
- E-0186-r66 (done, launched 2026-12-22T20:48:30): addendum C qwen9 RTN 8 bit histories 9-12, accumulated read error
  log: experiments/E-0186/runs/r66/log.txt
  cmd: bash experiments/E-0186/code/sjob186c.sh pilotC_qwen9_b8 L40S 'arms --model qwen9 --hist /work/out/hist_mt_qwen9.jsonl --out /work/out/pilotC_qwen9_b8.jsonl --bits 8 --idx 9,10,11,12 --prefix_bits 0 --frac_match --accum'
- E-0186-r67 (done, launched 2026-12-22T20:53:13): addendum C qwen9 hx 3 bit histories 9-12, accumulated read error
  log: experiments/E-0186/runs/r67/log.txt
  cmd: bash experiments/E-0186/code/sjob186c.sh pilotC_qwen9_hx_b3 L40S 'arms --model qwen9 --hist /work/out/hist_mt_qwen9.jsonl --out /work/out/pilotC_qwen9_hx_b3.jsonl --bits 3 --idx 9,10,11,12 --prefix_bits 0 --codec hx --frac_match --accum'
