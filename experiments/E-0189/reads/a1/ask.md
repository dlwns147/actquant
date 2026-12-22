# Question
At 7 MB, is GGA+PW's loss caused by the 32 forced FP16 heads rather than by the missing 3-bit width? Supported if removing them recovers most of the gap on MATH and Zebra; otherwise the menu or its interaction. Also: why does quad on G7M3 give 36 % finished-but-wrong Zebra answers (read texts)?

# Runs
- E-0189-r2 (done, launched 2026-12-22T21:03:06): main: item chunk 07, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
  log: experiments/E-0189/runs/r2/log.txt
  cmd: bash experiments/E-0189/code/sjobcmd189.sh main_07 'bash code/run189.sh n-G7_07 n-G7M3_07 n-F3_07 n-DPM4_07 n-DB7_07 q-G7M3_07'
- E-0189-r3 (done, launched 2026-12-22T21:04:19): main: item chunk 00, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
  log: experiments/E-0189/runs/r3/log.txt
  cmd: bash experiments/E-0189/code/sjobcmd189.sh main_00 'bash code/run189.sh n-G7_00 n-G7M3_00 n-F3_00 n-DPM4_00 n-DB7_00 q-G7M3_00'
- E-0189-r4 (done, launched 2026-12-22T21:05:54): main: item chunk 01, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
  log: experiments/E-0189/runs/r4/log.txt
  cmd: bash experiments/E-0189/code/sjobcmd189.sh main_01 'bash code/run189.sh n-G7_01 n-G7M3_01 n-F3_01 n-DPM4_01 n-DB7_01 q-G7M3_01'
- E-0189-r5 (done, launched 2026-12-22T21:12:38): main: item chunk 02, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
  log: experiments/E-0189/runs/r5/log.txt
  cmd: bash experiments/E-0189/code/sjobcmd189.sh main_02 'bash code/run189.sh n-G7_02 n-G7M3_02 n-F3_02 n-DPM4_02 n-DB7_02 q-G7M3_02'
- E-0189-r6 (done, launched 2026-12-22T22:24:39): main: item chunk 03, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
  log: experiments/E-0189/runs/r6/log.txt
  cmd: bash experiments/E-0189/code/sjobcmd189.sh main_03 'bash code/run189.sh n-G7_03 n-G7M3_03 n-F3_03 n-DPM4_03 n-DB7_03 q-G7M3_03'
- E-0189-r7 (done, launched 2026-12-22T22:24:39): main: item chunk 04, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
  log: experiments/E-0189/runs/r7/log.txt
  cmd: bash experiments/E-0189/code/sjobcmd189.sh main_04 'bash code/run189.sh n-G7_04 n-G7M3_04 n-F3_04 n-DPM4_04 n-DB7_04 q-G7M3_04'
- E-0189-r8 (done, launched 2026-12-22T22:24:59): main: item chunk 05, six arms (3-bit menu x forced FP16 heads, F3, quad G7M3)
  log: experiments/E-0189/runs/r8/log.txt
  cmd: bash experiments/E-0189/code/sjobcmd189.sh main_05 'bash code/run189.sh n-G7_05 n-G7M3_05 n-F3_05 n-DPM4_05 n-DB7_05 q-G7M3_05'
- E-0189-r10 (done, launched 2026-12-23T00:19:23): main: item chunk 06 again (r9 died of an ECC error on n95), six arms
  log: experiments/E-0189/runs/r10/log.txt
  cmd: env EXCL=n95 bash experiments/E-0189/code/sjobcmd189x.sh main_06 'bash code/run189.sh n-G7_06 n-G7M3_06 n-F3_06 n-DPM4_06 n-DB7_06 q-G7M3_06'
