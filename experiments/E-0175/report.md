# E-0175: published rounding baselines at HX1017 widths (2609.39185 Weyl dither as published; plain stochastic rounding)

status: done (12-20 16:00). Weyl (2609.39185) and plain SR at HX1017 widths do not beat quad: MATH 66.56 / 67.37 vs quad 77.80 (Weyl-quad -11.24 [-13.44,-8.98], SR-quad -10.43 [-12.74,-8.23]); both at nearest level (66.24). Zebra 80.86 / 79.12 vs quad 85.90. Published rounding controls stay below quad; quad remains the strongest rounding control. Replay state error of SR (~3.3x nearest) and Weyl (~2.8x) shows the SR-q defect, yet generation was not hurt: replay error does not predict accuracy here. See results/probes/p5.md.

p2 (08:58 KST): not run — gs15 GPU 6 was busy (about 80 GB in use, live process), so I did not launch; see results/probes/p2.md. status: prepared.
p3: GPU 6 still busy; started waiting launcher chain175.sh 6 (aqrl_main, 00:03 container clock). Nothing scored yet; see results/probes/p3.md.
p4: qual.sh/p1all.sh paths fixed and pushed; GPU 0 re-claimed by E-0171 (nsys), so not launched; see results/probes/p2.md.
p5 (12-20): all 12 rows scored, lock hash matches; analysis in results/probes/p5.md, data results/p3. No GPU used.
