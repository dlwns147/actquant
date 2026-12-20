# E-0175: published rounding baselines at HX1017 widths (2609.39185 Weyl dither as published; plain stochastic rounding)

status: done (12-20 15:2x) — see ## Close.

p2 (08:58 KST): not run — gs15 GPU 6 was busy (about 80 GB in use, live process), so I did not launch; see results/probes/p2.md. status: prepared.
p3: GPU 6 still busy; started waiting launcher chain175.sh 6 (aqrl_main, 00:03 container clock). Nothing scored yet; see results/probes/p3.md.
p4: qual.sh/p1all.sh paths fixed and pushed; GPU 0 re-claimed by E-0171 (nsys), so not launched; see results/probes/p2.md.
p5 (12-20): all 12 rows scored, lock hash matches; analysis in results/probes/p5.md, data results/p3. No GPU used.

## Close
status: done (12-20 15:2x). At HX1017 widths, published Weyl dither (2609.39185) and plain SR vs quad: MATH -11.24 [-13.44, -8.98] / -10.43 [-12.74, -8.23], Zebra -5.04 [-7.05, -3.11] / -6.78 [-8.97, -4.67]; vs nearest MATH +0.32 / +1.13 (n.s.), Zebra Weyl +2.66 [0.37, 4.95]. Plain SR replay error ~3.3x nearest with nearest-level accuracy: replay error alone does not predict accuracy (cause of the gap vs E-0173 iid not isolated). Reading process/readings/E-0175-p5 (astra): winner none; rounding line ends; quad stays the development control. Byte ledgers (6,997,760 / 6,997,856 / 6,998,368 B) to reconcile before S2 scoring.
