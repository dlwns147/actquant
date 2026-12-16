groups with different width: 24 (heads 192); DG82 − DW82 width: mean +0.00; DG wider in 12, DW wider in 12

### absmax: median over traces of the per-head value; growth = ratio pos / 1K
- pos 1024: all-head mean 0.5301, median 0.2867, p99 4.919; ratio to 1K: mean 1.000, median 1.000, p99 1.000
- pos 4096: all-head mean 0.5565, median 0.2949, p99 5.084; ratio to 1K: mean 1.022, median 1.007, p99 1.556
- pos 8192: all-head mean 0.5576, median 0.2873, p99 5.263; ratio to 1K: mean 1.020, median 1.004, p99 1.570
- pos 12288: all-head mean 0.5639, median 0.2846, p99 5.161; ratio to 1K: mean 1.020, median 1.005, p99 1.544
  pos 4096: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = -0.24 (p 0.26); spearman(log level, width diff) = -0.42 (p 0.04); mean log-growth DG-wider groups -0.022 (n 12) vs DW-wider +0.014 (n 12)
  pos 4096: all 96 groups spearman(growth, DG width) -0.25, (growth, DW width) -0.20
  pos 8192: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = +0.01 (p 0.96); spearman(log level, width diff) = -0.41 (p 0.05); mean log-growth DG-wider groups -0.017 (n 12) vs DW-wider +0.004 (n 12)
  pos 8192: all 96 groups spearman(growth, DG width) -0.39, (growth, DW width) -0.38
  pos 12288: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = +0.45 (p 0.03); spearman(log level, width diff) = -0.39 (p 0.06); mean log-growth DG-wider groups +0.034 (n 12) vs DW-wider +0.007 (n 12)
  pos 12288: all 96 groups spearman(growth, DG width) -0.04, (growth, DW width) -0.10

### rms: median over traces of the per-head value; growth = ratio pos / 1K
- pos 1024: all-head mean 0.01155, median 0.006559, p99 0.08042; ratio to 1K: mean 1.000, median 1.000, p99 1.000
- pos 4096: all-head mean 0.01196, median 0.006454, p99 0.08749; ratio to 1K: mean 1.003, median 1.000, p99 1.362
- pos 8192: all-head mean 0.01193, median 0.006247, p99 0.08874; ratio to 1K: mean 1.002, median 0.988, p99 1.464
- pos 12288: all-head mean 0.01217, median 0.00648, p99 0.08837; ratio to 1K: mean 1.021, median 1.002, p99 1.451
  pos 4096: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = -0.17 (p 0.43); spearman(log level, width diff) = -0.53 (p 0.01); mean log-growth DG-wider groups -0.014 (n 12) vs DW-wider +0.000 (n 12)
  pos 4096: all 96 groups spearman(growth, DG width) -0.06, (growth, DW width) -0.03
  pos 8192: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = +0.06 (p 0.78); spearman(log level, width diff) = -0.53 (p 0.01); mean log-growth DG-wider groups -0.020 (n 12) vs DW-wider -0.023 (n 12)
  pos 8192: all 96 groups spearman(growth, DG width) -0.26, (growth, DW width) -0.26
  pos 12288: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = +0.41 (p 0.05); spearman(log level, width diff) = -0.54 (p 0.01); mean log-growth DG-wider groups +0.034 (n 12) vs DW-wider +0.002 (n 12)
  pos 12288: all 96 groups spearman(growth, DG width) -0.10, (growth, DW width) -0.16

### rowmax: median over traces of the per-head value; growth = ratio pos / 1K
- pos 1024: all-head mean 0.6217, median 0.3491, p99 4.946; ratio to 1K: mean 1.000, median 1.000, p99 1.000
- pos 4096: all-head mean 0.6503, median 0.3547, p99 5.109; ratio to 1K: mean 1.015, median 1.005, p99 1.463
- pos 8192: all-head mean 0.6495, median 0.3444, p99 5.281; ratio to 1K: mean 1.013, median 1.000, p99 1.474
- pos 12288: all-head mean 0.6573, median 0.3475, p99 5.179; ratio to 1K: mean 1.016, median 1.003, p99 1.487
  pos 4096: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = -0.20 (p 0.34); spearman(log level, width diff) = -0.41 (p 0.05); mean log-growth DG-wider groups -0.004 (n 12) vs DW-wider +0.010 (n 12)
  pos 4096: all 96 groups spearman(growth, DG width) -0.26, (growth, DW width) -0.22
  pos 8192: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = +0.10 (p 0.65); spearman(log level, width diff) = -0.43 (p 0.03); mean log-growth DG-wider groups -0.003 (n 12) vs DW-wider -0.005 (n 12)
  pos 8192: all 96 groups spearman(growth, DG width) -0.37, (growth, DW width) -0.38
  pos 12288: over 24 differing groups, spearman(log-growth vs 1K, DG−DW width) = +0.40 (p 0.05); spearman(log level, width diff) = -0.39 (p 0.06); mean log-growth DG-wider groups +0.029 (n 12) vs DW-wider +0.003 (n 12)
  pos 12288: all 96 groups spearman(growth, DG width) -0.10, (growth, DW width) -0.16