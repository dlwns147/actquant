# groups A/B (heads, decay at a=0: g=-exp(A_log)*softplus(dt_bias); gamma=exp(g))
A: group 86, GDN idx 21 (model layer 28), heads [3, 31, 14, 9, 7, 17, 8, 26]
  head 3: A_log -2.69 dt_bias -0.84 g -0.024 gamma 0.976
  head 31: A_log -1.93 dt_bias +0.99 g -0.190 gamma 0.827
  head 14: A_log -2.47 dt_bias +0.24 g -0.069 gamma 0.933
  head 9: A_log -1.02 dt_bias -2.27 g -0.035 gamma 0.965
  head 7: A_log -2.11 dt_bias -0.10 g -0.078 gamma 0.925
  head 17: A_log -1.53 dt_bias +2.72 g -0.603 gamma 0.547
  head 8: A_log -2.03 dt_bias +2.56 g -0.346 gamma 0.708
  head 26: A_log -0.48 dt_bias +0.91 g -0.772 gamma 0.462
  group mean gamma 0.793; layer median gamma 0.924
B: group 94, GDN idx 23 (model layer 30), heads [23, 2, 7, 13, 28, 29, 6, 30]
  head 23: A_log -2.25 dt_bias -2.66 g -0.007 gamma 0.993
  head 2: A_log -2.03 dt_bias -0.64 g -0.056 gamma 0.946
  head 7: A_log -2.70 dt_bias +2.58 g -0.178 gamma 0.837
  head 13: A_log -2.22 dt_bias -2.31 g -0.010 gamma 0.990
  head 28: A_log -1.51 dt_bias +0.75 g -0.251 gamma 0.778
  head 29: A_log -1.68 dt_bias -0.01 g -0.128 gamma 0.880
  head 6: A_log -2.48 dt_bias +0.31 g -0.072 gamma 0.931
  head 30: A_log -2.08 dt_bias +0.29 g -0.106 gamma 0.899
  group mean gamma 0.907; layer median gamma 0.971
widths A: DG82 2, WS1 4, DW82 2, G_math 2, J_wiki 2, G_wiki 2
widths B: DG82 4, WS1 2, DW82 4, G_math 2, J_wiki 4, G_wiki 4