3401 samples (main thread, 5 ms)
-- inclusive
100.0 % pre126.py:run_bp
100.0 % pre126.py:run
100.0 % run98u.py:main
100.0 % run98u.py:<module>
100.0 % <frozen runpy>:_run_code
100.0 % <frozen runpy>:_run_module_code
100.0 % <frozen runpy>:run_path
100.0 % run126.py:<module>
100.0 % prof126.py:<module>
 77.8 % engine98t.py:_step_t
 77.8 % _contextlib.py:decorate_context
 76.6 % pack126.py:_pack_rows
 75.4 % pack126.py:_flush
 66.6 % pack126.py:_put_batch
 36.7 % engine93hq.py:qpack
 32.7 % engine93hq.py:quant_pack3
 20.8 % engine98t.py:__call__
 14.7 % engine93hq.py:pack3
  3.9 % packed80.py[pack]:quant_pack
  1.9 % pack126.py:_dst
  0.9 % _tensor.py:__floordiv__
  0.9 % _tensor.py:wrapped
  0.7 % engine98i.py:_graph_step
  0.6 % graphs.py:replay
  0.3 % packed80.py[pack]:_sh
  0.0 % run98u.py:<lambda>
  0.0 % kvh126.py:set_meta
  0.0 % pre126.py:fin
-- leaf line
 13.1 % pack126.py:57 _put_batch
 10.5 % engine98t.py:204 __call__
  8.2 % engine93hq.py:57 quant_pack3
  6.2 % engine93hq.py:36 pack3
  6.1 % engine98t.py:211 __call__
  5.9 % pack126.py:67 _flush
  5.3 % pack126.py:53 _put_batch
  5.0 % engine93hq.py:54 quant_pack3
  4.1 % engine93hq.py:39 pack3
  3.5 % pack126.py:56 _put_batch
  3.2 % engine98t.py:216 __call__
  2.6 % engine93hq.py:38 pack3
  2.6 % engine93hq.py:56 quant_pack3
  2.5 % pack126.py:43 _put_batch
  2.1 % pack126.py:66 _flush
  1.7 % pack126.py:52 _put_batch
  1.3 % pack126.py:34 _dst
  1.3 % engine93hq.py:58 quant_pack3
  1.2 % pack126.py:81 _pack_rows
  1.2 % engine93hq.py:40 pack3
  1.1 % packed80.py[pack]:26 quant_pack
  1.0 % packed80.py[pack]:24 quant_pack
  0.9 % engine93hq.py:55 quant_pack3
  0.9 % _tensor.py:1161 __floordiv__
  0.8 % pack126.py:49 _put_batch
  0.7 % pre126.py:143 run_bp
  0.6 % graphs.py:139 replay
  0.6 % pack126.py:35 _dst
  0.6 % packed80.py[pack]:23 quant_pack
  0.6 % packed80.py[pack]:22 quant_pack
