3796 samples (main thread, 5 ms)
-- inclusive
100.0 % sched98t.py:run
100.0 % run98u.py:main
100.0 % run98u.py:<module>
100.0 % <frozen runpy>:_run_code
100.0 % <frozen runpy>:_run_module_code
100.0 % <frozen runpy>:run_path
100.0 % run126.py:<module>
100.0 % prof126.py:<module>
 83.2 % _contextlib.py:decorate_context
 83.2 % engine98t.py:_step_t
 82.1 % pack126.py:_pack_rows
 81.1 % pack126.py:_flush
 73.0 % pack126.py:_put_batch
 39.5 % engine93hq.py:qpack
 35.3 % engine93hq.py:quant_pack3
 16.1 % engine93hq.py:pack3
 15.5 % engine98t.py:__call__
  3.9 % packed80.py[pack]:quant_pack
  1.9 % pack126.py:_dst
  0.8 % engine98i.py:_graph_step
  0.7 % _tensor.py:__floordiv__
  0.7 % _tensor.py:wrapped
  0.7 % graphs.py:replay
  0.3 % packed80.py[pack]:_sh
-- leaf line
 13.8 % pack126.py:57 _put_batch
  8.9 % engine93hq.py:57 quant_pack3
  8.6 % engine98t.py:211 __call__
  7.5 % engine93hq.py:36 pack3
  7.2 % pack126.py:53 _put_batch
  5.6 % pack126.py:67 _flush
  5.5 % engine93hq.py:54 quant_pack3
  4.8 % engine93hq.py:39 pack3
  3.4 % engine98t.py:216 __call__
  3.3 % pack126.py:56 _put_batch
  2.6 % pack126.py:52 _put_batch
  2.6 % pack126.py:43 _put_batch
  2.6 % engine98t.py:204 __call__
  2.3 % engine93hq.py:56 quant_pack3
  1.9 % engine93hq.py:38 pack3
  1.5 % pack126.py:66 _flush
  1.4 % pack126.py:34 _dst
  1.3 % packed80.py[pack]:26 quant_pack
  1.3 % engine93hq.py:55 quant_pack3
  1.3 % engine93hq.py:58 quant_pack3
  1.2 % pack126.py:49 _put_batch
  1.1 % engine93hq.py:40 pack3
  1.0 % pack126.py:81 _pack_rows
  1.0 % packed80.py[pack]:24 quant_pack
  0.7 % _tensor.py:1161 __floordiv__
  0.7 % engine93hq.py:37 pack3
  0.7 % sched98t.py:44 run
  0.7 % graphs.py:139 replay
  0.5 % packed80.py[pack]:23 quant_pack
  0.5 % pack126.py:64 _flush
