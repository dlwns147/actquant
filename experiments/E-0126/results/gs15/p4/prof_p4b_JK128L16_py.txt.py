3603 samples (main thread, 5 ms)
-- inclusive
100.0 % sched98t.py:run
100.0 % run98u.py:main
100.0 % run98u.py:<module>
100.0 % <frozen runpy>:_run_code
100.0 % <frozen runpy>:_run_module_code
100.0 % <frozen runpy>:run_path
100.0 % run126.py:<module>
100.0 % prof126.py:<module>
 82.5 % engine98t.py:_step_t
 82.5 % _contextlib.py:decorate_context
 81.2 % pack126.py:_pack_rows
 80.4 % pack126.py:_flush
 28.2 % pack126.py:_put_batch
 16.3 % engine98t.py:__call__
 15.7 % engine93hq.py:qpack
 12.0 % engine93hq.py:quant_pack3
  5.7 % engine93hq.py:pack3
  3.6 % packed80.py[pack]:quant_pack
  1.5 % pack126.py:_dst
  0.7 % engine98i.py:_graph_step
  0.7 % _tensor.py:__floordiv__
  0.7 % _tensor.py:wrapped
  0.6 % graphs.py:replay
  0.4 % packed80.py[pack]:_sh
-- leaf line
 50.8 % pack126.py:64 _flush
 10.4 % engine98t.py:211 __call__
  3.5 % pack126.py:53 _put_batch
  3.0 % engine98t.py:216 __call__
  2.2 % engine98t.py:204 __call__
  2.0 % engine93hq.py:57 quant_pack3
  1.8 % pack126.py:57 _put_batch
  1.6 % pack126.py:56 _put_batch
  1.4 % engine93hq.py:56 quant_pack3
  1.3 % engine93hq.py:58 quant_pack3
  1.2 % engine93hq.py:55 quant_pack3
  1.2 % engine93hq.py:40 pack3
  1.2 % engine93hq.py:36 pack3
  1.2 % engine93hq.py:38 pack3
  1.2 % packed80.py[pack]:26 quant_pack
  1.2 % engine93hq.py:39 pack3
  1.2 % pack126.py:52 _put_batch
  1.1 % pack126.py:49 _put_batch
  1.1 % pack126.py:34 _dst
  1.0 % pack126.py:43 _put_batch
  0.9 % pack126.py:80 _pack_rows
  0.7 % engine93hq.py:37 pack3
  0.7 % packed80.py[pack]:24 quant_pack
  0.7 % _tensor.py:1161 __floordiv__
  0.6 % sched98t.py:44 run
  0.6 % pack126.py:71 _flush
  0.6 % graphs.py:139 replay
  0.5 % packed80.py[pack]:23 quant_pack
  0.5 % pack126.py:66 _flush
  0.5 % sched98t.py:43 run
