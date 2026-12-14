3868 samples (main thread, 5 ms)
-- inclusive
100.0 % sched98t.py:run
100.0 % run98u.py:main
100.0 % run98u.py:<module>
100.0 % <frozen runpy>:_run_code
100.0 % <frozen runpy>:_run_module_code
100.0 % <frozen runpy>:run_path
100.0 % run126.py:<module>
100.0 % prof126.py:<module>
 86.1 % engine98t.py:__call__
 11.8 % engine98t.py:_step_t
 11.8 % _contextlib.py:decorate_context
  9.9 % pack126.py:_pack_rows
  8.8 % pack126.py:_flush
  7.8 % pack126.py:_put_batch
  3.5 % engine93hq.py:qpack
  3.4 % packed80.py[pack]:quant_pack
  0.9 % engine98i.py:_graph_step
  0.9 % graphs.py:replay
  0.5 % pack126.py:_dst
  0.2 % packed80.py[pack]:_sh
  0.2 % _tensor.py:__floordiv__
  0.2 % _tensor.py:wrapped
-- leaf line
 77.4 % engine98t.py:211 __call__
  4.0 % engine98t.py:204 __call__
  4.0 % engine98t.py:216 __call__
  1.2 % packed80.py[pack]:26 quant_pack
  1.1 % sched98t.py:44 run
  1.1 % pack126.py:81 _pack_rows
  1.1 % pack126.py:53 _put_batch
  0.9 % pack126.py:57 _put_batch
  0.9 % pack126.py:56 _put_batch
  0.9 % graphs.py:139 replay
  0.7 % packed80.py[pack]:23 quant_pack
  0.7 % sched98t.py:43 run
  0.7 % engine98t.py:234 _step_t
  0.5 % packed80.py[pack]:24 quant_pack
  0.5 % packed80.py[pack]:22 quant_pack
  0.4 % pack126.py:64 _flush
  0.3 % packed80.py[pack]:21 quant_pack
  0.3 % pack126.py:52 _put_batch
  0.3 % pack126.py:67 _flush
  0.3 % pack126.py:34 _dst
  0.3 % pack126.py:66 _flush
  0.3 % engine98t.py:230 _step_t
  0.3 % pack126.py:35 _dst
  0.3 % pack126.py:43 _put_batch
  0.3 % sched98t.py:46 run
  0.2 % packed80.py[pack]:16 _sh
  0.2 % _tensor.py:1161 __floordiv__
  0.1 % engine98t.py:214 __call__
  0.1 % pack126.py:49 _put_batch
  0.1 % engine98t.py:212 __call__
