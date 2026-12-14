3878 samples (main thread, 5 ms)
-- inclusive
100.0 % sched98t.py:run
100.0 % run98u.py:main
100.0 % run98u.py:<module>
100.0 % <frozen runpy>:_run_code
100.0 % <frozen runpy>:_run_module_code
100.0 % <frozen runpy>:run_path
100.0 % run126.py:<module>
100.0 % prof126.py:<module>
 78.9 % engine98t.py:_step_t
 78.9 % _contextlib.py:decorate_context
 77.2 % pack126.py:_pack_rows
 76.1 % pack126.py:_flush
 19.6 % engine98t.py:__call__
  7.5 % pack126.py:_put_batch
  3.0 % engine93hq.py:qpack
  2.9 % packed80.py[pack]:quant_pack
  1.0 % engine98i.py:_graph_step
  0.8 % graphs.py:replay
  0.3 % pack126.py:_dst
  0.3 % _tensor.py:__floordiv__
  0.3 % _tensor.py:wrapped
  0.2 % packed80.py[pack]:_sh
  0.0 % run98u.py:<lambda>
-- leaf line
 67.7 % pack126.py:64 _flush
 11.7 % engine98t.py:211 __call__
  3.9 % engine98t.py:216 __call__
  3.0 % engine98t.py:204 __call__
  1.4 % pack126.py:53 _put_batch
  1.1 % pack126.py:80 _pack_rows
  0.9 % pack126.py:57 _put_batch
  0.9 % packed80.py[pack]:24 quant_pack
  0.8 % sched98t.py:44 run
  0.8 % graphs.py:139 replay
  0.8 % packed80.py[pack]:26 quant_pack
  0.6 % engine98t.py:234 _step_t
  0.5 % pack126.py:56 _put_batch
  0.5 % pack126.py:65 _flush
  0.5 % pack126.py:66 _flush
  0.5 % packed80.py[pack]:22 quant_pack
  0.4 % pack126.py:49 _put_batch
  0.4 % packed80.py[pack]:23 quant_pack
  0.4 % sched98t.py:43 run
  0.4 % pack126.py:52 _put_batch
  0.3 % sched98t.py:46 run
  0.3 % pack126.py:43 _put_batch
  0.3 % _tensor.py:1161 __floordiv__
  0.2 % engine98t.py:210 __call__
  0.2 % packed80.py[pack]:21 quant_pack
  0.2 % pack126.py:34 _dst
  0.2 % engine98t.py:205 __call__
  0.2 % engine98i.py:335 _graph_step
  0.2 % packed80.py[pack]:16 _sh
  0.1 % engine98t.py:214 __call__
