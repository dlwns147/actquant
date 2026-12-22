"""E-0188 step 2 item 3: the stage-1 driver br188 with hook188b (bounded-state QERA replay). Nothing else changes (br188.main uses
HK8.Hook / HK8.install; this module points HK8 at hook188b, whose Hook subclasses hook188.Hook).
usage: br188b.py --spec specs/b188.json --out out/b188.jsonl --no-graph   (env as br188; E93_MF = rows)"""
import br188, hook188b
br188.HK8 = hook188b
if __name__ == '__main__': br188.main()
