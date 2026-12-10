"""Known-answer contrast: finalize84's paired() on constructed arms: x correct on units 0-69 of 100, y on 0-49 -> diff +0.20, 20 arm-only, 0 ref-only."""
import json, sys
sys.path.insert(0, "code")
from finalize84_lib import paired
x = {str(i): int(i < 70) for i in range(100)}; y = {str(i): int(i < 50) for i in range(100)}
p = paired(x, y); print(json.dumps(p))
assert abs(p["diff"] - 0.20) < 1e-12 and p["arm_only"] == 20 and p["ref_only"] == 0 and p["ci95"][0] > 0
