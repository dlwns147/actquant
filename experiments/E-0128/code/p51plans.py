"""E-0128 p51 stage C setup (container, cwd E-0128; after mkp51 -> p51/plans_h and conv_p12 -> p51/conv): p51/addr (runs.json) + p12/accjobs.txt lines P51AH82s (J, K3), P51AHJ82s (M), seeds 6-9. usage: python3 code/p51plans.py"""
import json, os, shutil
X = '/SSD/actquant_rloop/E-0128'; os.makedirs('p51/addr', exist_ok=True); c = json.load(open('p51/plans_h/check51.json')); lines = []; R = {}
sb1 = c['AH82s']['state_bytes']; sb2 = c['AHJ82s']['state_bytes']
lines.append(f"P51AH82s|J|K3 AH82s {X}/p51/conv/plan_AH82s.pt {sb1} -|6,7,8,9")
lines.append(f"P51AHJ82s|M|{X}/p51/plans_h/kv_AHJ82s.json AHJ82s {X}/p51/conv/plan_AHJ82s.pt {sb2}|6,7,8,9")
open('p12/accjobs.txt', 'a').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
