"""joint179.py (step 179, arm kind joint / KV only / state last): joint164.py's driver (state heads and KV heads one by one by meta.tab; plan U8 + U8a > A2 + A2, extra loss A2F) with the exact window of win179.py. Text = joint164.text() through win179.adapt(); nothing is edited.
Runs through refill179.py --driver joint179 (rows <= slots too). Spec as joint164.py's; M and the tokens of a table are for the new ledger (mk179.py fit). Entries at n = prompt length, or n % 128 = 0"""
def text(): import joint164,win179;s,F=joint164.text();return win179.adapt(s,True),F
