"""joint300h.py (step 300): joint214.py's arm H (PM-KVQ 4 > 3 > 2 on a fixed GGA + PW state, mean 5 bit) with the state written once in 9 writes (fillr300.py), as joint300n.py. Runs through refill300r.py --driver joint300h"""


def text():
    import joint300n
    return joint300n.text('joint214')
