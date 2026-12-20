cd /SSD/actquant_rloop/E-0181
ENGDIR=eng_orig E171_OPT=0 OUTN=prof_before bash code/stages/prof.sh > /dev/null 2>&1
ENGDIR=eng E171_OPT=1 OUTN=prof_after bash code/stages/prof.sh > /dev/null 2>&1
E171_PT=1 ENGDIR=eng_pt E171_OPT=1 OUTN=prof_pt bash code/stages/prof.sh > /dev/null 2>&1
