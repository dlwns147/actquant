"""plans143.py: the nine plans of step 143: plan file, constants, law, bytes, recorded accuracy (natural, right by 8,192, 634 development items), KV rule of that run, specs of that run, where the number stands. mk143.py checks plan and constants against those specs (or the run script, for runs older than the 'cmp' field)"""
P={
 'exact':dict(plan='HX1017',cmp='HX1017_u2',lin=None,acc=77.0,seeds=1,kv='3 bit',specs=None,src='EE, E-0187/results/pu_EE_{math,zebra}.jsonl; D/E-0194/len91.txt; log 12-25 20:43 (r1079)'),
 'HX':dict(plan='HX1017',cmp='HX1017_u2',lin=None,acc=81.8,seeds=2,kv='3 bit',specs='bHC',script='run194be7.sh',case='HC)',src='HC + HC2 (80.9 on seed 1), steps 80, 85; log 12-25 14:51 (r1009). Same plan and constants, KV lowered when full (KB): 80.1; plan with P103 constants (KC): 81.9'),
 'law':dict(plan='HX1017',cmp='HX1017_u2',lin='H0c',acc=84.4,seeds=1,kv='3 bit',specs='bH0c',script='run194b91.sh',case='*H0c*)',src='H0c, step 91; D/E-0194/len91.txt; log 12-25 21:53 (r1093)'),
 'A2u':dict(plan='A2',cmp='A2',lin=None,acc=72.6,seeds=2,kv='3 bit',specs='bA2u',script='run194be7.sh',case='A2u)',src='A2u + A2u2, step 80; log 12-25 14:51 (r1009)'),
 'E32':dict(plan='E32',cmp='P124_E32',lin=None,acc=71.0,seeds=1,kv='lowered when full',specs='bd13EA',src='EA, step 132; log 12-26 21:25 (r1430 to r1452)'),
 'I7':dict(plan='I7',cmp='P110_I7',lin=None,acc=69.6,seeds=1,kv='lowered when full',specs='bd9KI',src='KI, step 112; log 12-26 11:52 (r1281), 21:25'),
 'W32':dict(plan='W32',cmp='P124_W32',lin=None,acc=67.7,seeds=1,kv='lowered when full',specs='bd13GW',src='GW, step 134; log 12-26 22:56 (r1502)'),
 'DB7':dict(plan='DB7',cmp='P103_DB7',lin=None,acc=65.3,seeds=1,kv='lowered when full',specs='bd13EC',src='EC, step 132; log 12-26 21:25. Same plan with its fitted constants DB7_u2, KV 3 bit (DB7v): 66.2'),
 'D32e':dict(plan='D32e',cmp='P124_D32e',lin=None,acc=56.3,seeds=1,kv='lowered when full',specs='bd13EB',src='EB, step 132; log 12-26 21:25'),
}
FILE=dict(HX1017='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',A2='E-0194/A2.pt',I7='E-0194/I7.pt',E32='E-0194/E32.pt',W32='E-0194/W32.pt',D32e='E-0194/D32e.pt')
