"""fp32 subset of the Stage A prefixes (rule: every 5th prefix of prep117.json, indices 0, 5, ..., 95 = 20). usage: python subset117.py in out"""
import json, sys
J = json.load(open(sys.argv[1])); J['prefixes'] = J['prefixes'][0::5]; J['rule'] += ' fp32 subset: every 5th prefix (indices 0,5,...,95) = 20.'
json.dump(J, open(sys.argv[2], 'w'), indent=0); print(len(J['prefixes']))
