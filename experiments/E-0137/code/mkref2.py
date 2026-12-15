"""e137_ref2.json = the two reference items (ids below, from E-0128 p12's fresh120_p12.json) written unchanged. usage (gs15, cwd E-0132): python3 mkref2.py"""
import json
ids = ['mathtrain|algebra|1168', 'mathtrain|algebra|770']
src = {x['id']: x for x in json.load(open('items/fresh120_p12.json'))}
json.dump([src[i] for i in ids], open('items/e137_ref2.json', 'w')); print('ok', [src[i]['id'] for i in ids])
