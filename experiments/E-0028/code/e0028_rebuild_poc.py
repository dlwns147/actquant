"""Rebuild the engine's poc.md and figures/prediction-*.svg from the current results (engine function rloop.viz.build)."""
import sys; sys.path.insert(0, '/home1/leesangjun/SJ/actquant/rloop')
from rloop import viz
print(viz.build('E-0028'))
