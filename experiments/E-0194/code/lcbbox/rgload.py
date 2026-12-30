"""rgload.py: reasoning_gym 0.1.25 with the packages none of our families use stubbed (cellpylib, pycosat, matplotlib)"""
import sys;from unittest.mock import MagicMock
for m in('cellpylib','pycosat','matplotlib','matplotlib.pyplot','arckit','arckit.data','magiccube','magiccube.cube','magiccube.cube_base','magiccube.solver','magiccube.solver.basic','magiccube.solver.basic.basic_solver'): sys.modules[m]=MagicMock()
import reasoning_gym as rg
