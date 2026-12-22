"""Numba port of the NFDRS4 C++ library (https://github.com/firelab/NFDRS4; see README.md).

dead.py    Nelson dead fuel moisture stick (deadfuelmoisture.cpp)
live.py    GSI live fuel moisture (livefuelmoisture.cpp)
driver.py  NFDRS4::Update over many cells, state, units, parameters (nfdrs4.cpp)

Comments cite the C++ source lines each block reproduces.
"""
