from setuptools import Extension, setup

setup(ext_modules=[Extension("stcquant._ball_dp", ["stcquant/_ball_dp.cpp"], optional=True)])
