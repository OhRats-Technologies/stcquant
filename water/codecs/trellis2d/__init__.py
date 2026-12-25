"""Water's trellis codec: a weight matrix becomes a path through a small table of value pairs.

encode.py    codebooks, the encoder and the packers; runs without a GPU
kernels.py   the compiled kernels, their launcher and scratch memory
ops.py       norms, activations and splits that run in one kernel
linear.py    a packed matrix as a linear layer
experts.py   packed experts
load.py      reads a pack into a model
"""
