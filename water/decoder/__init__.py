"""The shared decoder: a model as a list of layers, each a mixer and a feed-forward part around one residual.

layout.py       reads a transformers model as such a list; a family is a row of names
parts.py        what every layer uses: tokens of one pass, scratch memory, projections, gated MLPs
attention.py    grouped-query attention, full or windowed
caches.py       where attention keeps its keys and values: rows, rings, packed blocks, one slot per request
recurrent.py    gated delta and short convolution, whose state cannot be cut back
kernels.py      the launches of kernels/decoder.cu
decoder.py      runs the layers over prompts, single steps and drafted blocks
"""
