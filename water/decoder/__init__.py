"""The shared decoder: a model as a list of layers, each a mixer and a feed-forward part around one residual.

Every model
  layout.py           reads a transformers model as such a list; a family is a row of names
  decoder.py          runs the layers over prompts, single steps and drafted blocks
  parts.py            tokens of one pass, scratch memory, projections, gated MLPs, work on a second stream
  residual.py         the order of norms, mixer and feed-forward part around the residual
  block.py            a step, or the check of a drafted block, captured as a CUDA graph
  caches.py           where attention keeps its keys and values: rows, rings, packed blocks, one slot per request
  kernels.py          the launches of kernels/decoder.cu

Mixers
  attention.py        grouped-query attention, full, windowed or over the rows that an index chose
  sparse.py, weighted_index.py    the two indexes: by groups of rows (Qwen4), by weighted heads (NemoChonk)
  recurrent.py        gated delta and short convolution, whose state cannot be cut back
  householder.py      the recurrence of NemoChonk

Feed-forward and residual parts of some families
  experts.py, latent_experts.py    experts at the model's width (Qwen4) and at a smaller one (NemoChonk)
  stream_kernels.py, memory.py     the residual streams and the n-gram tables of Qwen4
  wide.py             the three-part residual of NemoChonk
  head.py             an int8 output matrix
"""
