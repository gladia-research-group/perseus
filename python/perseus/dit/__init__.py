"""Blocks of an encrypted diffusion transformer on the CKKS ops: the token grid's layouts (layout, hidden, text_rows), the
attentions (linear_attention, cross_attention), the grid convolution (depthwise), the nonlinear maps and their fits
(nonlinear, softmax, fits), the linears (linear). examples/sana is a model on them, runner/stages.py their planned run."""
