"""GPT-2's weights: the export's tensor names are the grammar perseus.transformer.weights reads, so there is nothing to
map. The names stay importable from here: the slot-vector cache's entries pickle their classes under this path."""
from perseus.transformer.weights import (LNF, WPE, WTE, BlockMatrices, BlockWeights, RawStore, block_matrices,  # noqa: F401
                                         block_names, block_weights, feedback_tiles, final_ln_params, lm_head_matrix,
                                         lm_head_tiles, ln_input_shift, load_linear, load_qkv, load_qkv_bias,
                                         load_vector, mlp_order, pad_matrix, pad_vector, token_embedding, vocab_size,
                                         wpe_row)


from perseus.compat import moved  # noqa: E402  (earlier names)

__getattr__ = moved(__name__)
