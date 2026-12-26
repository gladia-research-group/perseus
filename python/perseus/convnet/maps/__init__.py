"""Convolutions as plaintext diagonals times rotations, one module a way of placing the channels:

- `gapped`: a channel a block of slots, a strided conv leaves gaps;
- `geometry`, `multiplexed`: the gaps filled with channels, every ciphertext full;
- `copies`: one ciphertext holding copies of its channels, which share the products of a conv;
- `pairs`: two real ciphertexts as one complex one;
- `batch`: the images of a batch side by side;
- `linear`, `stream`: the engine under all but the first, and its plaintexts streamed from the host."""
