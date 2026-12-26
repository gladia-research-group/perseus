"""Convolutional networks (ResNets) encrypted on ``perseus.impl``. One module per concept:

- arch, models/: what a network is (stem, max pool, stages, block type, head), its families and shipped checkpoints;
- weights: the checkpoint as convs with BatchNorm folded in, and the float network;
- activation: the ReLU's approximation (configs.json) encrypted and in float; tfhe: its sign by scheme switching;
- ranges, fit, calibrate: its scales and series from training images; scales: the scale every activation is carried at;
- maps/: the convolutions as plaintext diagonals; layouts/: how a network's maps sit in ciphertexts, one module each;
- network: the forward, the same for every layout;
- driver, keys: its stages recorded and run on the device, with what keys; check: a run against the float network."""
