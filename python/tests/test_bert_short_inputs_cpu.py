"""BERT's softmax on short sentences: with 3 to 8 real tokens the padding rows reach the largest sums, and past the first
reciprocal's range the iteration diverges."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perseus.impl import smcheb  # noqa: E402

CFG = ROOT / "perseus/configs/model/approximation/bert_base_n32_t128/configs.json"
# per block the least and largest ln of the first reciprocal's argument, padding rows included, over 300 SST-2 training
# sentences of 3 to 8 tokens (float64, the config's clip centre and squarings)
SUMS = [(-0.7, 3.85), (-1.93, 3.02), (-0.44, 1.16), (-1.08, 2.35), (-1.2, 3.62), (-0.84, 1.91), (-0.97, 1.38), (-0.55,
        1.89), (-0.81, 2.27), (-0.75, 2.69), (-1.91, 3.79), (-1.79, 2.54)]


def test_short_inputs_stay_in_the_first_reciprocal_range():
    softmax = json.loads(CFG.read_text())["softmax"]
    for b, (least, most) in enumerate(SUMS):
        c = softmax[f"transformer.h.{b}.attn"]
        lo, hi = smcheb.band_from_seed(c["init_alpha"], c["init_beta"])
        assert math.log(lo) < least and most < math.log(hi), b
