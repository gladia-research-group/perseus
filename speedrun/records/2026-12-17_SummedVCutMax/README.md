# SummedVCutMax — Decode-8

On the same GPU, the two changes together took **0.9041 s/token vs 0.9381 for record 8**
(1.038×, paired p = 3.2e-6) on public development prompts. The first change avoids producing
32 separate values when attention only needs their sum. The second removes one round of
CutMax. It trades some winner concentration for two fewer refreshes per token. These are
development measurements, **not** official times.

## Changes against record 8

**One value cache.** In the one-group periodic attention path, `complex_softmax_v` sums
the value buckets before multiplying by the probabilities. For a push of value `v` with
public pair masks `M_i`, the required increment to that sum is
`sum_i (v * M_i) = v * sum_i M_i`, up to encoding and arithmetic rounding. The selectors
cover disjoint slots. Build the summed plaintext mask and maintain just the sum in bucket 0.
This replaces 32 mask products per layer per push with one, and eliminates 31 additions
when reading the cache. The key cache does not change.

- [attention.py](../../../python/perseus/impl/attention.py) implements the push, the read
  and the corresponding per-step masks. A summed cache cannot be consumed by the
  general multi-group path. [CPU tests](../../../python/tests/test_v_sum_cpu.py) compare
  both representations at 1, 2, 7 and 16 keys, with and without KV lanes.
- [server.py](../../server.py) enables `IMPL_V_SUM=1` for Decode-8 only. The
  [V-only plan](../../../bootstrap_placements/gpt2_decode_python_n32sp_kc16r_gnabd7_z5_vsum/PLAN_CMD.txt)
  maps record 8's decisions onto the smaller graph. No placement or hint was lost;
  the first 12 blocks each have 93 fewer nodes. The V-only plan retains 87 refreshes per token.

**Four CutMax rounds.** Remove the fourth power-3 round, changing the schedule from
`[9, 3, 3, 3, 7]` to `[9, 3, 3, 7]`. Keep the retained rounds' constants and refit the
final sum normalizer on the 275 calibration windows from
`graphs/gpt2_decode_python_n32_cm/cutmax_rows.json`. Widen the lower end of the measured
sum band by a factor of four and use a 1e-3 tolerance for the inverse square root rather
than 1e-5. This takes nine Newton steps instead of eight. The [served plan](../../../bootstrap_placements/gpt2_decode_python_n32sp_kc16r_gnabd7_z5_vsum_cm4/PLAN_CMD.txt)
reuses stages 0–12 of the V-only plan. Stage 13 was recaptured and replanned at the
same stage-12 exit: four placed and five deliberate refreshes, down from eleven total.
The full plan uses 85 refreshes per token. See the [configuration](../../../python/perseus/configs/model/approximation/gpt2_base_n32_kc16r_cmfl_lhs2_mflp_gn_ab_cm4/configs.json).

## Ablation

Each row is a separate six-pair comparison. A and B use the same GPU within a row.
The two incremental ratios should not be multiplied to estimate the combined result.

| Change (A → B) | Track | A, s/token | B, s/token | B speedup | Paired p | B mean KL | B argmax agreement |
|---|---|---:|---:|---:|---:|---:|---:|
| [Record 8 → summed V](dev_logs/vsum/) | Decode-8 | 0.9379 | 0.9249 | 1.014× | 4.6e-4 | 2.45e-5 | 100% |
| [Summed V → summed V + four rounds](dev_logs/cutmax/) | Decode-8 | 0.9215 | 0.9042 | 1.019× | 9.4e-6 | 2.41e-5 | 97.9% |
| [Record 8 → both changes](dev_logs/combined/) | Decode-8 | 0.9381 | 0.9041 | 1.038× | 3.2e-6 | 2.30e-5 | 98.3% |

## Dev result

NVIDIA RTX PRO 6000 Blackwell Server Edition, Xeon 6960P host, CUDA 13.2. The comparison
in [submission.json](submission.json) is the third row, not a comparison with a published
hidden-test time. Record 8 is the server at `ee3e0a47`. The V-only code and plan are at
`7ef283e9`, and the combined code and plan at `68d6be96`. The rental used local builds
from the corresponding patches. Both arms used the same pinned `perseus-spchain` client
(`ea62bcc3`) and weights within each comparison.

Order: AB BA BA AB AB BA. Pair i (starting at zero) uses five public dev prompts at offset
5i for both arms. The 30 scored requests per arm are the same prompts across comparisons.
To rescore from the repository root, substitute `vsum` or `cutmax` for `combined` for the other rows:

```bash
d=speedrun/records/2026-12-17_SummedVCutMax/dev_logs/combined
python3 speedrun/harness/score.py --track decode --entry "$d"/B/*/run.json --record "$d"/A/*/run.json
```

## Disclosures

- **No official sandbox or hidden prompts.** These runs used a rented container and an
  out-of-tree copy of the runner from `e805f8d6`. As in record 8's development setup,
  a [stand-in](dev_logs/runner/sandbox.sh.txt) replaced the sandbox. It pinned CPUs to
  the GPU's NUMA node but not memory, with no systemd isolation, seccomp or resource caps.
  [The runner's stop function](dev_logs/runner/run.py.diff.txt) terminated the process
  directly. The protocol, clock, prompts, quality checks and scorer were unchanged.
  The raw logs contain the string `"None"` for the harness revision. The maintainers'
  isolated runs decide the result.
- Both arms had the same optional block-timing and output-level instrumentation in
  development. Per-block synchronization and output trimming were **off** for the scored
  runs. Neither hook is in the submitted implementation. An interrupted incremental
  comparison produced no scored pair; the entire six-pair comparison was restarted.
- **Accuracy tradeoff.** In the direct four-round vs five-round comparison on summed V,
  top-token agreement with each run's decrypted logits fell from 100% to 97.9%.
  The largest request-mean KL in the combined vs record comparison was 5.68e-5.
  The dev prompts were used for evaluation, not fitting.
- On a separate plaintext check of 24,000 GPT-2 logit rows (1,500 C4 validation windows
  of 16 tokens), both schedules picked the same winner as the logits. The fifth percentile
  of the winning component fell from 0.761 to 0.551. Among the 10,674 rows with a top-two
  logit gap of at least 0.75, ten four-round outputs missed the 0.97 winner-mass target
  vs none for five rounds. Six rows also fell below the inherited last-round normalizer's
  fitted band. These are not encrypted accuracy results. Decode-8 takes supplied tokens;
  a model feeding the full approximate winner vector back into its embeddings may behave
  differently. The fit is for GPT-2 small and this decode length.
- No new untimed input-dependent work or work shifted into the unscored positions.
  The summed mask depends only on layout and position. No change to the weights, key
  distributions, CKKS parameters, client, ciphertext format or Prefill-128 entry.
  The CKKS declaration is record 8's, including its bound across both chains.
- AI assistance was used for research, implementation, testing and writing. Most changed
  lines are generated plan, configuration or log data; the assistance share in the metadata
  conservatively counts these too.
