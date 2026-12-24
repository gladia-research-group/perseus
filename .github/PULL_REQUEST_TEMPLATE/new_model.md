# New model: <name>

**Model**: Hugging Face name and revision
**Task and size**: e.g. next token, 512-token context
**Closest model in Perseus**: and what differs (activation, norms, residuals, ...)

## Receipt

The output of `perseus run <model> --inputs 4`, unedited, with its seed, GPU and commit. We rerun it with a seed of
our own before merging.

```
paste here
```

## Speed

| | this model | closest model in Perseus |
|---|---|---|
| seconds | | |
| bootstraps | | |

If it is slower than its size explains, say where the time goes.

## Changes to shared code

Files outside the model's own description, fits and plans, and why each change is needed. "None" is the best answer.

## Checklist

- [ ] The original weights, unmodified
- [ ] `perseus verify <model>` says ready on a clean checkout
- [ ] The receipt passes, every key at 128 bits or more
- [ ] Models already in Perseus compile to the same programs, or their new timings are above
- [ ] The CPU tests pass (`python -m pytest`)
