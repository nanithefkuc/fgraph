# Frozen fixtures

Captured from the reference stream and pinned as wire-compatibility vectors.
Both peers of a code regenerate a check symbol's edge set from its id, so the
PRNG, the sampling algorithm, and the draw order are wire properties. **A change
that moves a value in these files is a format break for every downstream
consumer, not a refactor.** Changing a pinned stream requires a new or versioned
generator; moving a file is not itself a break.

## Files

| File | Contents |
| --- | --- |
| `splitmix64.txt` | `next_u64` streams: `seed` then 8 outputs, all hex. |
| `below.txt` | `below(bound)` streams: `seed bound` then 12 decimal draws. Bounds include 255 and 256 to exercise the Lemire rejection band and its absence. |
| `offsets.txt` | Floyd distinct-k edge sets: `id span k` then `k` decimal offsets, seeded `id ^ 0xA5A5_5A5A_C3C3_3C3C`. Covers `span == k`, `k == 1`, and the clamped `k = min(dc, span)` shapes an early-stream windowed generator hits first. |

Lines beginning with `#` are comments. The domain constant appearing in
`offsets.txt` is caller-supplied; `fgraph` does not bake in a domain constant.
