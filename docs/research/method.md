# StreamFA Method

StreamFA turns FlashAttention-style online softmax into stream-carried state suitable for dataflow NPUs. The persistent state is `(row_max, row_den, row_out)`, updated across key/value tiles without materializing the full attention matrix.

The current repository includes:

- a software reference for exact materialized attention,
- a StreamFA software proxy implementation,
- benchmark harnesses for exactness and memory-footprint proxy measurement.

The exact equations and stage-by-stage design are derived from the research artifact generated in the earlier pipeline stages and preserved here in condensed form for implementation use.
