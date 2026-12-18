# SMVC 2

`solver2` is an independent implementation of SMVC. The reference solver in
`qudo_solver/solvers/smvc/` is intentionally not imported as part of the normal
execution path and is left unchanged.

## Implementation optimizations

- Grow nodes are assembled directly as CSR matrices. Their structural pattern
  contains `d^(r+1)` nonzeros in a `d^r x d^(r+1)` matrix, so the dense
  allocation used by the reference is avoided.
- Intermediate-node state digits, row indices, and column indices are cached
  once per `(d, k)` pair and reused for every position.
- Last-node contractions are computed with NumPy arrays instead of nested
  Python products.
- Nodes are generated and contracted from right to left, so node matrices are
  not all retained simultaneously.
- Solution extraction uses a cursor instead of repeated `pop(0)` calls.

These are implementation changes only. The tensor-network recurrence,
normalization, `tau` handling, float64 arithmetic, and final candidate check
are unchanged. `k=0` is handled as the mathematically separable special case;
the legacy tensor construction does not support it.

## Complexity

For `n` variables, local dimension `d`, and interaction range `k`, the dense
grow construction can temporarily use `Theta(d^(2r+1))` storage at grow depth
`r`. The new grow node uses `Theta(d^(r+1))` storage, matching its nonzeros.

The main sparse matrix-vector contractions use approximately
`O(n d^(k+1))` arithmetic operations. The working contraction frontier is
`O(d^k)`. Extraction checkpoints remain `O(n d^k)` because the original SMVC
sequential extraction needs those intermediate vectors.

Equivalence tests are in `tests/test_smvc_2.py` and call the original solver
and `solver2` on the same generated instances, dimensions, ranges, seeds, and
`tau` values.
