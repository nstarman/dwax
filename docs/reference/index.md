# Reference

Facts to look up while working. To learn dwax, start with the
[tutorial](../tutorials/index.md); for why it behaves as it does, see the
[explanation](../explanation/index.md).

- [Supported operations](supported.md): what runs on a `DoubleWord` and a
  `DoubleInt`, the accuracy of each function, the `dwax.pair` function for each
  operation, and what does not run yet.
- [Errors and warnings](errors.md): the messages dwax raises, keyed by their
  text.
- [`dwax`](api/dwax.md): `DoubleWord`, `DoubleInt`, `MAPPED` and the kernel
  mode.
- [`dwax.pair`](api/pair.md): double-word arithmetic on plain `(hi, lo)` pairs,
  without hijax or quax.
- [`dwax.eft`](api/eft.md): the error-free transformations.

## Not yet written

- **Errors raised by `DoubleInt`.** [Errors and warnings](errors.md) covers
  `DoubleWord` and the error-free transformations only.
