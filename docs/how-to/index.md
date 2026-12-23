# How-to guides

Solutions to specific problems, for people already using dwax. If you are new to
it, start with the [tutorial](../tutorials/index.md).

- [How to make a `DoubleWord` from your data](make-a-doubleword.md), including
  `DoubleWord.from_`
- [How to keep constants at double-word precision](keep-constants-exact.md)
- [How to get more precision than float64](use-float64-components.md)
- [How to use 64-bit integers without x64](use-64-bit-integers-without-x64.md),
  including converting between `DoubleInt` and `DoubleWord`
- [How to `vmap` a function of `DoubleWord`s](vmap-a-doubleword-function.md)
- [How to use Pallas kernels with dwax](use-pallas-kernels.md): dwax's kernels
  for `dot_general` and `sum`, and dwax arithmetic inside your own kernel, with
  `DoubleWord` or with `dwax.pair`
- [How to move between `DoubleWord` and `dwax.pair`](move-between-doubleword-and-pair.md)
- [How to build a double-word algorithm from `dwax.eft`](build-on-the-error-free-transformations.md),
  including choosing the TwoProduct algorithm
- [How to check dwax on a new backend](check-a-new-backend.md)
