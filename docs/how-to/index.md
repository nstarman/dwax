# How-to guides

Solutions to specific problems, for people already using dwax. If you are new to
it, start with the [tutorial](../tutorials/index.md).

- [How to make a `DoubleWord` from your data](make-a-doubleword.md), including
  `dwax.dw32` and `DoubleWord.from_`
- [How to keep constants at double-word precision](keep-constants-exact.md)
- [How to get more precision than float64](use-float64-components.md)
- [How to use 64-bit integers without x64](use-64-bit-integers-without-x64.md),
  including converting between `DoubleInt` and `DoubleWord`
- [How to `vmap` a function of `DoubleWord`s](vmap-a-doubleword-function.md)
- [How to check dwax on a new backend](check-a-new-backend.md)

## Not yet written

- **How to use the Pallas kernels** for `dot_general` and `sum`
  ([`dwax.set_kernel_mode`](../reference/api/dwax.md)). They are tested only
  through Pallas's CPU interpreter so far; see
  [Sharp bits](../explanation/sharp-bits.md#kernels-are-opt-in).
