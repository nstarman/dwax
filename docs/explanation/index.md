# Explanation

Background for reading away from the keyboard: why dwax is built as it is, and
where it stops helping. If you have a task to finish, the
[how-to guides](../how-to/index.md) are quicker.

1. [Design](design.md). Why a double-word number is a quax value around a hijax
   type rather than a dtype, how it is represented, and why the plain-array
   layers beneath it, `dwax.pair` and `dwax.eft`, are public too.
2. [Algorithms](algorithms.md). The error-free transformations, the arithmetic
   and functions built on them, and the integer algorithms, with references.
3. [Sharp bits](sharp-bits.md). Compiler rewrites, the dtype a `DoubleWord`
   reports, range, cost, what a `precision` block covers, and the experimental
   parts.
