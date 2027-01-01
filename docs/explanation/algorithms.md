# Algorithms

What `dwax` actually computes. [Design](design.md) says why the types are built
the way they are; this page is the arithmetic underneath, for a reader who wants
to know what runs and how accurate it is.

## Floating point

All arithmetic is built from three error-free transformations in
[`dwax.eft`](../reference/api/eft.md):

- **TwoSum** (Knuth): `s = fl(a + b)` and its exact error, in 6 operations.
- **FastTwoSum** (Dekker): the same in 3 operations, when `|a| >= |b|`.
- **TwoProduct**, by default from Dekker's exact partial products: each operand
  is split, with integer arithmetic on its bits, into its top `p // 2`
  significand bits and the rest (float32 and bfloat16 truncate, the other dtypes
  and `checks="none"` round to nearest), so the four partial products of the
  halves are exact; TwoSum adds them and a final FastTwoSum normalises the pair.
  No rounded product ever enters an addition, so no compiler's FMA contraction
  can change it (see [the sharp bits](sharp-bits.md)). `p + e` is `a * b` to
  `2**(1 - 2p)`. The classic Dekker–Veltkamp TwoProduct, exact but dependent on
  the compiler not contracting, is an opt-in.

Addition and multiplication are the "accurate" double-word algorithms of Joldes,
Muller and Popescu (2017), with relative error bounds of about `3u²` and `7u²`
(the no-FMA multiply; about `4u²` more with the default TwoProduct) for unit
roundoff `u` of the component dtype. Division is long division with two
correction steps; `sqrt` is one Newton step from the component-precision root.
`exp` and `expm1` reduce by `k ln 2` (Cody-Waite, `ln 2` as three words), scale
by a further power of two, sum a Taylor series and square back; `log` and
`log1p` take the component-precision logarithm `x0` and correct it with
`log(1 + y)` for the small residual `y = a e**-x0 - 1`; `sin` and `cos` reduce
by `k pi/2` and sum Taylor series on `|r| <= pi/4`. `tan` sums the sine series
there, takes `cos r = sqrt(1 - sin(r)²)`, and divides. `arctan2` corrects the
component-precision angle `z` once, as the QD library does, by
`(y cos z - x sin z) / (x cos z + y sin z)`; `arctan`, `arcsin` and `arccos` are
the angles of `(1, x)`, `(sqrt(1 - x²), x)` and `(x, sqrt(1 - x²))`. The
hyperbolic functions come from `exp` and `expm1` and their inverses from
`log1p`, each in a form that does not cancel: `tanh x = -t / (2 + t)` with
`t = expm1(-2|x|)`, for example. `exp2` splits off the integer exactly, so its
error does not grow with `x`. `cbrt` and `rsqrt` take the component-precision
root and correct it to second order. `erf` sums its Maclaurin series for
`|x| < 1/2`; above that, `erfc(|x|) = exp(-x²) erfcx(|x|)`, with `x²` carried to
about `u³` by TwoProduct so that `exp` loses nothing, and `erfcx` from
Weideman's rational expansion in `(L - x) / (L + x)`, whose coefficients are
computed at trace time. `erf` there is `1 - erfc`, and negative `x` uses
`erfc(-x) = 2 - erfc(x)`, so no branch cancels. `erfinv` takes a
component-precision root `y` and corrects it once, to second order, from
`x - erf(y)` for `|x| < 1/2` and otherwise from `erfc(y) - (1 - |x|)`, which
sees how far `x` is from 1 even when only `lo` says so. `gammaln(2 + z)` and
`digamma(2 + z)` are Taylor series for `|z| <= 1/2`, which keep the relative
accuracy next to `gammaln`'s zeros at 1 and 2. The recurrence brings other small
arguments there, as one product and one logarithm; past 8 (float32 components)
or 17 (float64), Stirling's series takes over; below `-1/2`, the reflection
formulas do. The series are summed by Horner's rule: the high-order terms, too
small for their rounding errors to matter, in component precision, and the rest
with one fused double-word multiply-add per step that leaves out the range and
special-value handling of the public operations (the function applies that once,
to its result). Their constants are rounded to two or three words at trace time;
`log` first reduces by the exponent, `log a = e ln 2 + log1p(m - 1)`, and
`log2 a = e + log1p(m - 1) / ln 2`, exact at powers of two (JAX 0.12 and later
bind `log2` as a primitive of its own; earlier, `jnp.log2` divides `log` by a
rounded `ln 2`). Sums use a balanced tree of double-word additions, so error
grows like `log2(n) u²`. `dot_general` forms exact products in blocks along the
contraction, sums each block pairwise, and accumulates the blocks in
double-word, so memory stays bounded.

Cholesky factorisation is left-looking: each step subtracts from one column of
the matrix what the earlier columns of the factor contribute to it, takes a
square root and divides. Triangular solves are forward or back substitution, one
row of the solution per step. LU is right-looking elimination with partial
pivoting on `hi`. The first two sum their inner products pairwise in double-word
arithmetic. The classical backward-error analysis (Higham 2002, chapters 8
to 10) holds for all three with `u` replaced by a small multiple of `u²`. Each
runs as one `fori_loop` over a whole stack of matrices, so the compile time
grows only slowly with their size.

The symmetric eigenproblem is solved by the cyclic Jacobi method (Golub and Van
Loan 2013, section 8.5). The matrix is first scaled by a power of two, so that
no square overflows. A sweep then zeroes each entry off the diagonal in turn
with a rotation, and sweeps repeat until all of these entries are below about
`4 u²` times the largest entry of the matrix. That takes about ten sweeps, or up
to a few times as many where eigenvalues repeat or cluster, and a matrix that
has not converged after 100 gives NaNs. Every step is a rotation, so the
eigenvectors stay orthogonal to a small multiple of `n u²` however close the
eigenvalues are.

Special values follow IEEE semantics on `hi`: where the plain
component-precision result is inf or NaN, it is returned with `lo = 0` (the
error-free transformations alone would give NaN), and exact zeros keep their
IEEE sign. The Veltkamp split scales very large inputs by a power of two, so
products and quotients near the top of the range stay exact.

These are "double-word" algorithms in the sense of the literature, which is
where the name comes from: the same type could host other algorithm families
(for example, FMA-based TwoProduct where an FMA primitive is available, or
sloppy-but-faster addition) behind the same interface.

## Integers

`DoubleInt` uses the schoolbook algorithms, all on the unsigned view of the
words, where XLA's integer arithmetic wraps by definition:

- **Add and subtract** carry (or borrow) by an unsigned comparison of the low
  words: `lo = a.lo + b.lo` carried iff `lo < a.lo`.
- **Multiply** forms the full `2N`-bit product of the low words from `N/2`-bit
  halves (four partial products, each fitting in `N` bits), then adds the two
  cross products `a.hi * b.lo + a.lo * b.hi` to the high word, modulo `2**N`.
- **Divide** is restoring long division of the magnitudes, one quotient bit per
  step for `2N` steps in a `fori_loop`, then the signs. It follows XLA at the
  edges: `lax.div(x, 0) == -1`, `lax.rem(x, 0) == x`, and `lax.div(min, -1)`
  wraps to `min`.
- **Compare** is lexicographic: signed `hi`, then unsigned `lo`. Sorting sorts
  by those two keys.
- **Shifts** move bits across the word boundary, with amounts of `2N` or more
  giving `0` (or the sign, for an arithmetic right shift), as XLA does.
- **Reductions** use `lax.reduce` over both words at once, with the pair
  operation as the reducer, so sums wrap exactly as an int64 sum would.

Conversions to a float go through four `N/2`-bit limbs, each exact in the float,
summed in double-word arithmetic, so an int64 becomes a float32 `DoubleWord`
accurate to about `2**-48`, exactly when it fits in 48 bits.
`DoubleInt.from_doubleword` goes back exactly (truncating or flooring).

## References

- T. J. Dekker, "A floating-point technique for extending the available
  precision", Numerische Mathematik 18, 1971.
- D. E. Knuth, _The Art of Computer Programming_, Vol. 2, §4.2.2.
- M. Joldes, J.-M. Muller, V. Popescu, "Tight and rigorous error bounds for
  basic building blocks of double-word arithmetic", ACM TOMS 44(2), 2017.
- Y. Hida, X. S. Li, D. H. Bailey, "Library for double-double and quad-double
  arithmetic" (the QD library), 2007.
- G. H. Golub, C. F. Van Loan, _Matrix Computations_, 4th ed., Johns Hopkins
  University Press, 2013.
- N. J. Higham, _Accuracy and Stability of Numerical Algorithms_, 2nd ed.,
  SIAM, 2002.
- J. A. C. Weideman, "Computation of the complex error function", SIAM Journal
  on Numerical Analysis 31(5), 1497–1518, 1994.
