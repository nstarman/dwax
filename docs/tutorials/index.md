# Tutorials

A lesson for someone new to dwax. It assumes you know some JAX, and nothing
about dwax or quax.

If you already use dwax and have a specific problem, the
[how-to guides](../how-to/index.md) are the better place.

1. [Get float64 accuracy from float32 pairs](float64-accuracy-from-float32.md).
   Sum a series in float32, lose half the digits, and get them back with float32
   pairs; then differentiate and compile it.
2. [Work with nanosecond timestamps without x64](int64-timestamps-without-x64.md).
   Watch int32 drop the top of int64 timestamps, then do exact 64-bit arithmetic
   on them with `DoubleInt`, a pair of int32 words.
3. [Integrate an orbit with float32 pairs, by hand](integrate-an-orbit-with-pairs.md).
   Watch a float32 orbit drift, then write the integrator with `dwax.pair`
   functions on plain `(hi, lo)` pairs, loop it with `scan` and compile it.
