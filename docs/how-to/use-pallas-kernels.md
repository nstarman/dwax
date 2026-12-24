# How to use Pallas kernels with dwax

dwax has Pallas kernels for `dot_general` and `sum`, off by default. You can
also run dwax arithmetic inside a Pallas kernel of your own. Both are tested on
CPU through Pallas's interpreter, and lower to Mosaic TPU and, on JAX older than
0.12.2, to Triton on a GPU. They are not yet tuned for GPU or TPU; check them on
your hardware first (see the last section).

JAX 0.12.2 removed Pallas's Triton backend, and dwax does not support its
replacement, Mosaic GPU, yet. On a GPU with JAX 0.12.2 or newer, keep the
default kernel mode, which does not use Pallas.

## Turn on dwax's kernels

Set the kernel mode to `"pallas"` before the first call of the functions that
should use it:

```python
import jax
import numpy as np
import quax

import dwax

dwax.set_kernel_mode("pallas")

rng = np.random.default_rng(0)
a = dwax.DoubleWord.from_numpy(rng.normal(size=(64, 96)))
b = dwax.DoubleWord.from_numpy(rng.normal(size=(96, 32)))

matmul = jax.jit(quax.quaxify(lambda a, b: a @ b))
c = matmul(a, b)
print(
    np.max(np.abs(c.to_numpy() - a.to_numpy() @ b.to_numpy()))
)  # 5.186961971048731e-13
```

On a TPU, or a GPU with JAX older than 0.12.2, this compiles the kernel;
elsewhere it runs it through Pallas's interpreter, which is slow and meant for
testing. `dwax.set_kernel_mode("auto")` goes back to the default, which uses the
`jax.numpy` reference implementation everywhere for now.

To use the kernels for one block of code only, use the context manager:

```python
dwax.set_kernel_mode("auto")

with dwax.kernel_mode("pallas"):
    c = jax.jit(quax.quaxify(lambda a, b: a @ b))(a, b)
```

## Re-trace after changing the mode

The mode is read when a function is traced, and JAX caches the trace by the
Python function. A function first traced in one mode keeps it, even under a new
`jax.jit` or `quax.quaxify`. After changing the mode, clear JAX's caches, or
define the function again:

```python
jax.clear_caches()
```

To see which implementation a function uses, look for `impl` in its jaxpr:

```python
with dwax.kernel_mode("pallas"):
    jaxpr = jax.make_jaxpr(quax.quaxify(lambda a, b: a @ b))(a, b)
print("pallas" in str(jaxpr))  # True
```

`'reference'` there means the `jax.numpy` implementation; `'pallas'` or
`'pallas_interpret'` means the kernel.

## Run dwax arithmetic in your own kernel

Pass the two words of a `DoubleWord`, `hi` and `lo`, to `pl.pallas_call` as two
arrays. Inside the kernel, rebuild the `DoubleWord` from the refs, run your
function under `quax.quaxify`, and write the two words of the result back:

```python
import jax.numpy as jnp
from jax.experimental import pallas as pl


def f(x):
    return jnp.exp(x) * x - 1


def kernel(hi_ref, lo_ref, out_hi_ref, out_lo_ref):
    x = dwax.DoubleWord(hi_ref[...], lo_ref[...])
    y = quax.quaxify(f)(x)
    out_hi_ref[...] = y.hi
    out_lo_ref[...] = y.lo


x = dwax.DoubleWord.from_numpy(np.linspace(0, 1, 8 * 128).reshape(8, 128))
out_shape = (jax.ShapeDtypeStruct(x.shape, x.component_dtype),) * 2
hi, lo = pl.pallas_call(kernel, out_shape=out_shape, interpret=True)(x.hi, x.lo)
y = dwax.DoubleWord(hi, lo)
```

Drop `interpret=True` on a TPU, or on a GPU with JAX older than 0.12.2. Let's
check the result against float64:

```python
xn = x.to_numpy()
print(np.max(np.abs(y.to_numpy() - (np.exp(xn) * xn - 1))))  # 1.4654943925052066e-14
```

The error is about `1e-14`, where float32 alone would give about `1e-7`.

### Without quax inside the kernel

If you would rather keep quax out of the kernel, or you already pass `(hi, lo)`
around as plain arrays, write the function with
[`dwax.pair`](../reference/api/pair.md) instead. Each `jnp` call becomes a
`dwax.pair` function on a `Pair`, and the kernel wraps the refs in a `Pair`
rather than a `DoubleWord`:

```python
from dwax import pair


def f_pair(x):
    return pair.sub(pair.mul(pair.exp(x), x), 1.0)


def pair_kernel(hi_ref, lo_ref, out_hi_ref, out_lo_ref):
    y = f_pair(pair.Pair(hi_ref[...], lo_ref[...]))
    out_hi_ref[...] = y.hi
    out_lo_ref[...] = y.lo


xp = pair.Pair(x.hi, x.lo)
hi, lo = pl.pallas_call(pair_kernel, out_shape=out_shape, interpret=True)(xp.hi, xp.lo)
yp = pair.Pair(hi, lo)
print(
    np.max(np.abs(pair.to_numpy(yp) - (np.exp(xn) * xn - 1)))
)  # 1.4654943925052066e-14
```

The functions are the same algorithms as the `DoubleWord` ones, so the result
matches the `quax.quaxify` kernel above.

A few things to know when writing the kernel:

- Keep the block shape one the backend accepts. Mosaic TPU wants the last two
  dimensions to be multiples of 8 and 128; Triton wants powers of two.
- Supported operations inside a kernel are those in
  [Supported operations](../reference/supported.md), as far as the Pallas
  backend has lowerings for the primitives they use.
- dwax lowers its own `lax.optimization_barrier` and fusion fence as an identity
  in Triton and Mosaic TPU kernels, so they cost nothing there. `dwax.pair`
  functions use the same two guards. This applies to every kernel in the process
  once dwax is imported.

## Check the kernels on your hardware

Kernel compilers can rewrite floating-point code in ways that break double-word
arithmetic. Before trusting results on a GPU or TPU, run dwax's probes and
hardware tests there, as in
[How to check dwax on a new backend](check-a-new-backend.md). The kernel tests
are in `tests/test_kernels.py` (dwax's own kernels) and the "Inside a Pallas
kernel" section of `tests/test_backends.py` (a kernel like the one above).

## See also

- [Sharp bits: kernels are opt-in](../explanation/sharp-bits.md#kernels-are-opt-in)
  explains why the default mode does not use the kernels yet.
- [Sharp bits: compilers rewrite floating-point code](../explanation/sharp-bits.md#compilers-rewrite-floating-point-code)
  covers FMA contraction in Triton.
