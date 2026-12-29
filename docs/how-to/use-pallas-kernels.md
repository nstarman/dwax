# How to use Pallas kernels with dwax

dwax has Pallas kernels for `dot_general` and `sum`, off by default. You can
also run dwax arithmetic inside a Pallas kernel of your own. Both are tested on
CPU through Pallas's interpreter, and lower to Mosaic GPU (NVIDIA) and Mosaic
TPU. Their tests pass on NVIDIA GPUs (A100 and H200) but have not been run on a
TPU yet; check them on your hardware first (see the last section).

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

On an NVIDIA GPU or a TPU this compiles the kernel; on a CPU it runs it through
Pallas's interpreter, which is slow and meant for testing. AMD GPUs use Pallas's
Triton backend, which JAX removed in 0.12.2; from then on they get the reference
implementation. `dwax.set_kernel_mode("auto")` goes back to the default, which
uses the `jax.numpy` reference implementation everywhere for now.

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

Drop `interpret=True` on a TPU. An NVIDIA GPU needs a different entry point; see
[On an NVIDIA GPU](#on-an-nvidia-gpu) below. Let's check the result against
float64:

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

### On an NVIDIA GPU

Since JAX 0.12.2, Pallas compiles for GPUs only through its Mosaic GPU backend,
and only kernels written with `plgpu.kernel`, not `pl.pallas_call`. The dwax
part is the same: build a `Pair` or a `DoubleWord` from the refs, compute, and
write the two words back. This kernel runs `f_pair` from above on 128 elements
per block:

```python
from jax.experimental.pallas import mosaic_gpu as plgpu


def gpu_kernel(hi_ref, lo_ref, out_hi_ref, out_lo_ref):
    block = pl.ds(jax.lax.axis_index("block") * 128, 128)
    y = f_pair(pair.Pair(hi_ref[block], lo_ref[block]))
    plgpu.store(out_hi_ref.at[block], y.hi, optimized=False)
    plgpu.store(out_lo_ref.at[block], y.lo, optimized=False)


def f_gpu(x):  # x.hi and x.lo have shape (n,), with n a multiple of 128
    out = jax.ShapeDtypeStruct(x.hi.shape, x.hi.dtype)
    run = plgpu.kernel(
        gpu_kernel,
        out_type=(out, out),
        grid=(x.hi.shape[0] // 128,),
        grid_names=("block",),
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Lane
        ),
    )
    return pair.Pair(*run(x.hi, x.lo))
```

Two choices there matter:

- **Ask for lane semantics.** Newer JAX defaults to warpgroup semantics, which
  works out array layouts by solving a system of constraints. Double-word
  functions are large graphs, and one `pair.exp` takes about a minute to lower
  that way, against under a second with lane semantics.
- **Store with `plgpu.store(..., optimized=False)`.** The refs of a
  `plgpu.kernel` are in global memory, where JAX 0.12 rejects
  `ref[...] = value`. Older JAX has no `plgpu.store`; write
  `out_hi_ref[block] = y.hi` there.

### Things to know

- On JAX 0.10.2, Mosaic GPU needs a Hopper GPU (such as an H100) or newer. On an
  A100, compiling any Mosaic GPU kernel there, dwax's included, ends the Python
  process with `LLVM ERROR: Cannot select: intrinsic %llvm.nvvm.elect.sync`. JAX
  0.12.1 and 0.12.2 work on an A100.
- Keep the block shape one the backend accepts. Mosaic TPU wants the last two
  dimensions to be multiples of 8 and 128; Mosaic GPU wants the block to divide
  evenly among 128 lanes.
- Supported operations inside a kernel are those in
  [Supported operations](../reference/supported.md), as far as the Pallas
  backend has lowerings for the primitives they use. On Mosaic GPU some are
  missing, and `acos`, `asin`, `atan`, `atan2`, `digamma`, `erfc`, `erfinv`,
  `pow`, `rem` and `tan` raise. `integer_pow` works. The matrix factorisations
  and triangular solves run only in Pallas's interpreter (`interpret=True`).
- dwax lowers its own `lax.optimization_barrier` and fusion fence as an identity
  in Triton and Mosaic TPU kernels, so they cost nothing there. `dwax.pair`
  functions use the same two guards. This applies to every kernel in the process
  once dwax is imported.
- For Mosaic GPU, dwax adds lowerings for `is_finite`, `floor` and `log1p` (and
  `sqrt` in older JAX), which JAX does not have. Those too apply to every kernel
  in the process, except where JAX has its own.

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
  covers FMA contraction in GPU kernels.
