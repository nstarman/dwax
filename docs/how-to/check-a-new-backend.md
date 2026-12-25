# How to check dwax on a new backend

Error-free transformations are exact only if the compiler evaluates them as
written. dwax defends against the compiler rewrites it knows about, and its test
suite has probes that catch each one. Run them on any backend before trusting
results there.

Clone the repository and install the test dependencies on the machine with the
accelerator:

```bash
git clone https://github.com/nstarman/dwax
cd dwax
uv sync --group test
```

Install the JAX build for your accelerator in the same environment, following
[JAX's installation guide](https://docs.jax.dev/en/latest/installation.html).
For an Apple GPU, use dwax's `graft` extra instead, which installs
[jax-graft](https://github.com/dfm/jax-graft), or its `mps` extra, which
installs [jax-mps](https://github.com/tillahoffmann/jax-mps) and JAX 0.11. Both
need Python 3.12, and this repository pins 3.11, so set the version for the
whole terminal session:

```bash
export UV_PYTHON=3.12
uv sync --group test --extra graft  # or --extra mps, not both
```

Run the compiler probes:

```bash
uv run pytest tests/test_backends.py
```

Then run the hardware tests for your backend. They are marked, and skip unless
that backend is JAX's default:

| Backend                 | Command                  |
| ----------------------- | ------------------------ |
| NVIDIA or AMD GPU       | `uv run pytest -m gpu`   |
| TPU                     | `uv run pytest -m tpu`   |
| Apple GPU, either extra | `uv run pytest -m metal` |

dwax's own Pallas kernels compile for the default backend, so run their tests on
the accelerator too:

```bash
uv run pytest tests/test_kernels.py
```

If a probe fails, the backend applies a rewrite dwax does not yet defend
against. Results there are no better than the component dtype; please open an
issue with the failing test and the JAX version.

## Known limits on an Apple GPU

These come from running the whole test suite on an M2 Pro, with jax-graft 0.0.5
and jax-mps 0.11.1. Pairs of float32 keep their precision, with the exceptions
below.

With either plugin, **float64 does not work.** Apple GPUs have no float64, so
float64 components and float64 input arrays under `jax_enable_x64` raise.

With jax-graft:

- **bfloat16 components silently lose `lo` under `jit`.** XLA skips the rounding
  to bfloat16 between operations. Set
  `XLA_FLAGS=--xla_allow_excess_precision=false` before importing JAX to keep
  it.
- **On JAX 0.12, `erfc`, `erfinv`, `gammaln` and `digamma` raise**, for plain
  arrays too. jax-graft 0.0.5 cannot read an operation that JAX 0.12 emits for
  them. They work on JAX 0.11.2.

With jax-mps:

- **Products of tiny scalars silently lose `lo` under `jit`.** This happens when
  a factor or the product is below about 3e-24, and only for arrays of shape
  `()`. Set `MPS_NO_COMPILE=1` before importing JAX to keep it.
- **Reductions of a `DoubleInt` raise**, including `sum` and `matmul`. jax-mps
  cannot reduce two integer arrays together.
- **Python constants are only float32-accurate under `jit`, even with
  `jax_enable_x64` on.** jax-mps rounds float64 constants to float32 and prints
  a warning. [Build them as a `DoubleWord`](keep-constants-exact.md) instead.

## See also

- [Sharp bits](../explanation/sharp-bits.md#compilers-rewrite-floating-point-code)
  describes each rewrite and dwax's defence.
