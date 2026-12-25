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
[jax-graft](https://github.com/dfm/jax-graft). It needs Python 3.12, and this
repository pins 3.11, so set the version for the whole terminal session:

```bash
export UV_PYTHON=3.12
uv sync --group test --extra graft
```

Run the compiler probes:

```bash
uv run pytest tests/test_backends.py
```

Then run the hardware tests for your backend. They are marked, and skip unless
that backend is JAX's default:

| Backend                      | Command                  |
| ---------------------------- | ------------------------ |
| NVIDIA or AMD GPU            | `uv run pytest -m gpu`   |
| TPU                          | `uv run pytest -m tpu`   |
| Apple GPU, through jax-graft | `uv run pytest -m metal` |

If a probe fails, the backend applies a rewrite dwax does not yet defend
against. Results there are no better than the component dtype; please open an
issue with the failing test and the JAX version.

## See also

- [Sharp bits](../explanation/sharp-bits.md#compilers-rewrite-floating-point-code)
  describes each rewrite and dwax's defence.
