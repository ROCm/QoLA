# QoLA — Quality of Life AITER

Manifest-driven ahead-of-time (AOT) builder for [AITER](https://github.com/ROCm/aiter) kernels. QoLA wraps AITER's `build_module()` JIT compilation system with a declarative TOML manifest, producing either:

- **pybind11 Python modules** — standard `.so` files importable from Python (requires PyTorch)
- **torch-free C-linkable shared libraries** (`cpp_itfs` mode) — plain `.so` files linked via HIP/ROCm with no PyTorch dependency

QoLA is designed for [Transformer Engine](https://github.com/NVIDIA/TransformerEngine) to pre-build AITER attention (MHA) kernels at package install time, replacing hours-long JIT compilation with a structured, reproducible build.

## Why QoLA?

- **Declarative manifests** — a single TOML file pins the AITER commit, target architectures, kernel modules, and MHA variant matrix
- **torch-free builds** — `cpp_itfs` mode eliminates the PyTorch build dependency for C-linkable libraries
- **Symbol isolation** — linker version scripts and C++ namespace wrapping prevent symbol collisions when multiple AITER-backed `.so` files coexist in one process
- **Patch-based AITER deltas** — `patches/aiter/*.patch` is reapplied on top of the pinned AITER commit on every build, so bumping AITER becomes a patch rebase rather than maintaining a parallel fork branch
- **No `import aiter`** — QoLA reconstructs AITER's build namespace from a source-tree path alone, avoiding `aiter/__init__.py` side effects and the torch import requirement

## Requirements

- Python >= 3.10
- ROCm / HIP toolchain (hipcc)
- AITER source tree (cloned on demand into `build/third_party/aiter/` — git-ignored, not a submodule; the manifest's `[qola] aiter_commit` pins the SHA)
- PyTorch (pybind mode only)

## Installation

```bash
pip install -e .
```

## Quick Start

### `qola build` — build kernels from a manifest

```bash
# Build all modules declared in a manifest (pybind mode).
# AITER is cloned into build/third_party/aiter/ on first use and checked out to the
# manifest's [qola] aiter_commit; --aiter-root is optional.
qola build \
  --manifest example/te-manifest.toml \
  --output-dir /tmp/qola-out

# Build in cpp_itfs mode (no PyTorch dependency)
qola build \
  --manifest example/te-manifest.toml \
  --output-dir /tmp/qola-out \
  --mode cpp_itfs
```

#### `qola build` options

| Option | Description |
|---|---|
| `--manifest` | Path to the TOML manifest file |
| `--aiter-root` | Path to the AITER source tree (default: `<QoLA repo>/build/third_party/aiter`, cloned on demand) |
| `--aiter-commit` | AITER SHA / tag / branch to fetch and checkout (overrides manifest's `[qola] aiter_commit`) |
| `--patches-dir` | Directory of `*.patch` files applied on top of the AITER checkout (overrides manifest's `[qola] patches_dir`; defaults to `<QoLA repo>/patches/aiter`) |
| `--output-dir` | Directory for build artifacts |
| `--arch` | Target GPU architecture (repeatable, e.g. `--arch gfx950`); overrides `[build].architectures` |
| `--namespace` | C++ namespace for the wrappers (`qola::<namespace>::…`), also the `.so` name prefix (`<namespace>_libmha_fwd.so`). Use *instead of* `[qola] namespace` — setting both is an error. Must be a C++ identifier |
| `--mode` | Build mode: `pybind` (default) or `cpp_itfs`; overrides `[build].mode`, per-module `mode` still wins |
| `--skip-checkout` | Build against whatever is currently at `--aiter-root` instead of running the checkout + patch step. `--aiter-commit` and `--patches-dir` are ignored when set. See *Skipping the checkout step* below |
| `--verbose` | Enable verbose build output |

#### Skipping the checkout step

By default, every `qola build` runs the wipe-and-reapply checkout: `git reset --hard` to the manifest's pinned commit, force-resync submodules, remove untracked files (`git clean -fd`), then reapply `patches/aiter/*.patch`. Pass `--skip-checkout` to opt out:

```bash
# Run checkout once...
qola checkout --manifest example/te-manifest.toml

# ...then iterate on builds without the prep cost (or risk of clobbering local edits)
qola build --manifest example/te-manifest.toml --output-dir /tmp/qola-out --skip-checkout

# Or build against a custom AITER tree you've prepared yourself
qola build \
  --manifest example/te-manifest.toml \
  --output-dir /tmp/qola-out \
  --aiter-root /path/to/my/aiter \
  --skip-checkout
```

Hard-fails if `<aiter-root>/.git` doesn't exist — `--skip-checkout` requires a real checkout already in place.

### `qola checkout` — prepare an AITER source tree without building

Runs only the AITER-prep phase of `qola build`: clones (if needed), fetches and checks out the requested commit, force-syncs submodules, removes untracked files (`git clean -fd`), applies `patches/aiter/*.patch`, and marks the files they add intent-to-add. Useful when downstream consumers want a patched AITER source tree to inspect, run their own builds against, or feed into another tool.

```bash
# Manifest-driven: pin the commit + patches via [qola] in the manifest
qola checkout --manifest example/te-manifest.toml

# Explicit overrides without a manifest
qola checkout --aiter-commit d32b0cb62 --patches-dir patches/aiter

# Re-apply patches to whatever is currently checked out
# (only valid if build/third_party/aiter/ already exists)
qola checkout
```

Prints `AITER ready at <abs-path>` on success. Hard-fails on patch conflict — same `git apply --3way` semantics as `qola build`.

#### `qola checkout` options

| Option | Description |
|---|---|
| `--manifest` | *Optional.* TOML manifest; `[qola] aiter_commit` and `[qola] patches_dir` are read as fallbacks for the corresponding flags |
| `--aiter-root` | Path to the AITER source tree (default: `<QoLA repo>/build/third_party/aiter`, cloned on demand) |
| `--aiter-commit` | AITER SHA / tag / branch to fetch and checkout (overrides manifest) |
| `--patches-dir` | Directory of `*.patch` files (overrides manifest; defaults to `<QoLA repo>/patches/aiter`; point at an empty dir to skip patching) |

The same logic is exposed for programmatic use:

```python
from qola.build_tools import checkout_aiter

aiter_root = checkout_aiter(manifest_path="example/te-manifest.toml")
# aiter_root is now an absolute path to a clean, patched AITER checkout
```

`qola build` itself routes through `checkout_aiter`, so the two commands are guaranteed to produce identical AITER trees from identical inputs.

## Manifest Format

The manifest is a TOML file that declares what to build. See [`example/te-manifest.toml`](example/te-manifest.toml) for a full example.

Where one manifest serves several builds, `qola build` takes the per-build values on the command line: `--arch` overrides `[build].architectures` and `--mode` overrides `[build].mode`, while `--namespace` supplies `[qola] namespace` for a manifest that **omits** it -- the namespace must be given in exactly one place (manifest or command line; both is an error, so a build system cannot silently replace what a manifest author wrote). The namespace is also the `.so` name prefix (`te_libmha_fwd.so`; unprefixed `libmha_fwd.so` when no namespace is set). E.g. a manifest without `namespace`, built once per GPU arch family: `qola build -m m.toml -o out_gfx950 --arch gfx950 --namespace te_gfx950`.

```toml
[qola]
aiter_commit = "33f2e6a..."   # Pinned AITER commit
namespace = "te"               # C++ namespace and .so name prefix (or CLI --namespace, not both)
patches_dir = "patches/aiter"  # Optional; overrides the default <QoLA repo>/patches/aiter
rocm_versions = ["10"]        # Informational only; not read by the build

[build]
architectures = ["gfx950"]     # Default arch list (CLI --arch overrides; else $GPU_ARCHS, else "native")
mode = "cpp_itfs"              # Optional global default; CLI --mode overrides, per-module `mode` wins

# Static modules from AITER's optCompilerConfig.json
[[modules]]
name = "libmha_fwd"
mode = "cpp_itfs"
receipt = 700                       # CK codegen filter (default: optCompilerConfig value, typically 600)
drop_srcs = ["mha_fwd_split.cu", "mha_fwd_batch_prefill.cu"]   # basenames removed from the entry's srcs
drop_directions = ["fwd_splitkv", "batch_prefill"]             # blob_gen_cmd entries whose `-d <dir>` matches are removed
# hsa_subdirs = ["fmha_v3_fwd"]     # Optional; overrides registry.toml's hsa_subdirs for this module (both modes)
# Any other key is passed through as a raw override of the optCompilerConfig.json entry (applied before
# eval, so string elements carry inner quotes like the JSON's own). Optional AITER features are opted
# into this way; the consumer's own code must be compiled with the same -D flags:
flags_extra_cc = ["'-DFA_WITH_NATIVE_SPLITKV=1'", "'-DFA_WITH_SINK=1'"]

[[modules]]
name = "libmha_bwd"
mode = "cpp_itfs"
receipt = 700

# MHA variant matrix — Cartesian expansion of CK codegen filters
[[mha_fwd_variants]]
dtype = ["bf16", "fp16"]
has_lse = true
has_skip = false

[[mha_bwd_variants]]
dtype = ["bf16", "fp16"]
```

## Build Modes

### pybind (default)

Produces pybind11 `.so` modules importable from Python. Requires PyTorch at both build and runtime.

### cpp_itfs

Produces torch-free C-linkable shared libraries. Each module exposes a C++ API under the configured namespace:

```cpp
#include "mha_fwd.h"       // AITER: aiter::mha_fwd_args, ck_tile::stream_config
#include "qola_mha_fwd.h"  // QoLA: declares qola::<namespace>::mha_fwd (types forward-declared only)

// With namespace = "te":
float ret = qola::te::mha_fwd(args, stream_config);
```

The interface headers (`qola_mha_fwd.h`, `qola_mha_bwd.h`) deliberately include no AITER/CK header -- they take their parameters by reference to types forward-declared in `qola_aiter_types.h` -- so both can be included in one translation unit (AITER's `mha_fwd.h` and `mha_bwd.h` cannot: their CK headers both define `FmhaMasks`). Include the AITER headers yourself where you construct the argument structs.

Source replacement is driven by [`cpp_itfs/registry.toml`](qola/cpp_itfs/registry.toml): pybind entry points are swapped for thin C wrappers that expose a namespace-guarded C++ API.

#### `registry.toml` keys

One `[<module>]` table per QoLA module name (the `name` used in the manifest's `[[modules]]`), plus `[defaults]`. Paths are relative to the QoLA repo root.

| Key | Applies in | Description |
|---|---|---|
| `drop_srcs` | cpp_itfs | Basenames of pybind sources removed from the entry's `srcs` (required; may be `[]`) |
| `add_srcs` | cpp_itfs | QoLA wrapper sources appended to `srcs` (required) |
| `add_includes` | cpp_itfs | Include directories prepended to the entry's `extra_include` |
| `add_flags_extra_hip` / `add_flags_extra_cc` | cpp_itfs | Literal flags appended to the entry's `flags_extra_hip` / `flags_extra_cc` (no eval) |
| `add_blob_gen_cmd` | cpp_itfs | Extra `blob_gen_cmd` entries, `str.format`-ed against the AITER eval namespace (`{AITER_META_DIR}`, …; `{{}}` for the output-dir placeholder) |
| `hsa_subdirs` | both modes | `hsa/<arch>/<subdir>` blob families embedded into the `.so`; a manifest `hsa_subdirs` on the module overrides it |
| `[defaults] version_script` | cpp_itfs | Linker version script added to every module's `extra_ldflags` (hides `aiter::*`) |

Order of application for a `cpp_itfs` module: resolve the JSON entry named by the module with the manifest's raw overrides → manifest `drop_srcs`, `drop_directions`, `receipt` → registry `drop_srcs`, `add_srcs`, `add_includes`, `add_flags_extra_*`, `add_blob_gen_cmd`, `hsa_subdirs`, `version_script` → manifest `hsa_subdirs` (if set) → namespace prefix on the `.so` name.

## Build Output

```
output-dir/
  lib/                    # Compiled .so files
    te_libmha_fwd.so
    te_libmha_bwd.so
  include/                # Public headers for consumers (verbatim copies of qola/cpp_itfs/*.h)
    qola_config.h         #   generated: guarded `#define QOLA_NAMESPACE te` (same template as the build-time copy in qola/cpp_itfs/)
  configs/                # AITER tuning CSVs
  manifest.json           # Build metadata and per-module results
```

## Available Kernel Modules

| Module | Description | cpp_itfs API |
|---|---|---|
| `libmha_fwd` | Multi-head attention forward | `qola::te::mha_fwd()` |
| `libmha_bwd` | Multi-head attention backward | `qola::te::mha_bwd()` |

## Architecture

### Namespace Resolution

QoLA reconstructs AITER's build-time eval namespace from a source tree path alone, without ever running `import aiter`. This avoids AITER's `__init__.py` side effects and torch import requirements. See [`resolver.py`](qola/build_tools/resolver.py).

### Symbol Collision Prevention

Two layers prevent symbol leaks when multiple `.so` files coexist:

1. **C++ namespace wrapping** — `QOLA_NS_BEGIN`/`QOLA_NS_END` macros place all public symbols under `qola::<namespace>::`
2. **Linker version script** — [`qola_exports.lds`](qola/cpp_itfs/qola_exports.lds) forces all non-`qola::*` symbols local, including AITER symbols with explicit `visibility("default")`

### MHA Variant Matrix

The manifest's `[[mha_fwd_variants]]` / `[[mha_bwd_variants]]` sections declare option dimensions (dtype, has_bias, has_mask, etc.) that are expanded into CK codegen filter patterns. This controls which of the ~34K possible kernel instances are actually compiled. See [`variant_matrix.py`](qola/build_tools/variant_matrix.py). This is currently only support for pybind11 output.

For `cpp_itfs` static modules, kernel pruning is instead controlled by the `receipt` manifest field, which overrides the `--receipt N` argument passed to CK's `generate.py`. AITER's `optCompilerConfig.json` defaults to receipt 600 (the generic `aiter::mha_*` C++ API filter); setting `receipt = 700` selects the TransformerEngine-specific filter (fp16/bf16, row vlayout, has_lse, no skip/sink/logits/qscale), shrinking forward codegen by roughly 48×. See `_rewrite_receipt` in [`config.py`](qola/build_tools/config.py) for the implementation.

### HSA Blob Embedding

[`generate_embedded_hsa.py`](qola/build_tools/generate_embedded_hsa.py) converts binary `.co` ASM blobs into a C++ header with compile-time byte arrays, enabling kernel distribution without a runtime `AITER_ASM_DIR`.

## Roadmap

- [ ] CI support for building and publishing pre-built libraries from manifests
- [ ] Kernel filtering for `libmha` — prune CK codegen instances based on manifest variant declarations in `cpp_itfs` mode (currently pybind-only)
- [ ] C-level JIT for `libmha` — compile MHA variant `.so` files on first use at the C layer, avoiding ahead-of-time compilation of the full variant matrix

## License

MIT License. See `LICENSE` for more details.
