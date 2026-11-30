# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""TOML manifest parsing and optCompilerConfig.json eval."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

from .resolver import AiterNamespace, make_eval_globals


@dataclass
class BuildSpec:
    """Fully resolved arguments for one ``build_module()`` call."""

    md_name: str
    srcs: List[str]
    flags_extra_cc: List[str] = field(default_factory=list)
    flags_extra_hip: List[str] = field(default_factory=list)
    blob_gen_cmd: Union[str, List[str]] = ""
    extra_include: List[str] = field(default_factory=list)
    extra_ldflags: Optional[List[str]] = None
    verbose: bool = False
    is_python_module: bool = True
    is_standalone: bool = False
    torch_exclude: bool = False
    third_party: List[str] = field(default_factory=list)
    hipify: bool = False
    hip_clang_path: Optional[str] = None
    hsa_subdirs: List[str] = field(default_factory=list)
    flags_extra_hip_per_source: Dict[str, List[str]] = field(default_factory=dict)


# Defaults matching core.py's d_opt_build_args (line 712, commit 33f2e6af)
_DEFAULTS: dict[str, Any] = {
    "srcs": [],
    "flags_extra_cc": [],
    "flags_extra_hip": [],
    "extra_ldflags": None,
    "extra_include": [],
    "verbose": False,
    "is_python_module": True,
    "is_standalone": False,
    "torch_exclude": False,
    "third_party": [],
    "blob_gen_cmd": "",
    "hipify": False,
    "hip_clang_path": None,
}

# QoLA root directory (one level above this file's package).
_QOLA_ROOT = str(Path(__file__).resolve().parent.parent.parent)
_CPP_ITFS_DIR = os.path.join(_QOLA_ROOT, "qola", "cpp_itfs")

# Registry of cpp_itfs source replacements, loaded from the external TOML file
# so that new modules can be added without touching Python code.
_CPP_ITFS_REGISTRY = os.path.join(_CPP_ITFS_DIR, "registry.toml")


def _load_cpp_itfs_src_map() -> Dict[str, Dict[str, List[str]]]:
    """Load the cpp_itfs source registry from ``registry.toml``."""
    with open(_CPP_ITFS_REGISTRY, "rb") as f:
        return tomllib.load(f)


_CXX_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def resolve_qola_namespace(
    manifest: dict,
    namespace: Optional[str] = None,
    manifest_path: str = "",
) -> str:
    """Return the effective QoLA namespace for a build (``""`` when unset).

    It comes from EXACTLY ONE place: the manifest's ``[qola] namespace`` or
    the command line (``--namespace``).  Setting both is an error, not a
    silent override -- a build system injecting a namespace over one a
    manifest author wrote is exactly the "which namespace actually got baked
    in" confusion this guards against.  Unlike ``--arch``, which deliberately
    keeps its override semantics.  The namespace is also the ``.so`` name
    prefix.
    """
    toml_value = manifest.get("qola", {}).get("namespace")
    if toml_value is not None and namespace is not None:
        where = manifest_path or "the manifest"
        raise ValueError(
            f"namespace is set both in {where} ([qola].namespace = {toml_value!r}) "
            f"and on the command line (--namespace {namespace}); specify exactly one."
        )
    namespace = namespace if namespace is not None else (toml_value or "")
    if namespace and not _CXX_IDENTIFIER_RE.match(namespace):
        raise ValueError(
            f"QoLA namespace {namespace!r} is not a valid C++ identifier "
            "([A-Za-z_][A-Za-z0-9_]*)."
        )
    return namespace


def load_manifest(
    manifest_path: str,
    ns: AiterNamespace,
    build_mode: Optional[str] = None,
    namespace: Optional[str] = None,
) -> List[BuildSpec]:
    """Parse a TOML manifest and return resolved :class:`BuildSpec` instances.

    Parameters
    ----------
    manifest_path
        Path to the TOML consumer manifest.
    ns
        Resolved AITER namespace.
    build_mode
        ``"pybind"`` for torch-enabled Python modules, or ``"cpp_itfs"`` for
        torch-free C-linkable shared libraries.  When provided (typically by
        the CLI ``--mode`` flag), wins over the manifest's ``[build].mode``.
        Per-module ``mode`` entries in ``[[modules]]`` still take final
        precedence (most specific scope).  When ``None`` and unset in the
        manifest, defaults to ``"pybind"``.
    namespace
        Command-line value for the manifest's ``[qola] namespace`` (CLI
        ``--namespace``).  Must come from exactly one of the two; setting it
        in both is an error (see :func:`resolve_qola_namespace`).

    Manifest schema::

        [qola]
        aiter_commit = "d32b0cb6..."
        namespace = "te"                  # optional, prevents symbol collisions

        [build]
        architectures = ["gfx942", "gfx950"]
        mode = "cpp_itfs"                 # optional global default

        [[modules]]
        name = "libmha_fwd"
        mode = "cpp_itfs"                 # optional per-module override
        receipt = 700                     # optional CK codegen filter (default: whatever
                                          # optCompilerConfig.json specifies, typically 600)

        # Separate fwd/bwd variant sections (different option spaces):
        [[mha_fwd_variants]]
        dtype = ["bf16", "fp16"]
        return_lse = true
        ...

        [[mha_bwd_variants]]
        dtype = ["bf16", "fp16"]
        has_dropout = false
        ...
    """
    with open(manifest_path, "rb") as f:
        manifest = tomllib.load(f)

    config_json_path = os.path.join(
        ns.AITER_ROOT_DIR, "aiter", "jit", "optCompilerConfig.json"
    )
    eval_globals = make_eval_globals(ns)

    # Resolve effective build mode by scope (most specific wins):
    #   per-module `mode` > CLI --mode (build_mode) > [build].mode > "pybind".
    global_mode = build_mode or manifest.get("build", {}).get("mode") or "pybind"
    namespace = resolve_qola_namespace(manifest, namespace, manifest_path=manifest_path)

    # Resolve effective arch list for CK fmha --targets pinning. builder.py
    # sets GPU_ARCHS to the CLI / manifest / env-resolved list before calling
    # us, so reading it here gives the post-precedence value.
    gpu_archs_env = os.getenv("GPU_ARCHS", "")
    resolved_archs = [a.strip() for a in gpu_archs_env.split(";") if a.strip()]

    specs: List[BuildSpec] = []
    fwd_section = manifest.get("mha_fwd_variants", [])
    module_names = {m["name"] for m in manifest.get("modules", [])}

    has_fwd_variants = bool(fwd_section)
    has_static_fwd = "libmha_fwd" in module_names

    # Keys consumed by load_manifest before passing to _resolve_static_module.
    _MANIFEST_KEYS = {"name", "mode", "drop_srcs", "drop_directions", "hsa_subdirs", "receipt"}

    # --- static modules ---
    # NOTE: Variant filtering is NOT applied to static libmha_fwd /
    # libmha_bwd modules.  CK's generate.py produces both instance .cpp
    # files and the dispatch API file (fmha_*_api.cpp) on every call.
    # Running it N times with different --filter patterns overwrites the
    # API dispatch, leaving only the last filter's branches.
    for mod_entry in manifest.get("modules", []):
        name = mod_entry["name"]
        mod_mode = mod_entry.get("mode", global_mode)
        drop_srcs = set(mod_entry.get("drop_srcs", []))
        drop_directions = set(mod_entry.get("drop_directions", []))
        overrides = {k: v for k, v in mod_entry.items() if k not in _MANIFEST_KEYS}
        spec = _resolve_static_module(name, config_json_path, eval_globals, overrides)

        if drop_srcs:
            spec.srcs = [s for s in spec.srcs if os.path.basename(s) not in drop_srcs]
        if drop_directions:
            _drop_blob_directions(spec, drop_directions)
        receipt = mod_entry.get("receipt")
        if receipt is not None:
            _rewrite_receipt(spec, receipt)
        _pin_fmha_targets(spec, resolved_archs)

        if mod_mode == "cpp_itfs":
            _apply_cpp_itfs(spec, name, namespace, eval_globals)
            manifest_hsa = mod_entry.get("hsa_subdirs")
            if manifest_hsa is not None:
                spec.hsa_subdirs = manifest_hsa
        else:
            # For pybind mode, hsa_subdirs comes from the manifest entry,
            # falling back to the registry (which is authoritative for the
            # module→kernel-type mapping regardless of build mode).
            manifest_hsa = mod_entry.get("hsa_subdirs")
            if manifest_hsa is not None:
                spec.hsa_subdirs = manifest_hsa
            else:
                src_map = _load_cpp_itfs_src_map()
                mapping = src_map.get(name, {})
                spec.hsa_subdirs = mapping.get("hsa_subdirs", [])

        if namespace:
            spec.md_name = f"{namespace}_{spec.md_name}"

        specs.append(spec)

    # --- MHA variants (pybind per-variant expansion, fwd only) ---
    # Only expand as separate pybind modules when libmha_fwd is NOT
    # declared as a static module — otherwise the variants are already
    # folded into the static entry above.
    if has_fwd_variants and not has_static_fwd:
        from .variant_matrix import expand_mha_variants

        mha_specs = expand_mha_variants(fwd_section, ns)
        for spec in mha_specs:
            _pin_fmha_targets(spec, resolved_archs)
            if namespace:
                spec.md_name = f"{namespace}_{spec.md_name}"
        specs.extend(mha_specs)

    return specs


def write_qola_config_header(dest_dir: str, namespace: str) -> str:
    """Write the generated ``qola_config.h`` into *dest_dir*; return its path.

    This injects ``QOLA_NAMESPACE`` via a header that only the wrapper
    files include (through ``qola_common.h``), avoiding a global ``-D``
    flag that would invalidate ninja's cache for every CK variant file.

    The define is GUARDED (``#ifndef QOLA_NAMESPACE``): it is a default, and
    a consumer that defines ``QOLA_NAMESPACE`` itself (e.g. to declare several
    QoLA builds in one translation unit) must win.  Only rewritten when the
    content changes, to avoid needless rebuilds.
    """
    if namespace:
        content = (
            "// Generated by QoLA. Do not edit.\n"
            "// Default namespace for this build, used if consumer-defined\n"
            "// one is not set before including QoLA headers.\n"
            "#ifndef QOLA_NAMESPACE\n"
            f"#define QOLA_NAMESPACE {namespace}\n"
            "#endif\n"
        )
    else:
        content = (
            "// Generated by QoLA. Do not edit.\n"
            "/* No namespace configured. */\n"
        )
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, "qola_config.h")
    if os.path.isfile(path):
        with open(path) as f:
            if f.read() == content:
                return path
    with open(path, "w") as f:
        f.write(content)
    return path


def _apply_cpp_itfs(
    spec: BuildSpec,
    module_name: str,
    namespace: str = "",
    eval_globals: Optional[dict[str, Any]] = None,
) -> None:
    """Rewrite *spec* for torch-free cpp_itfs mode.

    Drops pybind source files and replaces them with QoLA's cpp_itfs
    wrappers.  Forces ``torch_exclude=True`` and ``is_python_module=False``.

    The *namespace* is injected via a generated ``qola_config.h`` header
    placed in the cpp_itfs include directory rather than via a global
    ``-D`` flag.  This avoids changing compile commands for the thousands
    of CK variant source files (which never reference the macro), letting

    *eval_globals* supplies AITER path constants (``AITER_META_DIR`` etc.)
    used to ``str.format`` the registry's ``add_blob_gen_cmd`` entries.
    """
    src_map = _load_cpp_itfs_src_map()
    mapping = src_map.get(module_name)
    if mapping is None:
        raise ValueError(
            f"No cpp_itfs variant available for module '{module_name}'. "
            f"Supported modules: {', '.join(sorted(src_map))}"
        )

    # Drop pybind sources (match by basename).
    drop_basenames = {os.path.basename(s) for s in mapping["drop_srcs"]}
    spec.srcs = [s for s in spec.srcs if os.path.basename(s) not in drop_basenames]

    # Add cpp_itfs sources (resolved relative to QoLA root).
    for src in mapping["add_srcs"]:
        spec.srcs.append(os.path.join(_QOLA_ROOT, src))

    # Prepend cpp_itfs include directories (order matters — stubs first).
    new_includes = [
        os.path.join(_QOLA_ROOT, inc) for inc in mapping.get("add_includes", [])
    ]
    spec.extra_include = new_includes + spec.extra_include

    # Append cpp_itfs-mode flags (literal strings, no eval).
    spec.flags_extra_hip = list(spec.flags_extra_hip) + list(
        mapping.get("add_flags_extra_hip", [])
    )
    spec.flags_extra_cc = list(spec.flags_extra_cc) + list(
        mapping.get("add_flags_extra_cc", [])
    )

    # Append cpp_itfs-mode blob_gen_cmd entries.  Registry strings use
    # ``str.format`` substitution against the AITER eval namespace; the
    # ``{{}}`` escape becomes the literal ``{}`` placeholder that core.py
    # later substitutes with the per-module blob output directory.
    extra_blobs = mapping.get("add_blob_gen_cmd", [])
    if extra_blobs:
        if eval_globals is None:
            raise ValueError(
                f"Module '{module_name}' has add_blob_gen_cmd entries but "
                "eval_globals was not provided to _apply_cpp_itfs."
            )
        formatted = [cmd.format(**eval_globals) for cmd in extra_blobs]
        if isinstance(spec.blob_gen_cmd, list):
            spec.blob_gen_cmd = list(spec.blob_gen_cmd) + formatted
        elif spec.blob_gen_cmd:
            spec.blob_gen_cmd = [spec.blob_gen_cmd] + formatted
        else:
            spec.blob_gen_cmd = formatted

    # Write namespace config into cpp_itfs/ so only the wrapper files see it.
    write_qola_config_header(_CPP_ITFS_DIR, namespace)

    spec.torch_exclude = True
    spec.is_python_module = False
    spec.hsa_subdirs = mapping.get("hsa_subdirs", [])

    # Apply default linker flags (e.g. version script to hide aiter:: symbols).
    defaults = src_map.get("defaults", {})
    vs = defaults.get("version_script")
    if vs:
        vs_path = os.path.join(_QOLA_ROOT, vs)
        if spec.extra_ldflags is None:
            spec.extra_ldflags = []
        spec.extra_ldflags.append(f"-Wl,--version-script,{vs_path}")


# Regex to extract the ``-d <direction>`` from a generate.py command.
_DIR_RE = re.compile(r"-d\s+(\S+)")
# Regex to match the ``--receipt N`` argument in a generate.py command.
_RECEIPT_RE = re.compile(r"--receipt\s+\d+")

# Regex to match ``--targets=<list>`` or ``--targets <list>`` on a generate.py
# command. Used to pin CK fmha codegen to the resolved GPU_ARCHS so we don't
# pay compile cost for the ``gfx9,gfx950`` default family-superset.
_TARGETS_RE = re.compile(r"--targets(?:=|\s+)\S+")
_FMHA_GENERATE_PY_MARKER = "01_fmha/generate.py"


def _pin_fmha_targets(spec: BuildSpec, archs: List[str]) -> None:
    """Pin ``--targets=<archs>`` on every ``01_fmha/generate.py`` invocation.

    Without this, CK's generate.py defaults to ``--targets=gfx9,gfx950``
    (a family-wildcard superset), which materializes ``_gfx9.cpp`` instances
    guarded by ``defined(__gfx9__) && !defined(__gfx950__)``. On a
    gfx950-only build those TUs compile to no-ops but still incur hipcc
    cost; on a gfx942-only build the gfx950 instances are similarly wasted.
    """
    if not archs:
        return
    if any(a.strip().lower() in {"", "native"} for a in archs):
        # Don't second-guess CK's default when GPU_ARCHS is unset/native.
        return
    pin = "--targets=" + ",".join(a.strip() for a in archs)
    old_cmds: List[str] = (
        spec.blob_gen_cmd
        if isinstance(spec.blob_gen_cmd, list)
        else [spec.blob_gen_cmd] if spec.blob_gen_cmd else []
    )
    new_cmds: List[str] = []
    for cmd in old_cmds:
        if _FMHA_GENERATE_PY_MARKER not in cmd:
            new_cmds.append(cmd)
            continue
        if _TARGETS_RE.search(cmd):
            cmd = _TARGETS_RE.sub(pin, cmd)
        else:
            cmd = cmd.replace("generate.py", f"generate.py {pin}", 1)
        new_cmds.append(cmd)
    spec.blob_gen_cmd = new_cmds


def _drop_blob_directions(spec: BuildSpec, drop_directions: set) -> None:
    """Remove ``blob_gen_cmd`` entries whose ``-d <direction>`` is in *drop_directions*."""
    old_cmds: List[str] = (
        spec.blob_gen_cmd
        if isinstance(spec.blob_gen_cmd, list)
        else [spec.blob_gen_cmd] if spec.blob_gen_cmd else []
    )
    spec.blob_gen_cmd = [
        cmd for cmd in old_cmds
        if not ((m := _DIR_RE.search(cmd)) and m.group(1) in drop_directions)
    ]


def _rewrite_receipt(spec: BuildSpec, receipt: int) -> None:
    """Replace ``--receipt N`` with ``--receipt {receipt}`` in every blob_gen_cmd entry."""
    old_cmds: List[str] = (
        spec.blob_gen_cmd
        if isinstance(spec.blob_gen_cmd, list)
        else [spec.blob_gen_cmd] if spec.blob_gen_cmd else []
    )
    spec.blob_gen_cmd = [
        _RECEIPT_RE.sub(f"--receipt {int(receipt)}", cmd) for cmd in old_cmds
    ]


def _resolve_static_module(
    op_name: str,
    config_json_path: str,
    eval_globals: dict[str, Any],
    overrides: dict[str, Any],
) -> BuildSpec:
    """Look up *op_name* in ``optCompilerConfig.json`` and eval its fields."""
    with open(config_json_path, "r") as f:
        all_entries: dict = json.load(f)

    if op_name not in all_entries:
        raise ValueError(f"Module '{op_name}' not found in optCompilerConfig.json")
    raw = dict(all_entries[op_name])
    raw.update(overrides)
    return _eval_entry(op_name, raw, eval_globals)


def _eval_entry(
    op_name: str, raw: dict[str, Any], eval_globals: dict[str, Any]
) -> BuildSpec:
    """Eval all string fields in a JSON entry.  Mirrors ``convert()``."""
    resolved: dict[str, Any] = dict(_DEFAULTS)
    resolved["md_name"] = op_name

    for key, val in raw.items():
        if isinstance(val, dict):
            # e.g. flags_extra_hip_per_source: {glob: [eval-able flag, ...]}
            resolved[key] = {
                k: (
                    [eval(el, eval_globals) if isinstance(el, str) else el for el in v]  # noqa: S307
                    if isinstance(v, list) else v
                )
                for k, v in val.items()
            }
        elif isinstance(val, list):
            evaled = []
            for el in val:
                if isinstance(el, str):
                    _ensure_torch(el, eval_globals)
                    evaled.append(eval(el, eval_globals))  # noqa: S307
                else:
                    evaled.append(el)
            resolved[key] = evaled
        elif isinstance(val, str):
            _ensure_torch(val, eval_globals)
            resolved[key] = eval(val, eval_globals)  # noqa: S307
        else:
            resolved[key] = val

    md_name = resolved.get("md_name", op_name)

    return BuildSpec(
        md_name=str(md_name),
        srcs=resolved.get("srcs", []),
        flags_extra_cc=resolved.get("flags_extra_cc", []),
        flags_extra_hip=resolved.get("flags_extra_hip", []),
        blob_gen_cmd=resolved.get("blob_gen_cmd", ""),
        extra_include=resolved.get("extra_include", []),
        extra_ldflags=resolved.get("extra_ldflags"),
        verbose=bool(resolved.get("verbose", False)),
        is_python_module=bool(resolved.get("is_python_module", True)),
        is_standalone=bool(resolved.get("is_standalone", False)),
        torch_exclude=bool(resolved.get("torch_exclude", False)),
        third_party=list(resolved.get("third_party", [])),
        hipify=bool(resolved.get("hipify", False)),
        hip_clang_path=resolved.get("hip_clang_path"),
        flags_extra_hip_per_source=dict(resolved.get("flags_extra_hip_per_source") or {}),
    )


def _ensure_torch(expr: str, eval_globals: dict[str, Any]) -> None:
    """Lazily import torch into *eval_globals* if *expr* references it."""
    if "torch" in expr and "torch" not in eval_globals:
        try:
            import torch

            eval_globals["torch"] = torch
        except ImportError:
            pass
