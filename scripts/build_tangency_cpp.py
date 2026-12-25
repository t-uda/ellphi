#!/usr/bin/env python3
"""Build the C++ tangency backend shared library."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Iterable

try:  # pragma: no cover - import guard is environment dependent
    from setuptools import Distribution, Extension
    from setuptools.command.build_ext import build_ext
except ModuleNotFoundError as exc:  # pragma: no cover - helpful guidance for users
    raise RuntimeError("setuptools is required to build the C++ backend. ") from exc

_LIB_NAME = "_tangency_cpp_impl"

# Prints a JSON pair [version, linalg kind]; a missing or empty value is null.
_PROBE_CODE = """
import ctypes, json, sys

lib = ctypes.CDLL(sys.argv[1])
values = []
for name in ("tangency_backend_version", "tangency_linalg_kind"):
    func = getattr(lib, name, None)
    if func is None:
        values.append(None)
        continue
    func.restype = ctypes.c_char_p
    values.append((func() or b"").decode("utf-8", "replace") or None)
print(json.dumps(values))
"""


def _use_eigen() -> bool:
    value = os.getenv("ELLPHI_USE_EIGEN", "")
    return value.lower() in {"1", "true", "yes", "on"}


def _eigen_include_dirs() -> list[str]:
    raw = os.getenv("ELLPHI_EIGEN_INCLUDE", "")
    if raw:
        return shlex.split(raw)
    candidates = [
        "/usr/include/eigen3",
        "/usr/local/include/eigen3",
        "/opt/homebrew/include/eigen3",
    ]
    return [path for path in candidates if Path(path).exists()]


def _library_suffix() -> str:
    suffix = sysconfig.get_config_var("SHLIB_SUFFIX")
    if suffix:
        return suffix
    if sys.platform.startswith("win"):
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _source_path() -> Path:
    return Path(__file__).resolve().parents[1] / "src" / "ellphi" / f"{_LIB_NAME}.cpp"


def _output_path() -> Path:
    return _source_path().with_suffix(_library_suffix())


def _project_version() -> str:
    project_root = Path(__file__).resolve().parent.parent
    pyproject = project_root / "pyproject.toml"
    if not pyproject.exists():
        raise FileNotFoundError(f"pyproject.toml not found at {pyproject}")

    version = _project_version_from_pyproject(pyproject)
    if not version:
        raise RuntimeError("Project version is not defined in pyproject.toml")
    return version


def _project_version_from_pyproject(path: Path) -> str | None:
    if not path.exists():
        return None

    in_project = False
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("["):
            in_project = line == "[project]"
            continue
        if not in_project:
            continue
        match = re.match(r'version\s*=\s*["\']([^"\']+)["\']', line)
        if match:
            return match.group(1)
    return None


def _existing_library_metadata(path: Path) -> tuple[str | None, str | None]:
    """Return the backend version and linalg kind embedded in ``path``.

    The library is loaded in a child process, never in this one. Windows locks
    a loaded DLL until its process exits, which would make relinking ``path``
    fail with LNK1104; on other platforms ``dlopen`` may return the library
    loaded earlier from the same path instead of the rebuilt one.

    Both entries are ``None`` if the library is missing or cannot be loaded.
    """
    if not path.exists():
        return None, None
    result = subprocess.run(
        [sys.executable, "-I", "-c", _PROBE_CODE, str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        return None, None
    try:
        version, linalg_kind = json.loads(result.stdout)
    except ValueError:
        return None, None
    return version, linalg_kind


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


class _TangencyExtension(Extension):
    def __init__(self) -> None:
        version = _project_version()
        define_macros = [("TANGENCY_VERSION", f'"{version}"')]
        extra_link_args: list[str] = []
        include_dirs: list[str] = []
        if _use_eigen():
            define_macros.append(("ELLPHI_USE_EIGEN", "1"))
            include_dirs = _eigen_include_dirs()
            if not include_dirs:
                raise RuntimeError(
                    "ELLPHI_USE_EIGEN is set but no Eigen include path was found. "
                    "Set ELLPHI_EIGEN_INCLUDE to the Eigen headers."
                )
        super().__init__(
            name=_LIB_NAME,
            sources=[str(_source_path())],
            language="c++",
            define_macros=define_macros,
            extra_link_args=extra_link_args,
            include_dirs=include_dirs,
        )


class _BuildTangency(build_ext):
    c_opts = {
        "msvc": ["/std:c++17", "/O2", "/EHsc"],
        "unix": ["-std=c++17", "-O3", "-fPIC"],
    }
    l_opts = {"msvc": [], "unix": ["-lstdc++"]}

    if sys.platform == "darwin":
        c_opts["unix"].append("-mmacosx-version-min=10.15")

    def build_extension(self, ext: Extension) -> None:  # type: ignore[override]
        compiler = self.compiler
        if compiler is None:  # pragma: no cover - setuptools invariant
            raise RuntimeError("Compiler was not initialized")

        ctype = compiler.compiler_type
        compile_opts = list(self.c_opts.get(ctype, []))
        link_opts = list(self.l_opts.get(ctype, []))
        if getattr(ext, "extra_compile_args", None):
            compile_opts.extend(ext.extra_compile_args)
        if getattr(ext, "extra_link_args", None):
            link_opts.extend(ext.extra_link_args)

        objects = compiler.compile(
            ext.sources,  # type: ignore[arg-type]
            output_dir=self.build_temp,
            include_dirs=ext.include_dirs,
            macros=ext.define_macros,
            extra_postargs=compile_opts,
            depends=ext.depends,
        )

        suffix = _library_suffix()
        target = Path(self.build_lib) / f"{_LIB_NAME}{suffix}"
        _ensure_parent(target)

        compiler.link_shared_object(
            objects,
            str(target),
            extra_postargs=link_opts,
            libraries=self.get_libraries(ext),
            library_dirs=ext.library_dirs,
        )

        self._built_objects = getattr(self, "_built_objects", [])
        self._built_objects.append(target)

    def get_outputs(self) -> Iterable[str]:  # type: ignore[override]
        for path in getattr(self, "_built_objects", []):
            yield str(path)


def build() -> Path:
    source = _source_path()
    output = _output_path()
    project_version = _project_version()

    if not source.exists():
        raise FileNotFoundError(f"C++ source not found: {source}")

    expected_kind = "eigen" if _use_eigen() else "internal"
    existing_version, existing_kind = _existing_library_metadata(output)
    if (
        output.exists()
        and output.stat().st_mtime >= source.stat().st_mtime
        and existing_version == project_version
        and existing_kind == expected_kind
    ):
        return output

    dist = Distribution()
    dist.ext_modules = [_TangencyExtension()]
    dist.cmdclass = {"build_ext": _BuildTangency}

    build_cmd = dist.get_command_obj("build_ext")
    assert isinstance(build_cmd, _BuildTangency)
    build_cmd.build_temp = str(Path("build") / "tangency")
    build_cmd.build_lib = str(source.parent)
    build_cmd.ensure_finalized()
    build_cmd.run()

    outputs = list(build_cmd.get_outputs())
    if not outputs:
        raise RuntimeError("Tangency backend build produced no outputs")
    return Path(outputs[0])


if __name__ == "__main__":
    path = build()
    print(f"Built tangency backend: {path}")
