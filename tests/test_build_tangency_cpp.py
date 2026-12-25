"""Tests for the C++ backend build script."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("setuptools")

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_tangency_cpp.py"

# A minimal library with the metadata functions that the build script probes.
_STUB_SOURCE = """
#ifdef _WIN32
#define STUB_EXPORT extern "C" __declspec(dllexport)
#else
#define STUB_EXPORT extern "C"
#endif

STUB_EXPORT const char* tangency_backend_version() { return TANGENCY_VERSION; }
STUB_EXPORT const char* tangency_linalg_kind() { return "internal"; }
"""


@pytest.fixture
def build_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the build script and let it build a stub library in ``tmp_path``."""
    spec = importlib.util.spec_from_file_location("_build_tangency_cpp", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    source = tmp_path / f"{module._LIB_NAME}.cpp"
    source.write_text(_STUB_SOURCE)
    monkeypatch.setattr(module, "_source_path", lambda: source)
    monkeypatch.setenv("ELLPHI_USE_EIGEN", "0")
    monkeypatch.chdir(tmp_path)
    return module


def _set_version(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, version: str
) -> None:
    monkeypatch.setattr(module, "_project_version", lambda: version)


def test_repeated_builds_in_one_process(
    build_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every version change replaces the existing library.

    A probe that loads the library in this process breaks this in two ways:
    on Windows the second build cannot link over the locked DLL (LNK1104,
    issue #123), and on Linux the third build trusts the metadata of the first
    library.
    """
    for version, other in (
        ("version-a", "version-b"),
        ("version-b", "version-a"),
        ("version-a", "version-b"),
    ):
        _set_version(monkeypatch, build_script, version)
        content = build_script.build().read_bytes()
        assert version.encode() in content
        assert other.encode() not in content


def test_up_to_date_library_is_probed_and_kept(
    build_script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_version(monkeypatch, build_script, "version-a")
    output = build_script.build()
    # The probe must not import modules from the working directory.
    (tmp_path / "ctypes.py").write_text("raise RuntimeError('shadowed')\n")
    metadata = build_script._existing_library_metadata(output)
    assert metadata == ("version-a", "internal")

    def fail() -> None:
        raise AssertionError("an up-to-date library must not be rebuilt")

    monkeypatch.setattr(build_script, "_TangencyExtension", fail)
    assert build_script.build() == output


def test_missing_or_unloadable_library_has_no_metadata(
    build_script: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / f"broken{build_script._library_suffix()}"
    assert build_script._existing_library_metadata(path) == (None, None)
    path.write_bytes(b"not a shared library")
    assert build_script._existing_library_metadata(path) == (None, None)
