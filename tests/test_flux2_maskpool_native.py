"""Pytest wrapper that extracts the production flux2_maskpool.hpp directly from
patches/sd-cpp-flux2-maskpool.patch, compiles tests/test_flux2_maskpool_native.cpp
with C++17, and executes the native regression suite."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_PATH = REPO_ROOT / "patches" / "sd-cpp-flux2-maskpool.patch"
CPP_TEST_PATH = REPO_ROOT / "tests" / "test_flux2_maskpool_native.cpp"


def _extract_new_file_from_patch(patch_path: Path, target_relpath: str) -> str:
    lines = patch_path.read_text(encoding="utf-8").splitlines()
    header = f"diff --git a/{target_relpath} b/{target_relpath}"
    in_section = False
    in_hunk = False
    extracted: list[str] = []
    for line in lines:
        if line.startswith("diff --git "):
            if in_section:
                break
            in_section = line == header
            in_hunk = False
            continue
        if not in_section:
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if in_hunk and line.startswith("+") and not line.startswith("+++"):
            extracted.append(line[1:])
    if not extracted:
        raise AssertionError(f"Could not extract {target_relpath} from {patch_path}")
    return "\n".join(extracted) + "\n"


def test_flux2_maskpool_native_cpp_regression_suite(tmp_path: Path):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No C++17 compiler (g++/clang++) available in PATH")

    hdr_src = _extract_new_file_from_patch(PATCH_PATH, "src/model/diffusion/flux2_maskpool.hpp")
    hdr_path = tmp_path / "flux2_maskpool.hpp"
    hdr_path.write_text(hdr_src, encoding="utf-8")

    exe_path = tmp_path / "test_flux2_maskpool_native"
    compile_res = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{tmp_path}", str(CPP_TEST_PATH), "-o", str(exe_path)],
        capture_output=True,
        text=True,
    )
    assert compile_res.returncode == 0, f"C++ compile failed:\n{compile_res.stderr}"

    run_res = subprocess.run([str(exe_path)], capture_output=True, text=True)
    assert run_res.returncode == 0, f"Native C++ tests failed:\n{run_res.stdout}\n{run_res.stderr}"
    assert "All FLUX.2 MaskPool native C++ regression tests passed." in run_res.stdout
