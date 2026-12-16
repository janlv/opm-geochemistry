"""pip build of the Python package pygeochem (module pygeochem.project4py).

``pip install <repository>/python/package`` configures the repository's top-level CMake project
standalone (no OPM modules) and builds only the target project4py. The CMake path, which builds
the package next to the libraries and tests, uses setup.py.in instead.

Build options passed to CMake:

- ``BUILD_STANDALONE=ON``, ``ENABLE_OPM_INTEGRATION=OFF``: the core library GeoChem, no OPM.
- ``BUILD_PYTHON=ON``: the project4py target.
- ``BUILD_TESTING=OFF``: no Catch2 or ApprovalTests download.
- ``pybind11_DIR``: the pybind11 of this build's environment (pyproject.toml asks for 2.12 or
  later), so that CMake does not pick an older system pybind11. pybind11 before 2.12 does not
  support NumPy 2.

Extra CMake arguments can be given in the environment variable ``CMAKE_ARGS``. The package
version is the ``Version`` of dune.module.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

PACKAGE_DIR = Path(__file__).resolve().parent / "pygeochem"
MODULE_NAME = "pygeochem.project4py"


def _find_root_dir() -> Path:
    """The repository root: the nearest parent holding both CMakeLists.txt and dune.module."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "CMakeLists.txt").is_file() and (parent / "dune.module").is_file():
            return parent
    raise RuntimeError("Unable to locate the project root (CMakeLists.txt and dune.module)")


ROOT_DIR = _find_root_dir()


def _read_version() -> str:
    """The ``Version:`` entry of dune.module (e.g. 2026.04-pre, which pip reads as 2026.4rc0)."""
    text = (ROOT_DIR / "dune.module").read_text(encoding="utf-8")
    match = re.search(r"^Version:\s*(\S+)\s*$", text, flags=re.MULTILINE)
    if match is None:
        raise RuntimeError(f"No 'Version:' line in {ROOT_DIR / 'dune.module'}")
    return match.group(1)


def _pybind11_cmake_dir() -> str | None:
    """The CMake config directory of the pybind11 in this build's environment, if any."""
    try:
        import pybind11
    except ImportError:
        return None
    return pybind11.get_cmake_dir()


class CMakeExtension(Extension):
    """Setuptools extension that proxies the build to CMake."""

    def __init__(self, name: str) -> None:
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    """Invoke CMake to build the pybind11 extension."""

    def build_extension(self, ext: Extension) -> None:
        use_prebuilt = os.getenv("PYGEOCHEM_USE_PREBUILT")
        ext_fullpath = Path(self.get_ext_fullpath(ext.name))
        extdir = ext_fullpath.parent.resolve()
        extdir.mkdir(parents=True, exist_ok=True)

        if use_prebuilt:
            self._copy_prebuilt(extdir)
            return

        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)

        cfg = "Debug" if self.debug else "Release"

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DBUILD_STANDALONE=ON",
            "-DENABLE_OPM_INTEGRATION=OFF",
            "-DBUILD_PYTHON=ON",
            "-DBUILD_TESTING=OFF",
        ]
        pybind11_dir = _pybind11_cmake_dir()
        if pybind11_dir:
            cmake_args.append(f"-Dpybind11_DIR={pybind11_dir}")

        # Multi-config generators (e.g., Visual Studio) honour the per-config output directory.
        cmake_args.append(f"-DCMAKE_BUILD_TYPE={cfg}")
        cmake_args.append(f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cfg.upper()}={extdir}")

        cmake_args.extend(shlex.split(os.getenv("CMAKE_ARGS", "")))

        subprocess.check_call(["cmake", str(ROOT_DIR)] + cmake_args, cwd=build_temp)

        build_cmd = ["cmake", "--build", ".", "--target", "project4py", "--config", cfg]

        parallel_level = os.getenv("CMAKE_BUILD_PARALLEL_LEVEL")
        if not parallel_level:
            cpu_count = os.cpu_count()
            if cpu_count and cpu_count > 1:
                if sys.platform.startswith("win"):
                    build_cmd.extend(["--", f"/m:{cpu_count}"])
                else:
                    build_cmd.extend(["--", f"-j{cpu_count}"])

        subprocess.check_call(build_cmd, cwd=build_temp)

    @staticmethod
    def _copy_prebuilt(extdir: Path) -> None:
        """Copy a pre-built extension into the target directory."""
        prebuilt_dir = Path(
            os.getenv("PYGEOCHEM_PREBUILT_DIR", PACKAGE_DIR)
        ).resolve()
        candidates = list(prebuilt_dir.glob("project4py*.so")) + list(
            prebuilt_dir.glob("project4py*.pyd")
        )
        if not candidates:
            raise RuntimeError(
                f"No prebuilt project4py library found in {prebuilt_dir}"
            )

        extdir.mkdir(parents=True, exist_ok=True)
        # Copy the first match – there should only be one candidate.
        candidate = next(iter(candidates))
        shutil.copy2(candidate, extdir / candidate.name)


setup(
    name="pygeochem",
    version=_read_version(),
    description="Python bindings for the opm-geochemistry geochemical solver.",
    packages=["pygeochem"],
    python_requires=">=3.8",
    install_requires=["numpy"],
    ext_modules=[CMakeExtension(MODULE_NAME)],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
