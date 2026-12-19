"""Builds the C++ control plane (csrc/) into minivllm._lt_core.

    pip install -e .                        # editable install, compiles the extension
    python setup.py build_ext --inplace     # or just build the extension next to the sources
"""
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext = Pybind11Extension(
    "minivllm._lt_core",
    ["csrc/bindings.cpp"],
    include_dirs=["csrc/include"],
    cxx_std=17,
)
# MSVC on a non-UTF-8 code page misreads the sources' em dashes.
ext.extra_compile_args += ["/utf-8"] if __import__("sys").platform == "win32" else []

setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
