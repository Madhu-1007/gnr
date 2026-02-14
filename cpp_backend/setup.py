from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        "cpp_conv",
        ["conv.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=["-O3"]
    ),
]

setup(
    name="cpp_conv",
    ext_modules=ext_modules,
)
