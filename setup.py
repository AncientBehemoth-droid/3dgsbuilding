"""Installs gaussbuild + fetches the upstream diff-gaussian-rasterization."""
from setuptools import setup, find_packages

# We do NOT vendor the rasterizer. Install it separately before `pip install -e .`:
#
#   git clone --recursive https://github.com/graphdeco-inria/diff-gaussian-rasterization
#   pip install --user ./diff-gaussian-rasterization
#
# That keeps us honest about what's ours vs. not.

setup(
    name="gaussbuild",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1", "numpy>=1.24", "scipy", "Pillow>=10",
        "plyfile", "tqdm",
    ],
)