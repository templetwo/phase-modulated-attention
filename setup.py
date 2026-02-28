from setuptools import setup, find_packages

setup(
    name="phase-modulated-attention",
    version="0.1.0",
    description="Phase-Modulated Attention: Kuramoto oscillators in attention weights",
    author="Anthony J Vasquez Sr",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24.0",
        "tiktoken>=0.5.0",
        "scipy>=1.11.0",
    ],
    extras_require={
        "data": ["datasets>=2.14.0"],
        "dev": ["pytest>=7.0", "pytest-timeout>=2.1"],
    },
)
