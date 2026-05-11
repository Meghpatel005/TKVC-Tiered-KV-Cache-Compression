"""Setup script for TKVC."""

from setuptools import setup, find_packages

setup(
    name="tkvc",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0",
        "numpy>=1.24",
        "psutil>=5.9",
    ],
    extras_require={
        "bench": ["matplotlib>=3.7"],
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "ruff>=0.1.0",
        ],
        "transformers": [
            "transformers>=4.36",
        ],
    },
    python_requires=">=3.10",
    author="AmSach",
    author_email="amansachan92905@gmail.com",
    description="Tiered KV Cache Compression",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    project_urls={"Upstream": "https://github.com/AmSach/kvquant"},
    license="MIT",
    keywords=[
        "llm",
        "quantization",
        "kv-cache",
        "inference",
        "compression",
        "edge-ai",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
