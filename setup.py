import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="causing",
    version="2.5.4",
    author="Dr. Holger Bartel",
    author_email="holger.bartel@realrate.ai",
    description="Causal interpretation of equation systems: individual total and mediation effects as colored graphs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/realrate/Causing",
    project_urls={
        "Source": "https://github.com/realrate/Causing",
        "Issues": "https://github.com/realrate/Causing/issues",
        "Changelog": "https://github.com/realrate/Causing/releases",
        "Paper": "https://doi.org/10.13140/RG.2.2.31524.83848",
        "Video": "https://youtu.be/GJLsjSZOk2w",
    },
    keywords=[
        "causal inference",
        "causality",
        "mediation analysis",
        "explainable ai",
        "xai",
        "structural equation model",
        "structural causal model",
        "dag",
        "sympy",
        "graphviz",
    ],
    packages=setuptools.find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    install_requires=[
        # Lower-bound floors only: the previous `~=` upper caps blocked numpy 2 /
        # pandas 2+ / networkx 3 and made Python 3.14 impossible (no pandas 1.x cp314
        # wheels). Verified numerically equivalent across the stack jump — see
        # https://github.com/realrate/RealRate-Private/issues/2098
        "numpy>=1.23",
        "pandas>=1.3",
        "scipy>=1.9",
        "sympy>=1.5",
        "networkx>=2.7",
    ],
    extras_require={
        "dev": ["pre-commit"],
    },
    python_requires=">=3.9",
    setup_requires=["wheel"],
)
