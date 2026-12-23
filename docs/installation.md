---
icon: lucide/download
title: Installing hapy
description: Install and configure hapy using pip within a dedicated Conda environment for HLA genetic association analysis in Python.
---

# Installation

We recommend installing hapy in a dedicated Conda environment to avoid dependency conflicts.

## Create a Conda environment

```bash
conda create -n hapy python=3.11
conda activate hapy
```

## Install hapy

hapy can be installed from PyPI using pip:

```bash
pip install hla-hapy
```

For survival analysis, install the optional dependencies:

```bash
pip install "hla-hapy[survival]"
```

## Verify installation

```python
import hapy as hp
```

## Update hapy

To update to the latest stable release:

```bash
pip install --upgrade hla-hapy
```

## Development version

For the latest development version, please visit the [GitHub repository](https://github.com/chuanfuyap/hla-analysis-py).