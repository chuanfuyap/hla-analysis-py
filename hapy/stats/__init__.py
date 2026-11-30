"""
Statistical analysis of HLA and immunogenetic variation.

This module provides a unified framework for association
testing, conditional fine-mapping, interaction analysis,
survival analysis and linkage disequilibrium estimation.

The main analytical capabilities include:

- Association analysis using linear and logistic regression.
- HLA amino acid and motif association analysis.
- Stepwise conditional association analysis.
- Comparison of amino acid positions and motifs.
- Genetic interaction analysis.
- Survival analysis using Cox proportional hazards models.
- Linkage disequilibrium analysis.

Configuration classes and filtering utilities are provided
to support flexible and consistent statistical analyses.
"""

from .api import analyse, analyse_many, interaction, interaction_many, survival
from .stepwise import stepwise
from .compare import compare_positions, compare_positions_motif
from .motif import analyse_motif, expand_motif
from .ld import LD
from .types import StandardConfig, InteractionConfig, SurvivalConfig
from . import filters as filters

__all__ = [
    "analyse",
    "analyse_motif",
    "expand_motif",
    "stepwise",
    "compare_positions",
    "compare_positions_motif",
    "LD",
    "analyse_many",
    "interaction",
    "interaction_many",
    "survival",
    "StandardConfig",
    "InteractionConfig",
    "SurvivalConfig",
    "filters",
]