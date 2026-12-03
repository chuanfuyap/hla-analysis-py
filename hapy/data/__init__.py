"""
Data preparation and management for HLA and immunogenetic
analyses.

This module provides utilities for importing, processing
and transforming HLA and genotype data into standardised
data structures for downstream statistical analyses.

The main functionalities include:

- Importing HLA allele calls, genotype probabilities and dosage data.
- Reading PLINK genotype and sample files.
- Building and managing HLA sequence reference panels.
- Resolving HLA allele nomenclature and resolution.
- Mapping HLA alleles to amino acid dosages.
- Constructing amino acid motifs and motif dosages.
- Identifying amino acid insertion motifs.
- Preparing data for statistical modelling.

The HLAdata class provides a unified data structure for
managing HLA alleles, amino acid residues and SNP genotypes.
"""

from hapy.data.io import *
from hapy.data.HLAdat import HLAdata
from hapy.data.plink import read_plink, read_genotype
from hapy.data.vcf import read_vcf

__all__ = ["model_dataframe", "insertion_motifs", "resolve_hla_resolution", "hla_dosage_to_aa", "dosage_aa_motif", "download_hla_inputs", "read_famfile", "read_bgl", "read_gprobs", "read_dosage", "read_plink", "read_genotype", "read_vcf", "HLAdata", "HLAReference", "HLAAlleleMapping", "build_hla_reference", "load_hla_reference", "available_hla_genes", "map_hla_alleles", "read_aa_dosage", "mapped_aa_motif"]

from .hla_reference import HLAReference, build_hla_reference, load_hla_reference, available_hla_genes
from .hla_mapping import HLAAlleleMapping, map_hla_alleles, read_aa_dosage, mapped_aa_motif

from .hla_download import download_hla_inputs

from .hla_dosage import hla_dosage_to_aa, dosage_aa_motif

from .hla_resolution import resolve_hla_resolution

from .insertion import insertion_motifs

from .model import model_dataframe
