"""Shared preparation for within-gene motif models."""
from functools import partial

import pandas as pd


class _MotifBuilder:
    """Carry per-analysis QC options through both thread and process workers."""
    def __init__(self, builder, qc_options):
        self.builder = builder
        self.qc_options = qc_options

    @property
    def func(self):
        return self.builder.func

    def __call__(self, **kwargs):
        return self.builder(**kwargs)


def _choose_motif_builder(hladat, reference, index, *, simple_qc=True, maf_filter=None):
    """Choose one established builder for the whole search, with per-run caches."""
    from copy import copy
    from ..data.hla_mapping import mapped_aa_motif
    from ..data.hla_dosage import dosage_aa_motif
    from ..data.hla_reference import HLAReference, load_hla_reference

    options = (simple_qc, maf_filter)
    mapping = getattr(hladat, "hla_mapping", None)
    if mapping is not None:
        mapping = copy(mapping)
        mapping.motif_cache = dict(mapping.motif_cache)
        builder = partial(mapped_aa_motif, mapping, output="dataframe",
                          simpleQC=False, verbose=False)
        return _MotifBuilder(builder, options)
    if reference is None:
        raise ValueError("Motif selection requires a stored allele mapping or HLA dosages and reference.")
    reference = reference if isinstance(reference, HLAReference) else load_hla_reference(reference)
    reference = copy(reference)
    reference._resolved = dict(reference._resolved)
    reference._motif_rows = {}
    if not hasattr(hladat, "HLA") or hladat.type != "softcall":
        raise ValueError("Load the original softcall HLA block in hladat; "
                         "AA dosages alone cannot recover phase.")
    if not isinstance(hladat.HLA.data, pd.DataFrame):
        raise TypeError("hladat.HLA.data must be a DataFrame with alleles on rows and samples on columns.")
    dosage = hladat.HLA.data.copy()
    dosage.columns = dosage.columns.astype(str)
    if not dosage.columns.is_unique:
        raise ValueError("HLA dosage sample IDs must be unique.")
    dosage = dosage.reindex(columns=index)
    builder = partial(dosage_aa_motif, dosage, reference, output="dataframe",
                      simpleQC=False, verbose=False)
    return _MotifBuilder(builder, options)


def _build_motifs(builder, gene, positions, index):
    """Keep observed groups and their allele assignments, before reference dropping."""
    df = builder(gene=gene, positions=positions).reindex(index)
    observed = df.sum(axis=0, min_count=1).gt(0)
    df = df.loc[:, observed].copy()
    simple_qc, maf_filter = getattr(builder, "qc_options", (False, None))
    if not simple_qc and maf_filter is None:
        return df.dropna()
    return filter_motifs(df.dropna(), simple_qc=simple_qc, maf_filter=maf_filter)


def _get_motif_parents(old_motifs, new_motifs):
    """An expanded group must refine exactly one existing allele group."""
    old_groups = old_motifs.attrs["allele_groups"]
    parent_by_allele = {allele: motif for motif, alleles in old_groups.items() for allele in alleles}
    parents = {}
    for motif in new_motifs:
        alleles = new_motifs.attrs["allele_groups"][motif]
        assigned = {parent_by_allele.get(allele) for allele in alleles}
        if len(assigned) != 1 or None in assigned:
            return None
        parent = next(iter(assigned))
        if parent not in old_motifs:
            return None
        parents[motif] = parent
    return parents


def _motif_genotype(df, prefix):
    """Drop the reference motif and name predictors using their motif sequences."""
    columns = [c for c in df if c != df.attrs["reference"]]
    names = {c: f"{prefix}_{c}" for c in columns}
    geno = df[columns].rename(columns=names)
    return geno, {names[c]: c for c in columns}


def _initial_motifs(builder, gene, positions, index):
    """Build a starting motif, keeping the reference consistent as positions are added."""
    old_motifs = None
    # Keep the same reference choices when continuing a previous search.
    # Only prefixes of the supplied conditions are built; no selection scans run.
    for length in range(1, len(positions) + 1):
        motifs = _build_motifs(builder, gene, positions[:length], index)
        if len(motifs.columns) < 2:
            raise ValueError("Selected positions have insufficient motif variation.")
        if old_motifs is None:
            reference_motif = motifs.sum().idxmax()
        else:
            parents = _get_motif_parents(old_motifs, motifs)
            children = [] if parents is None else [c for c, parent in parents.items()
                if parent == old_motifs.attrs["reference"]]
            if not children:
                raise ValueError("Cannot keep the reference consistent across the supplied motif positions.")
            reference_motif = motifs[children].sum().idxmax()
        motifs.attrs["reference"] = reference_motif
        old_motifs = motifs
        index = motifs.index

    return old_motifs



def filter_motifs(df, *, simple_qc=True, maf_filter=None):
    """Filter motif groups and exclude carriers of any failing group.

    Carriage requires dosage >= 1, including summed fractional contributions
    from HLA alleles sharing a motif. Thresholds are evaluated once before
    carrier exclusion; counts are not repeatedly filtered after exclusion.
    """
    from ..data.HLAdat import _qc_count, _qc_prob

    if maf_filter is not None:
        retained = _qc_prob(df.T, maf_filter, preserve_missing=True).index
    elif simple_qc:
        retained = _qc_count(df.T).index
    else:
        retained = df.columns
    keep = df.columns.isin(retained)
    excluded = df.loc[:, ~keep].ge(1).any(axis=1)
    result = df.loc[~excluded, keep].copy()
    # Unobserved groups cannot supply a reference after carrier exclusion.
    result = result.loc[:, result.sum(axis=0, min_count=1).gt(0)].copy()
    result.attrs["qc_excluded_samples"] = tuple(df.index[excluded])
    return result
