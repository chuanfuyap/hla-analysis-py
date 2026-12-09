"""
Public API for hapy.stats.

This module provides stable entrypoints for:
- standard association tests (linear/logit): analyse(...)
- interaction tests (linear/logit): interaction(...)
- survival tests (Cox PH): survival(...)

Analysis functions return result DataFrames; analyse_many and interaction_many
return dictionaries of result DataFrames keyed by phenotype name.
"""

from __future__ import annotations
import pandas as pd

from .types import StandardConfig, InteractionConfig, SurvivalConfig
from .runners.standard_runner import run_standard, run_standard_many
from .runners.interaction_runner import run_interaction, run_interaction_many

from .adapters.aa import AAAdapter
from .adapters.hla import HLAAdapter
from .adapters.snp import SNPAdapter

_KIND_MAP = {"AA": AAAdapter, "HLA": HLAAdapter, "SNP": SNPAdapter}


def analyse(
    hladat,
    config: StandardConfig,
    *,
    simple_qc=True,
    maf_filter=None,
    kind: str,
    famfile: pd.DataFrame=None,
    covar=None,
    y=None,
    variant_filter=None,
    condition_on: str | list[str] | None = None,
    residue: bool = False,
    verbose: bool = True,
    use_progress_bar: bool = False,
    print_every: int = 100,
) -> pd.DataFrame:
    """
    Run standard (single-block) association testing for AA/HLA/SNP.

    Parameters
    ----------
    simple_qc : bool, default True
        Apply count QC once before fitting: MAC >= 10 for HLA/SNP,
        or own count >= 10 for AA residues and motifs.
    maf_filter : float or None, default None
        Frequency threshold as a fraction (0.005 means 0.5%).
        Replaces count QC when supplied.
    hladat : HLAdata
        Your HLAdat object containing genotype blocks (AA/HLA/SNP) and corresponding info.
    famfile : pandas.DataFrame or None, default None
        PLINK Fam file imported with read_famfile:
        - IID: sample identifier
        - PHENO: phenotype (if y is not provided). Binary PLINK-style {1,2} is auto-recoded to {0,1}.
    config : StandardConfig
        StandardConfig specifying model type ("linear" or "logit") and parallel settings.
    kind : {'AA', 'HLA', 'SNP'}
        Which genotype block to analyse. Must be one of: "AA", "HLA", "SNP".
    covar : pandas.DataFrame, str, pathlib.Path or None, default None
        Optional covariate table:
        - pandas DataFrame indexed by IID, or
        - str path to a CSV with IID as its index (index_col=0).
        Covariates may be numeric and/or categorical strings.
    y : pandas.Series, array-like or None
        Optional phenotype override:
        - None: use famfile.PHENO
        - pandas Series indexed by IID
        - array-like aligned to famfile row order
    variant_filter : callable or None, default None
        Optional callable(ctx)->bool that can drop variants before fitting.
        Context schema is documented in hapy.stats.filters.
    condition_on : str, sequence of str or None, default None
        Optional variant input for conditional analysis
        For AA analysis, use only the the variant name up to the genomic position, e.g. "AA_DRB1_11_32552129"
    residue : bool, default False
        For kind="AA", append residue one-vs-rest tests, including the QC-passing
        reference residue when available. Position-level results are retained.
    verbose : bool, default True
        If True, prints progress messages with flush=True.
    use_progress_bar : bool, default False
        If True, uses tqdm progress bar if tqdm is installed; otherwise falls back to periodic prints.
    print_every : int, default 100
        If tqdm is not used, print a progress update every N completed variants.

    Returns
    -------
    pandas.DataFrame
        One row per tested variant (position/allele depending on kind), including:
        - variant meta fields (GENE/POS/etc when available)
        - QC fields: N_missing_Y, N_dropped_other, N_used, N_case, N_control
        - frequency fields: MAF / HLA_AF / AA_AF
        - model fields: Beta/StdErr/CI/Statistic

    Notes
    -----
    Frequencies (MAF/AF/counts) are computed on the FINAL modelling sample set (after dropping missingness).
    """
    if kind not in _KIND_MAP:
        raise ValueError(f"Unknown kind={kind}. Must be one of {sorted(_KIND_MAP.keys())}")
    
    if not hasattr(hladat, kind):
        raise ValueError(f"{kind} not loaded. Please read the file type into HLAdat object.")

    if residue and kind != "AA":
        raise ValueError("residue=True is only supported for kind='AA'.")

    adapter = _KIND_MAP[kind]
    return run_standard(
        adapter,
        hladat,
        config,
        famfile,
        covar=covar,
        y=y,
        variant_filter=variant_filter,
        condition_on=condition_on,
        residue=residue,
        verbose=verbose,
        use_progress_bar=use_progress_bar,
        print_every=print_every, simple_qc=simple_qc, maf_filter=maf_filter)

def analyse_many(
    hladat,
    config: StandardConfig,
    *,
    simple_qc=True,
    maf_filter=None,
    kind: str,
    phenotypes: pd.DataFrame,
    famfile: pd.DataFrame = None,
    covar=None,
    variant_filter=None,
    condition_on: str | list[str] | None = None,
    verbose: bool = True,
    use_progress_bar: bool = False,
    print_every: int = 100,
) -> dict[str, pd.DataFrame]:
    """Run standard association analysis separately for multiple phenotype columns.
    Each phenotype uses its own complete-case samples and genotype QC.

    Parameters
    ----------
    simple_qc : bool, default True
        Apply count QC once before fitting: MAC >= 10 for HLA/SNP,
        or own count >= 10 for AA residues and motifs.
    maf_filter : float or None, default None
        Frequency threshold as a fraction (0.005 means 0.5%).
        Replaces count QC when supplied.
    hladat : HLAdata
        Your HLAdat object containing genotype blocks (AA/HLA/SNP) and corresponding info.
    config : StandardConfig
        StandardConfig specifying model type ("linear" or "logit") and parallel settings.
    kind : {'AA', 'HLA', 'SNP'}
        Which genotype block to analyse. Must be one of: "AA", "HLA", "SNP".
    phenotypes : pandas.DataFrame
        Nonempty table indexed by unique sample IIDs. Each uniquely named,
        nonblank string column is one phenotype and becomes a result dict key.
        Missing samples and PLINK {1, 2} recoding are handled separately
        for each phenotype.
    famfile : pandas.DataFrame or None, default None
        PLINK Fam file imported with read_famfile:
        - IID: sample identifier
        - PHENO: phenotype (if y is not provided). Binary PLINK-style {1,2} is auto-recoded to {0,1}.
    covar : pandas.DataFrame, str, pathlib.Path or None, default None
        Optional covariate table:
        - pandas DataFrame indexed by IID, or
        - str path to a CSV with IID as its index (index_col=0).
        Covariates may be numeric and/or categorical strings.
    variant_filter : callable or None, default None
        Callable(ctx)->bool, applied within each phenotype analysis.
        False omits that variant from the corresponding output.
        Conditioning variants are not filtered. Context schema: hapy.stats.filters
    condition_on : str, sequence of str or None, default None
        Optional variant input for conditional analysis
        For AA analysis, use only the the variant name up to the genomic position, e.g. "AA_DRB1_11_32552129"
    verbose : bool, default True
        If True, prints progress messages with flush=True.
    use_progress_bar : bool, default False
        If True, uses tqdm progress bar if tqdm is installed; otherwise falls back to periodic prints.
    print_every : int, default 100
        If tqdm is not used, print a progress update every N completed variants.

    Returns
    -------
    dict[str, pandas.DataFrame]
        One independent result table per phenotype, in input column order.
        Each uses its own samples, QC and P-values.

    Notes
    -----
    All phenotypes share config; use separate calls for different model types.

    Storage memory grows with the number of result tables.

    Examples
    --------
    >>> results = analyse_many(
    ...     hladat, config, kind='AA',
    ...     phenotypes=phenotypes[['T1D', 'RA', 'IBD']], covar=covar)
    >>> ra_results = results['RA']
    >>> for name, result in results.items():
    ...     result.to_csv(f'output.{name}.txt', sep='\\t', index=False)
    """
    if kind not in _KIND_MAP:
        raise ValueError(
            f"Unknown kind={kind}. Must be one of {sorted(_KIND_MAP)}"
        )

    if not hasattr(hladat, kind):
        raise ValueError(f"{kind} not loaded.")

    adapter = _KIND_MAP[kind]
    return run_standard_many(
        adapter,
        hladat,
        config,
        phenotypes=phenotypes,
        famfile=famfile,
        covar=covar,
        variant_filter=variant_filter,
        condition_on=condition_on,
        verbose=verbose,
        use_progress_bar=use_progress_bar,
        print_every=print_every, simple_qc=simple_qc, maf_filter=maf_filter)


def _interaction_adapters(hladat, config, kind, partner_kind, residue,
                          cov_block_cols, partner_data):
    """Check interaction block choices and return their existing adapters."""
    if residue and config.mode != "pairwise":
        raise ValueError("residue=True requires mode='pairwise'.")
    if residue and kind != "AA" and partner_kind != "AA":
        raise ValueError("residue=True requires AA on at least one interaction side.")

    if not hasattr(hladat, kind):
        raise ValueError(f"{kind} not loaded. Please read the file type into HLAdat object.")

    if kind not in _KIND_MAP:
        raise ValueError(f"Unknown kind={kind}. Must be one of {sorted(_KIND_MAP.keys())}")

    allowed_b = sorted(list(_KIND_MAP.keys()) + ["COV", "DF"])
    if partner_kind not in allowed_b:
        raise ValueError(f"Unknown partner_kind={partner_kind}. Must be one of {allowed_b}")

    if partner_kind == "COV":
        if cov_block_cols is None:
            raise ValueError("partner_kind='COV' requires cov_block_cols.")
        if partner_data is not None:
            raise ValueError("partner_data is only used when partner_kind='DF'.")

    if partner_kind == "DF":
        if partner_data is None:
            raise ValueError("partner_kind='DF' requires partner_data.")
        if cov_block_cols is not None:
            raise ValueError("cov_block_cols is only used when partner_kind='COV'.")

    adapter_a = _KIND_MAP[kind]
    adapter_b = _KIND_MAP[partner_kind] if partner_kind in _KIND_MAP else None  # None for COV/DF

    return adapter_a, adapter_b


def interaction(
    hladat,
    config: InteractionConfig,
    *,
    simple_qc=True,
    maf_filter=None,
    kind: str,
    partner_kind: str,
    famfile: pd.DataFrame=None,
    covar=None,
    y=None,
    variant_filter=None,
    pair_filter=None,
    cov_block_cols: list[str] | None = None,
    baseline_covar_cols: list[str] | None = None,
    partner_data: pd.DataFrame | None = None,
    condition_on=None,
    residue: bool = False,
    verbose: bool = True,
    use_progress_bar: bool = False,
    print_every: int = 500,
) -> pd.DataFrame:
    """
    Run interaction testing between two blocks.

    Parameters
    ----------
    simple_qc : bool, default True
        Apply count QC once before fitting: MAC >= 10 for HLA/SNP,
        or own count >= 10 for AA residues and motifs.
    maf_filter : float or None, default None
        Frequency threshold as a fraction (0.005 means 0.5%).
        Replaces count QC when supplied.
    hladat : HLAdata
        Your HLAdat object containing genotype blocks (AA/HLA/SNP) and corresponding info.
    famfile : pandas.DataFrame or None, default None
        PLINK Fam file imported with read_famfile:
        - IID: sample identifier
        - PHENO: phenotype (if y is not provided). Binary PLINK-style {1,2} is auto-recoded to {0,1}.
    covar : pandas.DataFrame, str, pathlib.Path or None, default None
        Optional covariate table:
        - pandas DataFrame indexed by IID, or
        - str path to a CSV with IID as its index (index_col=0).
        Covariates may be numeric and/or categorical strings.
    y : pandas.Series, array-like or None
        Same meaning as analyse(...).
    config : InteractionConfig
        InteractionConfig with model_type and mode, plus parallel settings.
    kind, partner_kind : str
        Block types.
    variant_filter : callable or None
        Optional callable(ctx)->bool selecting A-side variants before building
        genotype blocks. Context contains analysis="interaction", side="A",
        kind, variant_id, reader metadata and geno_cols=[]. Reuse standard
        ID/gene filter helpers. Conditioning variants remain available.
    pair_filter : callable or None
        Optional callable(ctx)->bool for dropping specific A/B pairs or columns.
        Context schema is documented in hapy.stats.filters.
    cov_block_cols : list[str] or None
        Required if partner_kind="COV". These covariate columns are treated as block B features.
    baseline_covar_cols : list[str] or None
        Optional list of covariate columns to always include as baseline adjustment.
        If omitted:
          - when partner_kind not in {"COV"}: baseline = all covar columns
          - when partner_kind == "COV": baseline = all covar columns except the current tested partner
        (For partner_kind="DF", baseline defaults to all covar columns.)
    partner_data : pandas.DataFrame or None
        Required if partner_kind="DF".
        IID-indexed dataframe (index must match famfile IID / modelling IID set).
        Columns are treated as block B features (each column interacts with each A column in pairwise mode).
    condition_on : str, sequence of str or None
        Optional A-side same-kind variant id or list of variant ids to include as conditioning covariates.
        Any tested task whose A-side variant is in this set is not modeled.
    residue : bool, default False
        Include QC-passing reference AA residue interactions. Only supported
        in config.mode="pairwise", with AA on at least one side.
    verbose : bool, default True
        Progress reporting controls.
    use_progress_bar : bool, default False
        Progress reporting controls.
    print_every : int, default 500
        Progress reporting controls.

    Returns
    -------
    pandas.DataFrame
        Pairwise mode: one row per (A_col, B_col) test.
        Omnibus mode: one row per (partner_col, AA_block_variant) test.

    Notes
    -----
    **Supported blocks**

    - kind: "AA" | "HLA" | "SNP"
    - partner_kind: "AA" | "HLA" | "SNP" | "COV" | "DF"

    Where:
    - partner_kind="COV" uses covariate columns as block B features (cov_block_cols required)
    - partner_kind="DF"  uses an external IID-indexed dataframe as block B features (partner_data required)

    **Interaction modes**

    - mode="pairwise":
        Tests each feature column from A against each feature column from B:
          Base: Y ~ baseline_covars + A + B
          Alt:  Base + A:B
        Returns the signed interaction coefficient in Beta, with P-value and StdErr.

    - mode="one_vs_block_omnibus":
        Tests an omnibus interaction between an partner feature and an AA multi-column block:
          Null: Y ~ baseline_covars + partner + AA_block
          Alt:  Null + sum(partner:AA_block_j)
        IMPORTANT RULE: This mode is only supported when AA is one of the blocks
        (regardless of whether AA is on A or B). The partner side may be genotypes, COV, or DF.

    **Conditional A-side adjustment**

    - condition_on:
        Optional same-kind A-side variant(s) to add to the covariate dataframe as adjustment terms.
        These are built using the same adapter as A.
        Any task whose tested A variant is itself listed in condition_on is skipped entirely.
    """
    adapter_a, adapter_b = _interaction_adapters(
        hladat, config, kind, partner_kind, residue, cov_block_cols, partner_data)
    return run_interaction(
        adapter_a=adapter_a,
        adapter_b=adapter_b,
        hladat=hladat,
        famfile=famfile,
        config=config,
        kind=kind,
        partner_kind=partner_kind,
        covar=covar,
        y=y,
        variant_filter=variant_filter,
        pair_filter=pair_filter,
        cov_block_cols=cov_block_cols,
        baseline_covar_cols=baseline_covar_cols,
        partner_data=partner_data,
        condition_on=condition_on,
        residue=residue,
        verbose=verbose,
        use_progress_bar=use_progress_bar,
        print_every=print_every, simple_qc=simple_qc, maf_filter=maf_filter)


def interaction_many(
    hladat,
    config: InteractionConfig,
    *,
    simple_qc=True,
    maf_filter=None,
    kind: str,
    partner_kind: str,
    phenotypes: pd.DataFrame,
    famfile: pd.DataFrame=None,
    covar=None,
    variant_filter=None,
    pair_filter=None,
    cov_block_cols: list[str] | None = None,
    baseline_covar_cols: list[str] | None = None,
    partner_data: pd.DataFrame | None = None,
    condition_on=None,
    residue: bool = False,
    verbose: bool = True,
    use_progress_bar: bool = False,
    print_every: int = 500,
) -> dict[str, pd.DataFrame]:
    """
    Run the same interaction model separately for each phenotype column.

    Parameters
    ----------
    simple_qc : bool, default True
        Apply count QC once before fitting: MAC >= 10 for HLA/SNP,
        or own count >= 10 for AA residues and motifs.
    maf_filter : float or None, default None
        Frequency threshold as a fraction (0.005 means 0.5%).
        Replaces count QC when supplied.
    hladat : HLAdata
        Your HLAdat object containing genotype blocks (AA/HLA/SNP) and corresponding info.
    famfile : pandas.DataFrame or None, default None
        PLINK Fam file imported with read_famfile:
        - IID: sample identifier
        - PHENO: phenotype (if y is not provided). Binary PLINK-style {1,2} is auto-recoded to {0,1}.
    covar : pandas.DataFrame, str, pathlib.Path or None, default None
        Optional covariate table:
        - pandas DataFrame indexed by IID, or
        - str path to a CSV with IID as its index (index_col=0).
        Covariates may be numeric and/or categorical strings.
    phenotypes : pandas.DataFrame
        Nonempty table indexed by unique sample IIDs. Each uniquely named,
        nonblank string column is one phenotype and becomes a result dict key.
        Missing samples and PLINK {1, 2} recoding are handled separately
        for each phenotype.
    config : InteractionConfig
        InteractionConfig with model_type and mode, plus parallel settings.
    kind, partner_kind : str
        Block types.
    variant_filter : callable or None
        Optional callable(ctx)->bool selecting A-side variants before building
        genotype blocks. Context contains analysis="interaction", side="A",
        kind, variant_id, reader metadata and geno_cols=[]. Reuse standard
        ID/gene filter helpers. Conditioning variants remain available.
    pair_filter : callable or None
        Optional callable(ctx)->bool for dropping specific A/B pairs or columns.
        Context schema is documented in hapy.stats.filters.
    cov_block_cols : list[str] or None
        Required if partner_kind="COV". These covariate columns are treated as block B features.
    baseline_covar_cols : list[str] or None
        Optional list of covariate columns to always include as baseline adjustment.
        If omitted:
          - when partner_kind not in {"COV"}: baseline = all covar columns
          - when partner_kind == "COV": baseline = all covar columns except the current tested partner
        (For partner_kind="DF", baseline defaults to all covar columns.)
    partner_data : pandas.DataFrame or None
        Required if partner_kind="DF".
        IID-indexed dataframe (index must match famfile IID / modelling IID set).
        Columns are treated as block B features (each column interacts with each A column in pairwise mode).
    condition_on : str, sequence of str or None
        Optional A-side same-kind variant id or list of variant ids to include as conditioning covariates.
        Any tested task whose A-side variant is in this set is not modeled.
    residue : bool, default False
        Include QC-passing reference AA residue interactions. Only supported
        in config.mode="pairwise", with AA on at least one side.
    verbose : bool, default True
        Progress reporting controls.
    use_progress_bar : bool, default False
        Progress reporting controls.
    print_every : int, default 500
        Progress reporting controls.

    Returns
    -------
    dict[str, pandas.DataFrame]
        One independent result table per phenotype, in input column order.
        Each uses its own complete-case samples, QC and interaction statistics.
        No files are written automatically.

    Notes
    -----
    Each phenotype uses the existing single-phenotype interaction analysis.

    Examples
    --------
    >>> results = interaction_many(
    ...     hladat, config, kind="AA", partner_kind="COV",
    ...     phenotypes=phenotypes, covar=covar, cov_block_cols=["exposure"])
    >>> for name, result in results.items():
    ...     result.to_csv(f"output.{name}.txt", sep="\\t", index=False)
    """
    adapter_a, adapter_b = _interaction_adapters(
        hladat, config, kind, partner_kind, residue, cov_block_cols, partner_data)
    return run_interaction_many(
        adapter_a=adapter_a,
        adapter_b=adapter_b,
        hladat=hladat,
        famfile=famfile,
        config=config,
        kind=kind,
        partner_kind=partner_kind,
        covar=covar,
        phenotypes=phenotypes,
        variant_filter=variant_filter,
        pair_filter=pair_filter,
        cov_block_cols=cov_block_cols,
        baseline_covar_cols=baseline_covar_cols,
        partner_data=partner_data,
        condition_on=condition_on,
        residue=residue,
        verbose=verbose,
        use_progress_bar=use_progress_bar,
        print_every=print_every, simple_qc=simple_qc, maf_filter=maf_filter)


def survival(
    hladat,
    famfile: pd.DataFrame,
    config: SurvivalConfig,
    *,
    simple_qc=True,
    maf_filter=None,
    kind: str,
    event_time: pd.DataFrame,
    covar=None,
    dynamic_covar: pd.DataFrame | None = None,
    variant_filter=None,
    verbose: bool = True,
    use_progress_bar: bool = False,
    print_every: int = 100,
) -> pd.DataFrame:
    """
    Run Cox proportional hazards survival analysis for AA/HLA/SNP.

    Parameters
    ----------
    simple_qc : bool, default True
        Apply count QC once before fitting: MAC >= 10 for HLA/SNP,
        or own count >= 10 for AA residues and motifs.
    maf_filter : float or None, default None
        Frequency threshold as a fraction (0.005 means 0.5%).
        Replaces count QC when supplied.
    hladat : HLAdata
        HLAdat genotype object.
    famfile : pandas.DataFrame
        Sample table containing at least IID. (PHENO is not used by survival.)
    config : SurvivalConfig
        SurvivalConfig specifying parallel settings.
    kind : str
        "AA" | "HLA" | "SNP"
    event_time : pandas.DataFrame
        DataFrame containing survival endpoints with columns:
        - sample_id: matches famfile.IID
        - time: duration
        - event: 1 if event occurred, 0 if censored
        Exactly one endpoint row per sample; time must be positive.
    covar : pandas.DataFrame, str, pathlib.Path or None
        Optional static covariates indexed by IID (or CSV path).
        Categorical covariates are one-hot encoded automatically (drop_first=True).
    dynamic_covar : pandas.DataFrame or None
        Optional time-varying covariates DataFrame with columns including:
        - sample_id
        - time
        plus covariate columns.
        Each time is a covariate change time; include baseline values at time zero.
        Values carry forward into start/stop intervals fitted with CoxTimeVaryingFitter.
        Missing update cells mean no change. Samples missing a baseline dynamic
        value are excluded. Updates at/after the endpoint are ignored.
    variant_filter : callable or None
        Optional callable(ctx)->bool to skip variants.
    verbose : bool, default True
        Progress reporting controls.
    use_progress_bar : bool, default False
        Progress reporting controls.
    print_every : int, default 100
        Progress reporting controls.

    Returns
    -------
    pandas.DataFrame
        One row per variant with:
        - QC: N_dropped_na, N_used, N_event, N_censored
        - frequency summaries computed on final modelling rows
        - survival stats: P-value, HR, StdErr, CI-lower, CI-upper
        - P-value is the omnibus LR test for multi-column genotype blocks
        - INFO is last: NaN when checks pass, otherwise a fit/skip reason

    Notes
    -----
    lifelines does not support statsmodels formula encoding; categorical covariates are one-hot encoded
    before fitting.
    Returned estimates and log-likelihoods are checked for finite values. Expected
    numerical fitting failures are reported in INFO; omnibus reasons identify the
    null or full model. Lifelines warnings are not captured as convergence flags.
    """
    if kind not in _KIND_MAP:
        raise ValueError(f"Unknown kind={kind}. Must be one of {sorted(_KIND_MAP.keys())}")
    
    if not hasattr(hladat, kind):
        raise ValueError(f"{kind} not loaded. Please read the file type into HLAdat object.")

    try:
        from .runners.survival_runner import run_survival
    except ModuleNotFoundError as exc:
        # Preserve unrelated dependency failures instead of hiding their cause.
        if exc.name != "lifelines":
            raise
        raise ImportError(
            "Survival analysis requires lifelines. Install it using: "
            "pip install 'hla-hapy[survival]'"
        ) from exc

    adapter = _KIND_MAP[kind]
    return run_survival(
        adapter,
        hladat,
        famfile,
        config,
        kind=kind,
        event_time=event_time,
        covar=covar,
        dynamic_covar=dynamic_covar,
        variant_filter=variant_filter,
        verbose=verbose,
        use_progress_bar=use_progress_bar,
        print_every=print_every, simple_qc=simple_qc, maf_filter=maf_filter)
