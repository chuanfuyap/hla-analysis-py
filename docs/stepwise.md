---
icon: lucide/list-tree
title: Conditional HLA Association Analysis and Fine-Mapping
description: Perform stepwise conditional association analysis, amino acid motif selection and linkage disequilibrium-informed fine-mapping of HLA genetic variation.
---

# Stepwise Conditional Analysis

In genetic association analysis, linkage disequilibrium (LD), where variants are inherited together, can result in multiple correlated variants showing significant associations with the same phenotype. This makes it difficult to identify independent association signals. One way to address this is through stepwise conditional analysis, where significant variants are added to the model and association analysis is repeated to identify additional signals.

`hapy` provides several options for stepwise conditional analysis, described below.

## Position-based stepwise conditional analysis

hp.stats.stepwise() performs stepwise conditional association analysis of amino acid positions. It identifies the most significant position, adds it to the conditioning list, and repeats the analysis until no further positions meet the significance threshold.

```python
winners = hp.stats.stepwise(
    hladat=hladat,
    config=cfg,                 # StandardConfig: linear or logit
    kind="AA",
    selection="position",
    y=pheno[2],                 # IID-indexed Series, or supply famfile
    covar=covar,
    condition_on=None,          # optional initial full AA position IDs
    significance_threshold=5e-6,
    max_steps=20,
    residue=False,
    verbose=True,
    use_progress_bar=False,
    print_every=10,
)
```

The function uses the existing single-variant and omnibus tests for biallelic and multiallelic positions, respectively. Previously selected positions are automatically included as covariates in subsequent scans.

`check_rank=False` is the default for both selection modes. Set `check_rank=True`
to enable the extra preliminary rank check. 

**Output**

Returns a pandas DataFrame containing the most significant position from each scan, with additional columns:

- STEP: Scan number.
- SELECTED: Whether the position passed the significance threshold.

The final non-significant result is retained but not added to the conditioning list.

The selected positions, stopping reason, total runtime and other metadata are available through res.attrs.

**Continue from previous results**

```python
continued = hp.stats.stepwise(
    hladat=hladat,
    y=pheno[2],
    config=cfg,
    kind="AA",
    covar=covar,
    condition_on=res.attrs["condition_on"],
    significance_threshold=1e-5,
)
```

This starts a new stepwise analysis conditional on all previously selected positions.

## Stepwise motif (haplotype) selection

```python
res = hp.stats.stepwise(
    hladat=hladat,
    y=pheno[2],
    config=cfg,
    covar=covar,
    selection="motif",  # "haplotype" is an alias
    reference=reference,
    significance_threshold=5e-6,
    max_steps=20,
    check_rank=False,
    verbose=True,
)
```

The first scan identifies the most significant amino acid position. Subsequent scans test additional positions within the same HLA gene by comparing existing and expanded motifs using a likelihood-ratio test. This follows the conditional haplotype approach described by [Sakaue et al. (2023)](https://doi.org/10.1038/s41596-023-00853-4).

**Two motif-building methods are supported:**

- `mapped_aa_motif()`: Uses the allele mapping retained by `map_hla_alleles()`. No reference is required.
- `dosage_aa_motif()`: Uses HLA allele dosages from `hladat.HLA.data` and an `HLAReference`, including fractional dosages.

The appropriate method is selected automatically. Retain the original `hladat` containing HLA allele information, as amino acid dosages alone cannot recover haplotype phase.

**Output**

Returns a pandas DataFrame containing the most significant position from each scan, including the final nonsignificant result. Additional columns report the selected motif positions (`MOTIF_POSITIONS`).

Selected positions, stopping reason, runtime and other metadata are available in `res.attrs`.

**Continue from previous results**

```python
continued = hp.stats.stepwise(
    hladat=hladat,
    y=pheno[2],
    config=cfg,
    covar=covar,
    reference=reference,
    selection="motif",
    condition_on=res.attrs["condition_on"],
    significance_threshold=1e-5,
)
```

This continues selection using the previously selected positions as the initial motif model. `max_steps` limits newly selected positions, excluding initial conditions. With LD checking enabled, positions selected together count as one step.

## LD-informed stepwise selection

Set `ld_check=True` to compare significant positions with other positions in high LD before selection. This is supported for both position and motif-based stepwise analysis.

```python
winners = hp.stats.stepwise(
    hladat, cfg, selection="position", y=phenotype, covar=covariates,
    ld_check=True, ld_method="cca", ld_threshold=0.9,
)
```

Two LD methods are supported:

- **CCA (default):** Uses amino acid dosages and supports comparisons across genes.
- **Cramér's V:** Uses HLA allele frequencies and compares positions within the same gene. Requires allele mapping or HLA dosages with a reference.

The original winner’s LD partners are sorted once, from highest to lowest LD. Each is compared in turn using the selection updated by earlier comparisons; replacements and additions do not introduce new partners.

By default, `ld_criterion="bic"` compares positions using BIC (minimum difference of 2). Alternatively, `ld_criterion="conditional"` uses reciprocal conditional association tests to determine whether to retain, replace or jointly select positions in high LD. AIC comparison is also included.

```python
winners = hp.stats.stepwise(
    hladat, cfg, selection="motif", y=phenotype, covar=covariates,
    reference=reference, ld_check=True, ld_criterion="conditional",
    ld_conditional_threshold=0.01,
)
```

Linear models use F-tests, while logistic models use likelihood-ratio tests. Significance is defined by `ld_conditional_threshold` (default 0.01).

| P(B given A) | P(A given B) | Decision |
|---|---|---|
| Significant | Significant | Select A + B |
| Significant | Not significant | Replace A with B |
| Not significant | Significant | Retain A |
| Not significant | Not significant | Retain A |

Unavailable tests retain the original position. Any final selection must also meet `significance_threshold`.

For motif analysis, comparisons are restricted to the selected gene and use expanded motifs to evaluate alternative positions or their joint effects.

**Output**

The results retain the standard stepwise format, with additional information:

- `SELECTED_VARIANTS`: Positions selected at each step, including jointly selected positions.
- `winners.attrs["ld_comparisons"]`: Comparison results, both recommendations, the selected criterion and conditional threshold.
- `winners.attrs["condition_on"]`: All selected positions for subsequent analysis.

Jointly selected positions count as one step towards `max_steps`. With
`verbose=True`, replacements and joint selections are printed with the final
association P-value. BIC decisions show the compared BIC values, including
`BIC_AB` for joint selections. Conditional decisions show both directional
conditional P-values instead.

By default, `ld_check=False`, and standard stepwise selection is unchanged.


## Comparing positions directly

The same criteria are available without running stepwise selection:

```python
comparison = hp.stats.compare_positions(
    hladat, cfg, id_71, id_74, y=phenotype, covar=covariates,
    criterion="conditional", conditional_threshold=0.01,
)

motif_comparison = hp.stats.compare_positions_motif(
    hladat, cfg, positions_a=[id_11, id_71], positions_b=[id_11, id_74],
    y=phenotype, covar=covariates, reference=reference,
    criterion="conditional", conditional_threshold=0.01,
)
```

Both return `BIC_RECOMMENDATION` and `CONDITIONAL_RECOMMENDATION`.
`RECOMMENDATION` follows `criterion`, which defaults to `"bic"`. Conditional
significance defaults to `0.01`; for BIC, `min_delta_bic` defaults to 2.
