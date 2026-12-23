---
icon: lucide/database
title: HLA Genotype Data Preparation
description: Load, filter and prepare HLA allele, amino acid and SNP genotype data from PLINK, Beagle and HLA imputation outputs.
---

# Data preparation

## The `HLAdata` object

`HLAdata` is the core data structure in `hapy` for storing and
managing HLA genetic variation. It provides a unified interface
for accessing HLA alleles, amino acid residues and SNPs,
allowing these different types of genetic variation to be used
within the same analytical framework.

Genotype data are organised into three components:

| Component | Description |
|---|---|
| `hladat.HLA` | HLA allele data |
| `hladat.AA` | HLA amino acid data |
| `hladat.SNP` | SNP genotype data |

Each loaded component contains two pandas DataFrames:

- `.data`: genotype calls or dosages, with variants as rows
  and samples as columns.
- `.info`: corresponding variant metadata, including allele
  identifiers, gene names, amino acid positions and genomic
  coordinates.

```python
# Access amino acid dosages and metadata
hladat.AA.data
hladat.AA.info

# Access HLA allele dosages and metadata
hladat.HLA.data
hladat.HLA.info

# Access SNP genotypes and metadata
hladat.SNP.data
hladat.SNP.info
```

The `HLAdata` object supports both hard-called genotypes and
dosage-based data, and provides utilities for minor allele
frequency filtering and genotype probability conversion.

Most statistical functions in `hapy` operate directly on
the `HLAdata` object. However, users can also extract and
combine genotype data into standard pandas DataFrames for
custom statistical analyses, as described below.

## Reading HLA genotype data

`hapy` provides several functions for importing HLA genotype data
into an `HLAdata` object.

| Function | Input format |
|---|---|
| `hp.read_plink()` | PLINK genotype files |
| `hp.read_bgl()` | BEAGLE genotype (phased hardcall) files |
| `hp.read_gprobs()` | BEAGLE genotype probability files |
| `hp.read_dosage()` | BEAGLE genotype dosage files |
| `hp.map_hla_alleles()` | HLA allele calls from typing or sequencing |

For imputed HLA data, PGEN is the recommended format as it
preserves fractional genotype dosages.

```python
import hapy as hp

hladat = hp.read_plink(
    "imputed",
    format="pgen",
    load_types=("HLA", "AA", "SNP"),
    simpleQC=False,
)
```

The `load_types` argument allows users to selectively load HLA
alleles, amino acid residues or SNPs. Default loads everything.

## Quality control

### Minor allele frequency (MAF) filtering

Variants can be filtered by minor allele frequency directly
within the `HLAdata` object using `maf_filter()`.

```python
# Apply a MAF threshold of 1%.
hladat.maf_filter(0.01)

# Apply a MAF threshold of 5%, preserving missing dosages.
hladat.maf_filter(0.05, preserve_missing=True)
```

This operation modifies the `HLAdata` object in place and
updates the corresponding genotype data and variant metadata.

For dosage data, `preserve_missing=True` calculates allele
frequencies using observed samples rather than treating missing
dosages as zero.

### Imputation quality (R²) filtering

Imputation quality filtering can be performed when importing
PLINK genotype data.

```python
hladat = hp.read_plink(
    "imputed",
    format="pgen",
    pvar_R2_column="R2",
    R2_minimum=0.8,
    simpleQC=False,
)
```

The `pvar_R2_column` argument specifies the imputation quality
field in the PVAR file. The field name may vary depending on
the imputation software used.

Alternatively, imputation quality scores can be supplied
through an external file.

### Considerations for amino acid motif analysis

When constructing amino acid motifs from classical HLA allele
dosages, retain the complete HLA allele dosage panel before
applying MAF or imputation quality filtering. Quality control
can subsequently be applied to the derived amino acid or
motif dosages.

## Other genotype files into DataFrames

### Reading PLINK genotype data for interaction analysis

Genetic analyses often require integrating data from different sources, particularly 
when investigating interactions between HLA amino acid variation and genetic variants
elsewhere in the genome. While genotype data are commonly stored in PLINK formats, 
these files need to be converted into a suitable structure for downstream analyses.

To simplify this process, `hapy` provides `read_genotype`, a utility function 
that reads PLINK genotype files and converts them into pandas DataFrames, allowing them 
to be readily used in genetic interaction analyses and other downstream applications.

#### `read_genotype()`

`hp.read_genotype()` reads PLINK PGEN, BED/BIM/FAM (bfile), or RAW input into a pandas
DataFrame instead of an `HLAdata` object. Sample IIDs form the index and original
variant IDs form the columns. Sample IDs remain strings, including leading zeros.

The PGEN file format is the preferred option among the three, as it preserves fractional 
dosages with the highest precision. The BFILE format is the least preferred, as it 
converts dosages into hard genotype calls.

For RAW input, the returned DataFrame column names have the final
`_COUNTED_ALLELE` suffix removed: `rs123_A` becomes `rs123`, and
`chr7_37338247_T_C_C` becomes `chr7_37338247_T_C`. Everything before the final
underscore is preserved. Use these returned variant IDs in `variants=[...]`.
PGEN and bfile column names use the IDs in PVAR and BIM unchanged.

```python
import hapy as hp

# Accepts a fileset prefix or the genotype filename.
partners = hp.read_genotype("test_data/chr7.pgen", format="pgen")
partners = hp.read_genotype("test_data/chr7.bed", format="bfile")
partners = hp.read_genotype("test_data/chr7.raw", format="raw")

# Read only selected variants, in this order.
partners = hp.read_genotype("test_data/chr7", variants=["rs1", "rs2"])
```

PGEN and bfile count ALT by default (BIM A1 for bfile). RAW preserves the
counted allele named by each column's final suffix by default, even when PVAR
is available. This means differently oriented RAW and binary files may return
complementary dosages by default. To align them, use `dosage_allele="alt"` or
`"ref"` explicitly; RAW requires PVAR for these requests. `"counted"` is RAW-only.
No HLA presence/absence reorientation is performed.

Fractional dosages are preserved and missing genotypes are `NaN`. PGEN requires
PVAR and PSAM; bfile requires BIM and FAM. RAW uses a matching PVAR if it exists,
but works without one. Selected variants with metadata must be biallelic with
known, distinct REF and ALT alleles. Duplicate variant IDs or sample IIDs are
rejected. Dosages use PLINK's diploid 0–2 scale.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `fileloc` | `str` or `pathlib.Path` | **Required** | Fileset prefix or `.pgen`, `.bed` or `.raw` filename. |
| `format` | `str` | `"pgen"` | PLINK input format: `"pgen"`, `"bfile"` or `"raw"`. Specify explicitly for bfile and RAW. |
| `pvarfileloc` | `str`, `pathlib.Path` or `None` | `None` | PVAR path for PGEN or RAW. `None` uses `<prefix>.pvar` when available; PGEN requires it, RAW does not. Not used for bfile. |
| `psamfileloc` | `str`, `pathlib.Path` or `None` | `None` | PGEN-only PSAM path. `None` uses `<prefix>.psam`. |
| `variants` | `str`, iterable of `str` or `None` | `None` | Exact variant IDs in requested order. `None` reads all variants; `[]` returns samples with no genotype columns. Unknown or repeated IDs raise an error. |
| `pvar_R2_column` | `str` or `None` | `None` | PVAR INFO key or column containing imputation R². Requires PVAR; not available for bfile. |
| `filter_R2` | `str`, `pathlib.Path`, `pandas.DataFrame` or `None` | `None` | Headerless variant-ID/R² file, or a variant-indexed DataFrame with scores in integer column `1`. Available for all formats. |
| `R2_minimum` | `float` | `0.5` | Retain R² strictly greater than this cutoff when a score source is supplied. |
| `dosage_allele` | `str` or `None` | `None` | `"alt"`, `"ref"` or RAW-only `"counted"`. `None` counts ALT for binary input and the header allele for RAW. Explicit RAW REF/ALT requests require PVAR. |

#### Optional imputation R² filtering

```python
# Read R² from the PVAR INFO field (use the key in your file, e.g. DR2 or R2).
partners = hp.read_genotype(
    "test_data/chr7", pvar_R2_column="DR2", R2_minimum=0.8,
)

# Alternatively, supply a two-column, headerless variant-ID/R² file.
partners = hp.read_genotype(
    "test_data/chr7.bed", format="bfile",
    filter_R2="test_data/chr7.r2", R2_minimum=0.8,
)
```

Use either `pvar_R2_column` or `filter_R2`, not both. Filtering is disabled
unless a score source is supplied; setting `R2_minimum` alone does not enable it.


#### Using the DataFrame in interactions

With an existing `hladat`, phenotype Series `phenotype` indexed by IID, and
optional IID-indexed covariate DataFrame `covar`:

```python
partners = hp.read_genotype("test_data/chr7", variants=["rs1", "rs2"])

config = hp.stats.InteractionConfig(
    model_type="logit",
    mode="one_vs_block_omnibus",
)
results = hp.interaction(
    hladat,
    config,
    kind="AA",
    partner_kind="DF",
    partner_data=partners,
    y=phenotype,
    covar=covar,
)
```

`hapy` aligns the partner matrix to phenotype sample IDs; missing required values
are handled by the existing interaction analysis complete-case processing.

For large genotype files, use `variants=[...]` to select specific variants and reduce memory usage. Apply imputation quality and other QC filters beforehand, as `read_genotype()` does not perform automatic QC filtering.


## Preparing HLA data for your own model

Use `hp.model_dataframe()` to combine selected dosages with your covariates and
phenotype, ready for statsmodels, sklearn or your preferred modelling library.

```python
model_df = hp.model_dataframe(
    hladat,
    kind="AA",
    select={"DRB1": {"11": "V", "71": "R"}},
    covar=covar,
    y=pheno[2],
)
```

For `kind="AA"`, choose one residue per position across any number of genes,
or use `select={"DRB1": {11: "all"}}` to include every stored residue at a position.
You can also supply a list of full residue marker IDs from `hladat.AA.info.index`.
For `kind="HLA"`, supply a list of allele IDs from `hladat.HLA.info`'s AA_ID columns; there is no
limit on alleles per gene.

For motifs, build and inspect each gene's output first, then choose one sequence
per gene:

```python
drb1 = hp.mapped_aa_motif(hladat, "DRB1", (11, 13, 71))
print(drb1.AA.info["MOTIF"])

model_df = hp.model_dataframe(
    {"DRB1": drb1},
    kind="motif",
    select={"DRB1": "LFR"},
    covar=covar,
    y=pheno[2],
)
```

Add other genes to both dictionaries to combine their selected motifs. Built
motif dataframes returned with `output="dataframe"` work too. Use
`select={"DRB1": "all"}` to include every motif for the positions already built.

For each `"all"` group, the reference is the category with the largest total dosage
on the returned samples. Its column is kept, printed with `verbose=True`, and
recorded in `model_df.attrs["references"]`.

To remove them:

```python
drop_ref = [column for column in model_df.attrs["references"].values() if column is not None]
model_df = model_df.drop(columns=drop_ref)
```

Samples are matched by IID, using the shared samples by default. Use
`samples="union"` to keep all sample IDs, or `dropna=True` to remove incomplete
rows. 