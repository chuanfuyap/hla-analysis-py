---
title: HLA Amino Acid Fine-Mapping in Rheumatoid Arthritis
description: A practical tutorial demonstrating HLA amino acid association analysis, stepwise motif selection and conditional fine-mapping in rheumatoid arthritis.
---

# HLA Amino Acid Fine-Mapping in Rheumatoid Arthritis

The HLA region is strongly associated with rheumatoid arthritis (RA). However, extensive linkage disequilibrium (LD) and the polymorphic nature of HLA genes make identifying independent association signals challenging.

This tutorial demonstrates how to perform HLA amino acid fine-mapping using `hapy`, following an approach similar to that described by [Raychaudhuri et al. (2012)](https://doi.org/10.1038/ng.1076).

The workflow includes amino acid association analysis, stepwise motif selection and conditional analysis to identify additional association signals across HLA genes.

## 1. Loading HLA data

### Imputed HLA data

For imputed HLA data in VCF format, PLINK 2 can be used to convert the data into PGEN format while retaining fractional dosages.

```bash
plink2 \
    --vcf imputed.vcf.gz dosage=DS \
    --make-pgen \
    --out imputed
```

Load both classical HLA allele and amino acid dosages into an `HLAdata` object.

```python
import hapy as hp
import pandas as pd

hladat = hp.read_plink(
    "imputed",
    format="pgen",
    load_types=("HLA", "AA"),
    simpleQC=False,
)
```

The complete classical HLA allele dosage panel should be retained for motif construction. Quality control can be applied separately to the amino acid markers used for association analysis.

```python
hladat = hp.read_plink(
    "imputed",
    format="pgen",
    load_types=("AA",), # if left blank loads all HLA, SNP and AA. 
    pvar_R2_column="R2",
    R2_minimum=0.8,
)

aa_qc = hladat.maf_filter(0.05) # QC on AF if only interested in generating QCed data
```

Use the imputation quality field available in your dataset. Here, `R2` is used as an example.

An HLA reference is also required to construct amino acid motifs from classical HLA allele dosages.

```python
reference = hp.load_hla_reference("hla_reference.npz")
```

See [HLA allele mapping](../allele_mapping.md) for instructions on constructing the reference.

### Alternatively: HLA allele calls

HLA allele calls obtained from HLA typing or sequencing can be mapped directly to amino acid dosages.

The input file should contain one row per sample and two allele columns per HLA gene.

```python
calls = pd.read_csv(
    "hla_calls.txt",
    sep="\t",
    index_col=0,
    dtype=str,
)

hladat = hp.map_hla_alleles(calls, reference)
```

The resulting `HLAdata` object retains the original allele mapping, allowing amino acid motifs to be constructed directly.

The remainder of this tutorial uses imputed HLA data, although the same association analysis workflow can be applied to mapped HLA allele calls.

## 2. Loading phenotype and covariates

Load the RA case-control phenotype and relevant covariates, such as sex and genetic principal components.

```python
phenotype = pd.read_csv(
    "phenotype.txt",
    sep="\t",
    index_col=0,
)

covar = pd.read_csv(
    "covariates.txt",
    sep="\t",
    index_col=0,
)

y = phenotype["RA"]
```

The phenotype is coded as 0 for controls and 1 for cases. Sample IDs should be consistent across the phenotype, covariate and genetic datasets.

Configure the analysis to use logistic regression.

```python
cfg = hp.StandardConfig(
    model_type="logit",
    n_jobs=6,
)
```

## 3. Amino acid association analysis

First, perform an amino acid association analysis across all available HLA genes to identify the strongest association signals.

```python
results = hp.analyse(
    hladat,
    cfg,
    kind="AA",
    y=y,
    covar=covar,
    maf_filter=0.05 # filter on 5% AF otherwise it will apply minimum 10 allele count by default.
)
```

For visualising amino acid association results, see the
[Visualisation](../visualisation.md) documentation.

In RA, the strongest association is expected to be located within HLA-DRB1.

## 4. Stepwise motif selection within HLA-DRB1

To identify the amino acid positions contributing to the HLA-DRB1 association, perform motif-based stepwise conditional analysis restricted to HLA-DRB1.

```python
drb1 = hp.stats.stepwise(
    hladat,
    cfg,
    selection="motif",
    reference=reference,
    y=y,
    covar=covar,
    variant_filter=hp.stats.filters.only_genes_variant(["DRB1"]),
    significance_threshold=5e-6,
)
```

The first step identifies the most significant amino acid position. Subsequent steps evaluate whether incorporating additional amino acid positions into the existing motif significantly improves the model.

Examine the selected positions.

```python
drb1.loc[drb1["SELECTED"]]
```

The selected amino acid positions can also be retrieved directly.

```python
positions = drb1.attrs["selected_positions"]
print(positions)
```

Raychaudhuri et al. (2012) identified HLA-DRB1 positions 11, 71 and 74 as the major contributors to the HLA-DRB1 association with RA. The positions identified here may differ depending on the study population and sample size.

## 5. Constructing amino acid motifs

Construct HLA-DRB1 motif dosages using the positions identified in the previous step.

```python
motif_df = hp.dosage_aa_motif(
    hladat.HLA.data,
    reference,
    "DRB1",
    positions,
    output="dataframe",
    simpleQC=False,
)
```

For users starting from mapped HLA allele calls, use the following instead.

```python
motif_df = hp.mapped_aa_motif(
    hladat,
    "DRB1",
    positions,
    output="dataframe",
    simpleQC=False,
)
```

Both functions return a DataFrame containing samples as rows and amino acid motif dosages as columns.

```python
motif_df.head()
```

The classical HLA alleles contributing to each motif can also be examined.

```python
motif_df.attrs["allele_groups"]
```

## 6. Adding motifs as conditioning covariates

To account for the HLA-DRB1 association in subsequent analyses, include the constructed motifs as covariates.

First, retain samples with complete motif dosage information and remove unobserved motifs.

```python
motif_df = motif_df.reindex(y.index).dropna()


motif_df = motif_df.loc[:, motif_df.sum(axis=0) > 0]
```

Next, remove the most frequent motif as the reference category and combine the remaining motif dosages with the existing covariates.

```python
ref = motif_df.mean().idxmax()

motif_covar = motif_df.drop(columns=ref)

## done to ensure no issues with column names
motif_covar.columns = [
    f"DRB1_motif_{i}" for i in motif_covar.columns
]

new_covar = covar.join(motif_covar)
```

The resulting covariate DataFrame contains both the original covariates and the HLA-DRB1 motif dosages.

## 7. Conditional analysis of other HLA genes

Having accounted for the HLA-DRB1 association, perform association analysis across the remaining HLA genes.

```python
genes = set(hladat.AA.info["GENE"]) - {"DRB1"}

gene_filter = hp.stats.filters.only_genes_variant(genes)

conditional = hp.stats.analyse(
    hladat,
    cfg,
    kind="AA",
    y=y.loc[motif_df.index],
    covar=new_covar,
    variant_filter=gene_filter,
)
```

## 8. Identifying additional independent associations

Perform position-based stepwise conditional analysis across the remaining HLA genes to identify additional association signals.

```python
winners = hp.stats.stepwise(
    hladat,
    cfg,
    selection="position",
    y=y.loc[motif_df.index],
    covar=new_covar,
    variant_filter=gene_filter,
    significance_threshold=5e-6,
)
```

Examine the selected amino acid positions.

```python
winners.loc[winners["SELECTED"]]
```

At each step, the analysis adjusts for the HLA-DRB1 motifs and all previously selected amino acid positions.

In RA, additional associations have been reported at HLA-B position 9 and HLA-DPB1 position 9 following conditional analysis.

## 9. Alternative: automated multi-gene motif selection

The preceding workflow demonstrates how to perform fine-mapping by explicitly constructing and conditioning on amino acid motifs.

Alternatively, `hapy` supports automated stepwise motif selection across multiple HLA genes.

```python
winners = hp.stats.stepwise(
    hladat,
    cfg,
    selection="motif",
    reference=reference,
    y=y,
    covar=covar,
    max_genes=3,
    significance_threshold=5e-6,
)
```

Once motif selection within a gene is completed, the selected motifs are retained as conditioning covariates while the remaining HLA genes are searched for additional associations.

The selected amino acid positions for each gene can be retrieved using:

```python
winners.attrs["selected_positions"]
```

For further details on stepwise selection, LD-informed selection and conditional analysis, see [Association analysis](../association.md).

## References

Raychaudhuri, S. et al. (2012). Five amino acids in three HLA proteins explain most of the association between MHC and seropositive rheumatoid arthritis. *Nature Genetics*, 44, 291–296. [https://doi.org/10.1038/ng.1076](https://doi.org/10.1038/ng.1076)