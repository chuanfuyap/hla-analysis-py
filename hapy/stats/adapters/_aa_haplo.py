"""
Amino-acid (AA) haplotype helpers extracted from the legacy stats module.

These functions are used by AAAdapter (and reused by HLA/SNP adapters for hardcall
haplotype construction where applicable).

Design notes
------------
- Input Beagle-derived tables are expected in the legacy orientation:
  rows = variants (AA alleles), columns = samples.
- The calling adapters handle subsetting columns to match sample IDs.

This file intentionally preserves legacy logic (including
string encodings like 'T'/'P') to keep results comparable with historical runs.
"""

from __future__ import annotations

from collections import Counter
import numpy as np
import pandas as pd


def makehaplodf(aa_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Generate a haplotype-count matrix for hardcall AA data at one AA position.

    Parameters
    ----------
    aa_df : pandas.DataFrame
        DataFrame containing variants (rows) for a single AA position/gene and samples (columns).
        Must include an 'AA_ID' column.

    Returns
    -------
    haplo_df : pandas.DataFrame
        DataFrame indexed by sample ID (without .1 suffix), columns are haplotype strings,
        values are haplotype counts (0/1/2).
    amino_acids : list[str]
        List of simplified amino acid labels corresponding to haplotypes.
    """
    df = aa_df.copy()
    aminoacids = df.index

    df = df.drop(columns=["AA_ID"]).T
    df["haplo"] = df.apply(lambda x: "".join(x), axis=1)

    df = df.reset_index()
    df["index"] = df["index"].apply(lambda x: x.split(".")[0])
    df = df.groupby(["index", "haplo"]).size().unstack(fill_value=0)

    haplo = df.columns
    aminoacids = get_aminoacids(aminoacids, haplo)

    return df.sort_index(), aminoacids


def makehaploprob(aa_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a haplotype dosage matrix for softcall AA data.

    Parameters
    ----------
    aa_df : pandas.DataFrame
        DataFrame with AA variants (rows) and samples (columns), includes 'AA_ID' column.

    Returns
    -------
    df : pandas.DataFrame
        DataFrame indexed by sample IDs, columns are amino acid letters (non-ambiguous),
        values are dosages.
    """
    df = aa_df.copy()

    df = df.drop(columns=["AA_ID"], axis=1)
    df["AA"] = df.index
    df["AA"] = df["AA"].apply(lambda x: x.split("_")[-1])

    df["aa_length"] = df["AA"].apply(lambda x: len(x))
    df = df[df["aa_length"] == 1]

    df = df.set_index("AA").drop("aa_length", axis=1)
    df = df.astype("float")
    df = df.T.sort_index()

    return df.sort_index()


def checkAAblock(aablock: list[str]) -> str:
    """
    Reduce an ambiguous AA block (e.g. ['FY','FS','FK']) to a single representative AA if possible.

    The legacy heuristic picks the most frequent AA character across the block if it is uniquely
    most frequent; otherwise returns the original block unchanged (as a string) or empty.

    Parameters
    ----------
    aablock : list[str]
        List of composite amino acid labels.

    Returns
    -------
    str or list[str]
        Representative AA (single character) if resolvable, else the original block or an empty string.
    """
    aminoacids = [list(i) for i in aablock]
    aminoacids = [x for i in aminoacids for x in i]
    aminoacids = Counter(aminoacids)
    aminoacids = dict(sorted(aminoacids.items(), key=lambda item: item[1], reverse=True))

    if len(aminoacids) > 1:
        aakeys = list(aminoacids.keys())
        if aminoacids[aakeys[0]] != aminoacids[aakeys[1]]:
            aablock = aakeys[0]
        elif "x" in aakeys:
            aablock = ("").join(aakeys)
    elif len(aminoacids) == 1:
        aablock = aablock[0]
    else:
        aablock = ""
    return aablock


def get_aminoacids(idlist: list[str] | pd.Index, haplotypes: list[str] | pd.Index) -> list[str]:
    """
    Map haplotype strings back to simplified amino-acid labels using legacy presence encoding.

    Parameters
    ----------
    idlist : list[str] or pandas.Index
        Variant IDs containing the AA suffix, e.g. 'AA_A_19_..._F'
    haplotypes : list[str] or pandas.Index
        Haplotype strings composed of presence/absence characters.

    Returns
    -------
    list[str]
        Simplified amino acid labels per haplotype.
    """
    aalist = np.array([i.split("_")[-1] for i in idlist])
    aablocks: list[str] = []

    for x in haplotypes:
        haplo = np.array(list(x))
        presence = list(np.where((haplo == "P") | (haplo == "T") | (haplo == "p"))[0])
        block = list(aalist[presence])

        block = checkAAblock(block)
        if isinstance(block, list):
            block = (("").join(block))
        if block:
            aablocks.append(block)

    return aablocks


def getRefAA(haplo: str, aalist: list[str] | pd.Index) -> str:
    """
    Derive the reference AA label for a dropped reference haplotype.

    Parameters
    ----------
    haplo : str
        Haplotype string.
    aalist : list[str] or pandas.Index
        List/Index of AA variant IDs.

    Returns
    -------
    str or list[str]
        Reference AA label.
    """
    haplo = np.array(list(haplo))
    presence = list(np.where((haplo == "P") | (haplo == "T") | (haplo == "p"))[0])

    aminoacids = np.array([i.split("_")[-1] for i in aalist])
    aminoacids = aminoacids[presence]
    aminoacids = checkAAblock(list(aminoacids))

    return aminoacids


def obt_haplo_hard(aadf: pd.DataFrame, retain_reference: bool = False) -> tuple[pd.DataFrame, int, str, list[str], int]:
    """
    Build hardcall dosages with the legacy reference selection.

    retain_reference=True appends the original reference dosage;
    the default design columns remain recorded in attrs["test_columns"].
    Dosages are not renormalised.

    Returns
    -------
    haplodf : pandas.DataFrame
        Haplotype count matrix (samples x haplotypes), possibly with reference dropped.
    AAcount : int
        Number of amino acids/haplotypes considered for decision logic.
    refAA : str or None
        The reference amino acid label.
    aalist : list[str]
        Amino acids list.
    haplocount : int
        Number of haplotype columns after dropping reference/missing.
    """
    reference = None
    if aadf.shape[0] > 1:
        haplodf, aalist = makehaplodf(aadf)
        AAcount = haplodf.shape[1]
        if AAcount == 0:
            return haplodf, 0, None, [], 0

        missing = "".join(np.repeat("A", aadf.shape[0]))
        missing2 = "".join(np.repeat("a", aadf.shape[0]))
        if missing in haplodf.columns or missing2 in haplodf.columns:
            haplodf = haplodf.drop(columns=[missing, missing2], errors="ignore")
            haplocount = haplodf.shape[1]
            haplodf.columns = aalist
            refAA = "missing"
            aalist.append("missing")
        else:
            haplo = haplodf.columns
            haplodf.columns = aalist
            refix = np.argmax(haplodf.sum())
            refcol = haplodf.columns[refix]
            haplo = haplo[refix]
            reference = haplodf[[refcol]]
            haplodf = haplodf.drop(refcol, axis=1)
            haplocount = haplodf.shape[1]
            refAA = getRefAA(haplo, aadf.index)
    else:
        haplodf, aalist = makehaplodf(aadf)
        aalist = list(haplodf.columns.values)
        haplodf.columns = aalist

        if len(aalist) > 1:
            refix = np.argmax(haplodf.sum())
            refcol = haplodf.columns[refix]
            reference = haplodf[[refcol]]
            haplodf = haplodf.drop(columns = refcol)
            haplocount = haplodf.shape[1]
            refAA = refcol
            AAcount = 2
        else:
            aalist.append("missing")
            haplocount = haplodf.shape[1]
            refAA = "missing"
            AAcount = 0

    haplodf.columns = [cname.replace(".", "dot").replace("*", "asterisk") for cname in haplodf.columns]

    test_columns = tuple(haplodf.columns)
    reference_column = None
    if retain_reference and reference is not None:
        reference = reference.copy()
        reference.columns = [str(c).replace(".", "dot").replace("*", "asterisk") for c in reference.columns]
        reference_column = reference.columns[0]
        haplodf = pd.concat([haplodf, reference], axis=1)
    if retain_reference:
        haplodf.attrs["test_columns"] = test_columns
        haplodf.attrs["reference_column"] = reference_column
    return haplodf, AAcount, refAA, aalist, haplocount


def obt_haplo_soft(aadf: pd.DataFrame, infodf: pd.DataFrame, retain_reference: bool = False) -> tuple[pd.DataFrame, int, str, list[str], int]:
    """
    Legacy helper: build haplotype matrix for softcall AA and drop reference haplotype.

    Parameters
    ----------
    aadf : pandas.DataFrame
        Subset AA dataframe for a single AA_ID.
    infodf : pandas.DataFrame
        Matching info subset for the AA_ID.
    retain_reference : bool, default False
        Keep the original reference dosage, without changing reference
        selection or QC thresholds. For a single binary marker with known allele
        labels, its opposite dosage is the complement of that original marker.
        No complement is inferred from a multiresidue matrix.

    Returns
    -------
    haplodf : pandas.DataFrame
        Dosage matrix (samples x alleles) with reference dropped for multi-allelic case.
    AAcount : int
        Count used by legacy branching (>=3 => omnibus; ==2 => univariate; else skip).
    refAA : str or None
        Reference AA label.
    aalist : list[str]
        List of alleles/labels.
    haplocount : int
        Number of columns after reference dropping.
    """
    reference = None
    if aadf.shape[0] > 1:
        haplodf = makehaploprob(aadf)
        aalist = list(haplodf.columns)
        AAcount = len(aalist)
        if haplodf.shape[1] == 0:
            return haplodf, 0, None, [], 0

        refix = np.argmax(haplodf.sum())
        refAA = haplodf.columns[refix]
        reference = haplodf[[refAA]]
        haplodf = haplodf.drop(refAA, axis=1)
        haplocount = haplodf.shape[1]

        haplodf.columns = [cname.replace(".", "dot").replace("*", "asterisk") for cname in haplodf.columns]
    else:
        haplodf = aadf.drop("AA_ID", axis=1).T
        haplodf.columns = ["solo_amino_acid"]

        AAcount = 2
        suffix = aadf.index[0].split("_")[-1]
        if len(suffix) == 1:
            refAA = "missing"
            aalist = [suffix, "missing"]
        else:
            refAA = infodf["alleleB"].values[0]
            aalist = list(infodf[["alleleA", "alleleB"]].values[0])
        if refAA != "missing":
            reference = pd.DataFrame({str(refAA): 2.0 - haplodf.iloc[:, 0]}, index=haplodf.index)
        haplocount = haplodf.shape[1]

    test_columns = tuple(haplodf.columns)
    reference_column = None
    if retain_reference and reference is not None:
        reference = reference.copy()
        reference.columns = [str(c).replace(".", "dot").replace("*", "asterisk") for c in reference.columns]
        reference_column = reference.columns[0]
        haplodf = pd.concat([haplodf, reference], axis=1)
    if retain_reference:
        haplodf.attrs["test_columns"] = test_columns
        haplodf.attrs["reference_column"] = reference_column
    return haplodf, AAcount, refAA, aalist, haplocount

def build_motif_geno(aadf, info, variant_id, retain_reference=False):
    """Prepare motif genotypes and metadata for analysis.

    Parameters
    ----------
    aadf : pandas.DataFrame
        Motif rows and sample columns, with an AA_ID column.
    info : pandas.DataFrame
        Matching motif annotations, including MOTIF, GENE and AA_POS.
    variant_id : str
        Motif group to analyse.
    retain_reference : bool, default False
        Include the reference dosage alongside the model columns.

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        Sample-by-genotype matrix and analysis metadata.

    Notes
    -----
    Insertion groups use absence as reference; other
    groups use the most frequent retained motif.
    """
    frame = aadf.drop(columns=["AA_ID"]).T.astype(float).sort_index()
    labels = dict(zip(frame.columns, info["MOTIF"].astype(str)))
    renamed = {marker: f"motif_{i}" for i, marker in enumerate(frame.columns)}
    frame = frame.rename(columns=renamed)
    labels = {renamed[marker]: label for marker, label in labels.items()}
    frequency = frame.mean(axis=0) / 2.0
    passing = frequency.index
    frame = frame.loc[:, passing]
    frequency = frequency.loc[passing]
    count = len(passing)
    reference = frequency.idxmax() if count else None
    reference_label = labels[reference] if reference is not None else None
    tests = [column for column in frame if column != reference]
    if count < 2 or not any(frame[column].nunique(dropna=True) > 1 for column in tests):
        columns, tests, reference_column = [], [], None
    else:
        columns = tests + ([reference] if retain_reference else [])
        reference_column = reference if retain_reference else None
    # Insertion states use implicit absence as reference, not another insertion.
    if str(variant_id).endswith("ins"):
        count = len(passing) + 1 if len(passing) else 0
        reference_label = "absence" if len(passing) else None
        tests = [column for column in frame if frame[column].nunique(dropna=True) > 1]
        columns, reference_column = tests, None
    geno = frame.loc[:, columns].copy()
    geno.columns = [f"G_{column}" for column in geno]
    geno.attrs["test_columns"] = tuple(f"G_{column}" for column in tests)
    geno.attrs["reference_column"] = f"G_{reference_column}" if reference_column else None
    geno.attrs["residue_labels"] = {f"G_{column}": labels[column] for column in columns}
    meta = {
        "VARIANT": variant_id, "GENE": info["GENE"].iloc[0],
        "AA_POS": info["AA_POS"].iloc[0],
        "Amino_Acids": ", ".join(labels[column] for column in passing),
        "Ref_AA": reference_label, "AAcount": count,
        "AA_AF": ";".join(f"{labels[column]}={frequency[column]:.6g}" for column in passing),
        "INFO": np.nan if tests else "insufficient variation",
    }
    return geno, meta
