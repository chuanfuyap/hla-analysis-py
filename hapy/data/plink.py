"""Read PLINK text and binary filesets into hapy dosage matrices."""

from pathlib import Path
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd
import pgenlib
import time

from .HLAdat import HLAdata
from .io import GenomicsFileReader, _add_variant_info, _apply_r2_filter

__all__ = ["read_plink", "read_genotype"]


def _read_pvar(path, rowskip=None):
    # PVAR permits VCF-style ## metadata before its #CHROM header.
    if rowskip is None:
        with open(path, encoding="utf-8") as stream:
            rowskip = 0
            for line in stream:
                if not line.startswith("##"):
                    break
                rowskip += 1
    frame = pd.read_csv(path, sep=r"\s+", skiprows=rowskip, dtype=str,
                        keep_default_na=False)
    required = {"ID", "REF", "ALT"}
    if not required.issubset(frame.columns):
        raise ValueError(f"PVAR must contain columns {sorted(required)}")
    return frame.set_index("ID")


def _pvar_r2_scores(variants, column):
    """Extract numeric imputation scores from a named PVAR column or INFO key."""
    if column in variants:
        scores = variants[column]
    elif "INFO" in variants:
        scores = variants["INFO"].map(lambda info: dict(
            field.split("=", 1) for field in info.split(";") if "=" in field
        ).get(column, np.nan))
    else:
        raise ValueError(f"PVAR has no {column!r} column or INFO field")
    scores = pd.to_numeric(scores, errors="coerce")
    if scores.isna().all():
        raise ValueError(f"PVAR contains no numeric {column!r} values")
    return scores.to_frame(name=1)


def _validate_ids(values, label):
    ids = pd.Index(values, dtype=str)
    if ids.empty or ids.isin(["", ".", "NA"]).any() or ids.has_duplicates:
        raise ValueError(f"{label} must be nonempty, unique, non-missing identifiers")
    return ids.rename(None)


def _variant_kind(marker):
    if marker.startswith(("HLA_", "HLA*")):
        return "HLA"
    if marker.startswith("AA_"):
        return "AA"
    return "SNP"


def _effect_alleles(variants, dosage_allele):
    if dosage_allele == "ref":
        return variants["REF"].copy()
    effect = variants["ALT"].copy()
    if dosage_allele == "presence":
        # ALT is already correct unless a known HLA/AA presence pair has
        # P/T in REF and A in ALT. Keep original case in the output labels.
        hla_marker = variants.index.str.startswith(("HLA_", "HLA*", "AA_"))
        use_ref = (hla_marker & variants["REF"].str.upper().isin(["P", "T"])
                   & variants["ALT"].str.upper().eq("A"))
        effect.loc[use_ref] = variants.loc[use_ref, "REF"]
    return effect


def _raw_header(path):
    # Inspect just the header first, so excluded types never become strings or
    # numeric arrays in memory. RAW uses a whitespace-delimited, single header.
    with open(path, encoding="utf-8") as stream:
        header = stream.readline().split()
    normalised = [name.lstrip("#") if name in {"#FID", "#IID"} else name
                  for name in header]
    if "IID" not in normalised:
        raise ValueError("PLINK RAW must contain an IID column")
    if len(set(normalised)) != len(normalised):
        raise ValueError("PLINK RAW column names must be unique")
    iid_column = header[normalised.index("IID")]
    metadata = {"FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE", "PHENO"}
    columns = [original for original, name in zip(header, normalised)
               if name not in metadata]
    parts = [column.rpartition("_") for column in columns]
    if any(not part[0] or not part[1] or not part[2] for part in parts):
        raise ValueError("RAW genotype columns must end with _COUNTED_ALLELE")
    names = pd.Index([part[0] for part in parts])
    counted = pd.Series([part[2] for part in parts], index=names)
    return iid_column, columns, names, counted


def _raw_variants(path):
    _, _, names, counted = _raw_header(path)
    _validate_ids(names, "RAW variant IDs")
    # Empty REF means unknown here, not an inferred second allele. ALT is an
    # internal placeholder for the header's counted allele, never called ALT
    # in the returned annotations.
    return pd.DataFrame({"REF": "", "ALT": counted.to_numpy()}, index=names)


def _read_raw(path, variants, effect):
    iid_column, columns, all_names, _ = _raw_header(path)
    parts = [column.rpartition("_") for column in columns]
    metadata_positions = variants.index.get_indexer(all_names)
    for column, (_, separator, _), position in zip(columns, parts, metadata_positions):
        if not separator or position < 0:
            raise ValueError(f"RAW column {column!r} has no matching PVAR variant")

    keep = all_names.isin(effect.index)
    selected_columns = [column for column, selected in zip(columns, keep) if selected]
    names = all_names[keep]
    counted = np.array([part[2] for part, selected in zip(parts, keep) if selected],
                       dtype=object)
    if len(names):
        _validate_ids(names, "RAW variant IDs")
    info = variants.iloc[metadata_positions[keep]]
    mismatch = (counted != info["REF"].to_numpy()) & (counted != info["ALT"].to_numpy())
    if mismatch.any():
        column = selected_columns[np.flatnonzero(mismatch)[0]]
        raise ValueError(f"RAW column {column!r} counts neither PVAR REF nor ALT")

    # Parse dosages directly as float64 and identifiers as strings. Per-column
    # missing tokens preserve literal sample IDs such as '001' and '-9'.
    dtypes = dict.fromkeys(selected_columns, np.float64)
    dtypes[iid_column] = str
    frame = pd.read_csv(
        path, sep=r"\s+", usecols=[iid_column, *selected_columns], dtype=dtypes,
        na_values=dict.fromkeys(selected_columns, ["", "NA", ".", "-9"]),
        keep_default_na=False,
    )
    samples = _validate_ids(frame[iid_column], "Sample IIDs")
    values = frame[selected_columns].to_numpy(dtype=np.float64, copy=True).T
    invalid = (np.isinf(values) | (values < 0) | (values > 2)).any(axis=1)
    if invalid.any():
        column = selected_columns[np.flatnonzero(invalid)[0]]
        raise ValueError(f"RAW column {column!r} contains dosage outside [0, 2]")
    reverse = counted != effect.reindex(names).to_numpy()
    np.subtract(2.0, values, out=values, where=reverse[:, None])
    return pd.DataFrame(values, index=names, columns=samples)


def _read_binary(path, variants, samples, effect):
    values = np.empty((len(effect), len(samples)), dtype=np.float64)
    reader_options = {}
    # Unselected multiallelic records still affect PGEN's internal allele layout.
    allele_counts = variants["ALT"].str.count(",").to_numpy() + 2
    if np.any(allele_counts > 2):
        reader_options["allele_idx_offsets"] = np.concatenate(
            ([0], np.cumsum(allele_counts))
        ).astype(np.uintp)
    # pgenlib reads both variant-major BED and PGEN; BED requires sample count.
    with pgenlib.PgenReader(str(path).encode(), raw_sample_ct=len(samples),
                           variant_ct=len(variants), **reader_options) as reader:
        source_indices = variants.index.get_indexer(effect.index)
        for output_index, (source_index, marker) in enumerate(zip(source_indices, effect.index)):
            allele_idx = int(effect.at[marker] == variants.at[marker, "ALT"])
            reader.read_dosages(int(source_index), values[output_index], allele_idx=allele_idx)
    values[values == -9] = np.nan
    return pd.DataFrame(values, index=effect.index, columns=samples)


def read_plink(
    fileloc,
    *,
    format: Literal["raw", "pgen", "bfile"] = "raw",
    pvarfileloc=None,
    pvar_rowskip=None,
    pvar_R2_column=None,
    filter_R2=None,
    R2_minimum: float = 0.5,
    simpleQC: bool = True,
    load_types: tuple = ("HLA", "SNP", "AA"),
    dosage_allele: Literal["presence", "ref", "alt", "counted"] = "presence",
) -> HLAdata:
    """Read a PLINK RAW, PGEN/PVAR/PSAM, or BED/BIM/FAM fileset.

    Parameters
    ----------
    fileloc : str or pathlib.Path
        RAW file or fileset prefix. PGEN and BED filenames are also accepted.
    format : {"raw", "pgen", "bfile"}
        ``bfile`` means a .bed/.bim/.fam fileset, not a .bfile extension.
    pvarfileloc : path, optional
        Optional for RAW: uses <prefix>.pvar when it exists, otherwise reads
        marker IDs and counted alleles from the RAW header. Explicit paths must
        exist. PGEN still requires PVAR. Not used for bfile, whose alleles are
        read from BIM (A1=ALT, A2=REF).
    dosage_allele : {"presence", "ref", "alt", "counted"}
        Default counts P or T for HLA/AA A/P or A/T presence/absence pairs.
        Other HLA/AA encodings and all SNPs count labelled ALT. Allele letters
        are retained without inferring biological residue identities.
        RAW counted-allele suffixes are checked: 2 - dosage is applied
        exactly when the requested allele is the other allele. Binary inputs
        read the requested allele directly. REF/ALT options apply to all markers.
        RAW-only "counted" preserves each column's counted allele and dosage.
        Without PVAR, default "presence" also preserves counted dosage.
        REF/ALT requests require metadata; the unknown other allele is recorded
        as missing in alleleB. SNP coordinates are unknown unless encoded in IDs.
    pvar_rowskip : int, optional
        Explicit PVAR header offset; otherwise leading ## lines are skipped.
        Requires an available PVAR file, as does pvar_R2_column.
    pvar_R2_column : str, optional
        R2 field in PVAR INFO, or a named PVAR column. Requires PVAR input.
        Mutually exclusive with filter_R2.
    filter_R2 : str, pathlib.Path, pandas.DataFrame or None
        Optional imputation R2 scores, as in other hapy readers.
    R2_minimum : float, default 0.5
        R2 threshold.
    simpleQC : bool, default True
        Whether to apply MAF filtering.
    load_types : tuple[str, ...], default ('HLA', 'SNP', 'AA')
        As in other `hapy` readers. MAF filtering uses observed dosages and keeps
        missing genotypes missing. load_types selects marker types before allele
        validation and dosage decoding. Only selected biallelic, diploid-scaled
        data are supported.

    Notes
    -----
    Binary inputs use the `pgenlib` dependency installed with `hapy`. PGEN fractional dosages are
    retained; BED supplies hardcalls represented as 0/1/2 dosage. Sample IIDs
    must be unique across families. This reader returns unphased dosages.

    By default, `dosage_allele="presence"` counts **P** for HLA/AA A/P pairs or
    **T** for HLA/AA A/T pairs. Other HLA/AA allele pairs (e.g. A/G or G/T) count
    the labelled ALT allele, as do all SNPs including `SNP_`/`SNPS_` markers.
    The reader preserves allele labels; it does not infer biological amino-acid
    identities from nucleotide or other surrogate codes.
    """
    return PLINKFileReader(
        fileloc, format=format, pvarfileloc=pvarfileloc,
        pvar_rowskip=pvar_rowskip, pvar_R2_column=pvar_R2_column,
        filter_R2=filter_R2, R2_minimum=R2_minimum, simpleQC=simpleQC,
        load_types=load_types, dosage_allele=dosage_allele,
    ).read()


def read_genotype(
    fileloc,
    *,
    format: Literal["pgen", "bfile", "raw"] = "pgen",
    pvarfileloc=None,
    psamfileloc=None,
    variants=None,
    pvar_R2_column=None,
    filter_R2=None,
    R2_minimum: float = 0.5,
    dosage_allele: Literal["alt", "ref", "counted"] | None = None,
) -> pd.DataFrame:
    """Read PLINK files into a sample-by-variant genotype DataFrame.

    Parameters
    ----------
    fileloc : str or pathlib.Path
        Fileset prefix or genotype filename (.pgen, .bed or .raw).
    format : {"pgen", "bfile", "raw"}, default "pgen"
        PGEN/PVAR/PSAM, BED/BIM/FAM, or additive PLINK RAW input.
    pvarfileloc : str or pathlib.Path, optional
        Explicit PVAR path for PGEN or RAW. RAW automatically uses a matching
        PVAR if present, but does not require one. BED uses BIM instead.
    psamfileloc : str or pathlib.Path, optional
        Explicit PSAM path for PGEN. Otherwise uses <prefix>.psam.
    variants : iterable of str or str, optional
        Exact variant IDs to load, in requested order. Unknown or repeated IDs
        raise ValueError. Defaults to all variants; [] returns samples only.
        Selection precedes binary decoding / RAW numeric-column loading.
    pvar_R2_column : str, optional
        R2 field in PVAR INFO or a named PVAR column. Requires PVAR input;
        unavailable for bfile. Mutually exclusive with filter_R2.
    filter_R2 : str, pathlib.Path or pandas.DataFrame, optional
        Headerless variant-ID/R2 file, or DataFrame indexed by variant ID with
        scores in integer column 1. Supported for all formats.
    R2_minimum : float, default 0.5
        Keep only R2 strictly greater than this threshold when a score source
        is supplied. Missing scores are excluded. No filtering by default.
    dosage_allele : {"alt", "ref", "counted"}, optional
        Defaults to ALT for binary input and the header's counted allele for
        RAW. REF/ALT requests for RAW require PVAR. "counted" is RAW-only.
        BED defines A1 as ALT and A2 as REF. No HLA reorientation is applied.

    Returns
    -------
    pandas.DataFrame
        Float64 dosages with string sample IIDs as rows, original variant IDs
        as columns, and missing calls as NaN. Binary inputs preserve metadata
        order; RAW preserves file order. RAW column names have the final
        _COUNTED_ALLELE suffix removed (e.g. rs123_A becomes rs123); everything
        before the final underscore is preserved. PGEN/bfile IDs are unchanged.
        Explicit variants sets column order.
        Use as partner_data with partner_kind="DF" in interaction analysis.

    Notes
    -----
    Reads PLINK formats only; VCF is not currently supported. Selected variants
    with metadata must be biallelic with known, distinct REF and ALT alleles.
    RAW without PVAR retains counted dosages without inferring other alleles.
    IIDs must be unique across families. Values use the diploid 0–2 dosage
    scale; fractional values are preserved. Optional R2 filtering follows
    variant selection and precedes dosage decoding. No frequency or missingness
    filtering is applied. Select variants to limit dense-matrix memory use.

    Examples
    --------
    >>> partners = read_genotype("chr7", format="pgen", variants=["rs1", "rs2"])
    >>> partners = read_genotype("chr7.raw", format="raw")
    """
    start = time.time()
    print("----------------", flush=True)
    print("READING PLINK GENOTYPE DATA", flush=True)
    print(f"File:\t{fileloc}", flush=True)
    print(f"Format:\t{format}", flush=True)
    print("----------------", flush=True)

    if format not in {"pgen", "bfile", "raw"}:
        raise ValueError("format must be 'pgen', 'bfile', or 'raw'")
    if filter_R2 is not None and pvar_R2_column is not None:
        raise ValueError("Use either filter_R2 or pvar_R2_column, not both")
    if (isinstance(R2_minimum, bool) or not isinstance(R2_minimum, Real)
            or not np.isfinite(R2_minimum) or not 0 <= R2_minimum <= 1):
        raise ValueError("R2_minimum must be between 0 and 1")
    if dosage_allele is None:
        dosage_allele = "counted" if format == "raw" else "alt"
    if dosage_allele not in {"alt", "ref", "counted"}:
        raise ValueError("dosage_allele must be 'alt', 'ref', or 'counted'")
    if dosage_allele == "counted" and format != "raw":
        raise ValueError("dosage_allele='counted' is only available for RAW input")
    if psamfileloc is not None and format != "pgen":
        raise ValueError("psamfileloc is only available for PGEN input")
    suffix = {"pgen": ".pgen", "bfile": ".bed", "raw": ".raw"}[format]
    source = str(Path(fileloc))
    prefix = source[:-len(suffix)] if source.endswith(suffix) else source
    path = Path(prefix + suffix)
    if not path.is_file():
        raise FileNotFoundError(path)
    inferred_raw = False
    if format == "bfile":
        if pvarfileloc is not None or pvar_R2_column is not None:
            raise ValueError("bfile uses BIM metadata; PVAR options are not applicable")
        metadata = pd.read_csv(prefix + ".bim", sep=r"\s+", header=None,
                               names=["CHROM", "ID", "CM", "POS", "ALT", "REF"],
                               dtype=str, keep_default_na=False).set_index("ID")
        fam = pd.read_csv(prefix + ".fam", sep=r"\s+", header=None,
                          dtype=str, keep_default_na=False)
        if fam.shape[1] != 6:
            raise ValueError("FAM must contain six columns")
        samples = _validate_ids(fam[1], "Sample IIDs")
    else:
        pvar_path = Path(pvarfileloc) if pvarfileloc is not None else Path(prefix + ".pvar")
        inferred_raw = format == "raw" and pvarfileloc is None and not pvar_path.is_file()
        if inferred_raw:
            if pvar_R2_column is not None:
                raise ValueError("pvar_R2_column requires a PVAR file; supply pvarfileloc.")
            if dosage_allele != "counted":
                raise ValueError("RAW REF/ALT orientation requires a PVAR file")
            metadata = _raw_variants(path)
        else:
            metadata = _read_pvar(pvar_path)
        if format == "pgen":
            samples = _validate_ids(
                _read_psam(psamfileloc if psamfileloc is not None else prefix + ".psam")["IID"],
                "Sample IIDs",
            )
    _validate_ids(metadata.index, "Variant IDs")
    if format == "raw":
        _, _, raw_ids, counted = _raw_header(path)
        _validate_ids(raw_ids, "RAW variant IDs")
        missing = raw_ids.difference(metadata.index)
        if len(missing):
            raise ValueError(f"RAW variant IDs not found in PVAR: {missing.tolist()}")
        available = metadata.loc[raw_ids]
    else:
        available = metadata
    if variants is None:
        selected = available
    else:
        ids = pd.Index([variants] if isinstance(variants, str) else list(variants))
        if len(ids):
            ids = _validate_ids(ids, "Selected variant IDs")
        missing = ids.difference(available.index)
        if len(missing):
            raise ValueError(f"Variant IDs not found in input: {missing.tolist()}")
        selected = available.loc[ids]
    if pvar_R2_column is not None:
        filter_R2 = _pvar_r2_scores(metadata, pvar_R2_column)
    if filter_R2 is not None:
        selected = _apply_r2_filter(selected,
            str(filter_R2) if isinstance(filter_R2, Path) else filter_R2, R2_minimum)
    if not inferred_raw:
        for column in ("REF", "ALT"):
            if (selected[column].isin(["", ".", "0"]).any()
                    or selected[column].str.contains(",", regex=False).any()):
                raise ValueError("Only biallelic variants with known REF and ALT are supported")
        if selected["REF"].eq(selected["ALT"]).any():
            raise ValueError("REF and ALT must be different")
    effect = (counted.reindex(selected.index) if dosage_allele == "counted"
              else selected["ALT" if dosage_allele == "alt" else "REF"])
    if format == "raw":
        genotype = _read_raw(path, metadata, effect).reindex(selected.index).T
    else:
        genotype = _read_binary(path, metadata, samples, effect).T
    print(f"Elapsed time for processing: {time.time() - start:.4f} seconds", flush=True)
    print()
    print(f"TOTAL TIME TAKEN: {time.time() - start:.4f} seconds", flush=True)
    return genotype 


class PLINKFileReader(GenomicsFileReader):
    """PLINK format decoding integrated with the common loading/QC pipeline."""

    def __init__(self, fileloc, *, format="raw", pvarfileloc=None,
                 pvar_rowskip=None, pvar_R2_column=None, filter_R2=None,
                 R2_minimum=0.5, simpleQC=True, load_types=("HLA", "SNP", "AA"),
                 dosage_allele="presence"):
        super().__init__(filter_R2, R2_minimum, simpleQC, load_types)
        self.fileloc = fileloc
        self.format = format
        self.pvarfileloc = pvarfileloc
        self.pvar_rowskip = pvar_rowskip
        self.pvar_R2_column = pvar_R2_column
        self.dosage_allele = dosage_allele
        self._source_filter_R2 = filter_R2

    def read(self):
        self.filter_R2 = self._source_filter_R2
        return self._load_and_process(
            self.fileloc, self._read_dataframe, "softcall", drop_alleles=True,
        )

    def _read_dataframe(self, fileloc, _):
        format = self.format
        pvarfileloc = self.pvarfileloc
        pvar_rowskip = self.pvar_rowskip
        pvar_R2_column = self.pvar_R2_column
        filter_R2 = self.filter_R2
        R2_minimum = self.R2_minimum
        load_types = self.load_types
        dosage_allele = self.dosage_allele
        if format not in {"raw", "pgen", "bfile"}:
            raise ValueError("format must be 'raw', 'pgen', or 'bfile'")
        if dosage_allele not in {"presence", "ref", "alt", "counted"}:
            raise ValueError("dosage_allele must be 'presence', 'ref', 'alt', or 'counted'")
        if dosage_allele == "counted" and format != "raw":
            raise ValueError("dosage_allele='counted' is only available for RAW input")
        if isinstance(load_types, str):
            load_types = (load_types,)
        if not load_types or not set(load_types).issubset({"HLA", "SNP", "AA"}):
            raise ValueError("load_types must select HLA, SNP, and/or AA")
        if not 0 <= R2_minimum <= 1:
            raise ValueError("R2_minimum must be between 0 and 1")
        if filter_R2 is not None and pvar_R2_column is not None:
            raise ValueError("Use either filter_R2 or pvar_R2_column, not both")

        path = Path(fileloc)
        suffix = {"raw": ".raw", "pgen": ".pgen", "bfile": ".bed"}[format]
        prefix = str(path)[:-len(suffix)] if str(path).endswith(suffix) else str(path)
        path = Path(prefix + suffix)
        if not path.is_file():
            raise FileNotFoundError(path)

        inferred_raw = False
        if format == "bfile":
            if pvarfileloc is not None or pvar_R2_column is not None or pvar_rowskip is not None:
                raise ValueError("bfile uses BIM metadata; PVAR options are not applicable")
            variants = pd.read_csv(prefix + ".bim", sep=r"\s+", header=None,
                                   names=["CHROM", "ID", "CM", "POS", "ALT", "REF"],
                                   dtype=str, keep_default_na=False).set_index("ID")
            sample_frame = pd.read_csv(prefix + ".fam", sep=r"\s+", header=None,
                                       dtype=str, keep_default_na=False)
            if sample_frame.shape[1] != 6:
                raise ValueError("FAM must contain six columns")
            samples = _validate_ids(sample_frame[1], "Sample IIDs")
        else:
            pvar_path = Path(pvarfileloc) if pvarfileloc is not None else Path(prefix + ".pvar")
            inferred_raw = format == "raw" and pvarfileloc is None and not pvar_path.is_file()
            if inferred_raw:
                if pvar_rowskip is not None or pvar_R2_column is not None:
                    raise ValueError("PVAR options require a PVAR file; supply pvarfileloc.")
                if dosage_allele in {"ref", "alt"}:
                    raise ValueError("REF/ALT orientation requires a PVAR file; use dosage_allele='counted' without PVAR.")
                variants = _raw_variants(path)
            else:
                variants = _read_pvar(pvar_path, pvar_rowskip)
            if format == "pgen":
                # PSAM permits ## metadata and either #FID IID or #IID headers.
                sample_frame = _read_psam(prefix + ".psam")
                samples = _validate_ids(sample_frame["IID"], "Sample IIDs")

        _validate_ids(variants.index, "Variant IDs")
        annotations = _add_variant_info(pd.DataFrame(index=variants.index))
        annotations["TYPE"] = variants.index.map(_variant_kind)
        snp_rows = annotations["TYPE"] == "SNP"
        # SNP names are opaque IDs, not AA encodings. The shared legacy parser
        # truncates underscore-separated names and can mistake their text for AA_POS.
        annotations.loc[snp_rows, "AA_ID"] = variants.index[snp_rows]
        annotations.loc[snp_rows, "AA_POS"] = np.nan
        ordinary_snps = snp_rows & ~variants.index.str.startswith(("SNP_", "SNPS_"))
        annotations.loc[ordinary_snps, ["GENE", "POS"]] = np.nan
        selected = variants.loc[annotations["TYPE"].isin(load_types)]
        for column in ("REF", "ALT"):
            if inferred_raw and column == "REF":
                continue
            if selected[column].isin(["", ".", "0"]).any() or selected[column].str.contains(",", regex=False).any():
                raise ValueError("Only biallelic variants with known REF and ALT are supported")
        if (selected["REF"] == selected["ALT"]).any():
            raise ValueError("REF and ALT must be different")
        if inferred_raw:
            effect = selected["ALT"].copy()
        elif dosage_allele == "counted":
            _, _, _, counted = _raw_header(path)
            effect = counted.reindex(selected.index)
        else:
            effect = _effect_alleles(selected, dosage_allele)
        dosage = (_read_raw(path, variants, effect) if format == "raw"
                  else _read_binary(path, variants, samples, effect))

        if pvar_R2_column is not None:
            self.filter_R2 = _pvar_r2_scores(variants, pvar_R2_column)
        alleles = pd.DataFrame({"alleleA": effect,
                                "alleleB": selected["REF"].where(effect == selected["ALT"], selected["ALT"])})
        if inferred_raw:
            alleles["alleleB"] = np.nan
        data = annotations.loc[dosage.index].join(alleles).join(dosage)
        data.index.name = "SNP"
        if "POS" in variants:
            data["POS"] = pd.to_numeric(variants["POS"].reindex(data.index), errors="raise")
        elif inferred_raw:
            data["POS"] = pd.to_numeric(data["POS"], errors="coerce")
        return data

    def _annotate_variants(self, dataframe, index_name):
        # PLINK annotation already includes source coordinates, exact SNP IDs,
        # and reader-specific type selection. Do not parse these names again.
        dataframe.index.name = index_name
        return dataframe

    def _prepare_data(self, hladat):
        if hasattr(hladat, "SNP"):
            block = hladat.SNP
            block.extradata.drop(columns=["alleleA", "alleleB"], inplace=True)
            all_snps = pd.concat([block.data, block.extradata]).reindex(block.info.index)
            extra_mask = all_snps.index.str.startswith(("SNP_", "SNPS_"))
            block.data = all_snps.loc[~extra_mask].copy()
            block.extradata = all_snps.loc[extra_mask].copy()
            block.extrainfo = block.info.loc[block.extradata.index].copy()
            block.info = block.info.loc[block.data.index].copy()
        return hladat

    def _apply_simple_qc(self, hladat):
        hladat.maf_filter(preserve_missing=True, include_extradata=True)


def _read_psam(path):
    with open(path, encoding="utf-8") as stream:
        rowskip = 0
        for line in stream:
            if not line.startswith("##"):
                break
            rowskip += 1
    frame = pd.read_csv(path, sep=r"\s+", skiprows=rowskip, dtype=str,
                        keep_default_na=False)
    frame = frame.rename(columns={"#IID": "IID", "#FID": "FID"})
    if "IID" not in frame:
        raise ValueError("PSAM must contain an IID column")
    return frame
