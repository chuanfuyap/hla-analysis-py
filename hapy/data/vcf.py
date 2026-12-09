"""Read VCF files into hapy dosage matrices."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from .HLAdat import HLAdata
from .io import _add_variant_info
from .plink import PLINKFileReader, _effect_alleles, _validate_ids, _variant_kind

__all__ = ["read_vcf"]


def read_vcf(fileloc, *, filter_R2=None, R2_minimum=0.5, simpleQC=False,
             load_types=("HLA", "SNP", "AA"), dosage_allele="presence") -> HLAdata:
    """Read a VCF file into HLAdata.

    Parameters
    ----------
    fileloc : str or pathlib.Path
        VCF filename. Compressed VCF files are also accepted.
    filter_R2 : str, pandas.DataFrame or None, default None
        Optional imputation R2 scores, as in other hapy readers.
    R2_minimum : float, default 0.5
        R2 threshold.
    simpleQC : bool, default False
        Whether to apply the minimum count filter of 10.
    load_types : tuple[str, ...], default ('HLA', 'SNP', 'AA')
        Types of data to load. Selection precedes dosage extraction.
    dosage_allele : {"presence", "ref", "alt"}, default "presence"
        As in read_plink: counts P or T for HLA/AA A/P or A/T pairs.
        Other encodings count ALT. REF and ALT options apply to all markers.

    Returns
    -------
    HLAdata
        Unphased dosages with marker annotations and missing calls as NaN.

    Notes
    -----
    Experimental feature.

    Requires the optional dependency installed using
    ``pip install 'hla-hapy[vcf]'``. Selected variants must be biallelic and
    use the diploid 0–2 dosage scale. DS is used when present on a record;
    otherwise GT is converted to dosage. Missing DS is kept missing, and
    missing or partial GT calls are kept missing. Phase is not retained.
    Sample and variant IDs must be nonempty and unique.

    Examples
    --------
    >>> hladat = read_vcf("imputed.vcf.gz", load_types=("HLA", "AA"))
    """
    return VCFFileReader(
        fileloc, filter_R2=filter_R2, R2_minimum=R2_minimum,
        simpleQC=simpleQC, load_types=load_types, dosage_allele=dosage_allele,
    ).read()


class VCFFileReader(PLINKFileReader):
    """Decode VCF records using the PLINK reader's preparation and QC."""

    def _read_dataframe(self, fileloc, _):
        try:
            from cyvcf2 import VCF
        except ModuleNotFoundError as exc:
            # Preserve import failures unrelated to the optional dependency.
            if exc.name != "cyvcf2":
                raise
            raise ImportError(
                "VCF reading requires cyvcf2. "
                "Install it using: pip install 'hla-hapy[vcf]'"
            ) from exc

        if self.dosage_allele not in {"presence", "ref", "alt"}:
            raise ValueError("dosage_allele must be 'presence', 'ref', or 'alt'")
        if not self.load_types or not set(self.load_types).issubset({"HLA", "SNP", "AA"}):
            raise ValueError("load_types must select HLA, SNP, and/or AA")
        if not np.isfinite(self.R2_minimum) or not 0 <= self.R2_minimum <= 1:
            raise ValueError("R2_minimum must be between 0 and 1")
        if not Path(fileloc).is_file():
            raise FileNotFoundError(fileloc)

        names, rows, metadata = [], [], []
        with closing(VCF(str(fileloc), gts012=True, strict_gt=True)) as vcf:
            samples = _validate_ids(vcf.samples, "Sample IIDs")
            for record in vcf:
                marker = record.ID
                # Reject missing IDs before classification; never invent marker IDs.
                if marker is None or marker in {"", ".", "NA"}:
                    raise ValueError("Variant IDs must be nonempty, unique, non-missing identifiers")
                if _variant_kind(marker) not in self.load_types:
                    continue
                if (len(record.ALT) != 1 or record.REF in {"", ".", "0"}
                        or record.ALT[0] in {"", ".", "0"}
                        or record.REF == record.ALT[0]):
                    raise ValueError(f"{marker}: only biallelic variants with distinct, known REF and ALT are supported")

                if "DS" in record.FORMAT:
                    values = record.format("DS")
                    if values.shape != (len(samples), 1):
                        raise ValueError(f"{marker}: expected one DS value per sample")
                    values = np.array(values[:, 0], dtype=np.float64, copy=True)
                elif "GT" in record.FORMAT:
                    # Strict GT marks partial calls unknown instead of reference.
                    values = np.array(record.gt_types, dtype=np.float64, copy=True)
                    missing = values == 3
                    alleles = record.genotype.array()[:, :-1]
                    ploidy = np.sum(alleles != -2, axis=1)
                    if np.any((ploidy != 2) & ~missing):
                        raise ValueError(f"{marker}: expected diploid genotypes")
                    values[missing] = np.nan
                else:
                    raise ValueError(f"{marker}: record has neither DS nor GT")
                if np.any(np.isinf(values) | (values < 0) | (values > 2)):
                    raise ValueError(f"{marker}: dosage outside [0, 2]")
                names.append(marker)
                rows.append(values)
                metadata.append((record.REF, record.ALT[0], record.POS))

        if names:
            _validate_ids(names, "Variant IDs")
        variants = pd.DataFrame(metadata, index=pd.Index(names, dtype=str),
                                columns=["REF", "ALT", "POS"])
        effect = _effect_alleles(variants, self.dosage_allele)
        values = np.asarray(rows, dtype=np.float64).reshape(len(names), len(samples))
        reverse = effect.ne(variants["ALT"]).to_numpy()
        np.subtract(2.0, values, out=values, where=reverse[:, None])
        dosage = pd.DataFrame(values, index=variants.index, columns=samples)
        # The shared parser expects at least one row; provide the same columns
        # explicitly for an empty selection so it can still return HLAdata.
        if names:
            annotations = _add_variant_info(pd.DataFrame(index=variants.index))
        else:
            annotations = pd.DataFrame(index=variants.index,
                columns=["AA_ID", "TYPE", "GENE", "AA_POS", "POS"])
        annotations["TYPE"] = variants.index.map(_variant_kind)
        snps = annotations["TYPE"].eq("SNP")
        annotations.loc[snps, "AA_ID"] = variants.index[snps]
        annotations.loc[snps, "AA_POS"] = np.nan
        ordinary = snps & ~variants.index.str.startswith(("SNP_", "SNPS_"))
        annotations.loc[ordinary, "GENE"] = np.nan
        annotations["POS"] = variants["POS"]
        alleles = pd.DataFrame({"alleleA": effect,
            "alleleB": variants["REF"].where(effect.eq(variants["ALT"]), variants["ALT"])})
        data = annotations.join(alleles).join(dosage)
        data.index.name = "SNP"
        return data
