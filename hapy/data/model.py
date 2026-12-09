"""Prepare selected HLA features and covariates for modelling."""
from numbers import Integral

import numpy as np
import pandas as pd

from ..stats.preprocess import build_model_predictors, prepare_covar, sample_index
from ..stats.adapters.aa import _af_from_col
from .HLAdat import _checkAT_HLA_SNP


def _prepare_covariates(data, source):
    """Prepare covariates using their IID column or index."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{source} must be a pandas DataFrame.")
    if not data.columns.is_unique:
        raise ValueError(f"{source}: column names must be unique.")
    if "IID" in data:
        data = data.set_index("IID")
    data = prepare_covar(data, data.index)
    data.attrs = {}
    return data


def _check_marker_ids(select):
    """Check full marker IDs are nonempty strings with no duplicates. Return the IDs."""
    if not isinstance(select, (list, tuple, pd.Index)) or not len(select):
        raise ValueError("select must be a nonempty list of stored IDs.")
    if any(not isinstance(value, str) or not value.strip() for value in select):
        raise TypeError("Selected IDs must be nonempty strings.")
    if len(set(select)) != len(select):
        raise ValueError("Duplicate selections are not allowed.")
    return list(select)


def _get_hladata(data, kind):
    """Read matching genotype rows and annotations."""
    block = getattr(data, kind, None)
    if block is None or not isinstance(getattr(block, "data", None), pd.DataFrame) or not isinstance(getattr(block, "info", None), pd.DataFrame):
        raise TypeError(f"data must contain {kind}.data and {kind}.info dataframes.")
    if not block.data.index.equals(block.info.index):
        raise ValueError(f"{kind} data and info rows must match.")
    if not block.data.index.is_unique or not block.info.columns.is_unique:
        raise ValueError(f"{kind} marker IDs and annotation columns must be unique.")
    return block.data, block.info


def _position(value):
    """Keep numeric and insertion positions as text."""
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise TypeError("AA positions must be integers or nonempty strings.")
    if not str(value).strip():
        raise ValueError("AA positions must not be empty.")
    return str(value)


def _get_residue_labels(info):
    """Get the residue label for each info row, using marker suffixes if needed."""
    if "RESIDUE" in info:
        return info["RESIDUE"].astype(str)
    return pd.Series(info.index.astype(str).str.rsplit("_", n=1).str[-1], index=info.index)


def _check_marker(mask, label):
    """Check one marker matches and return its row number. Raise an error otherwise."""
    rows = np.flatnonzero(np.asarray(mask))
    if len(rows) != 1:
        raise ValueError(f"{label}: expected one stored marker, found {len(rows)}. Use an exact marker ID if ambiguous.")
    return int(rows[0])


def _check_AA_selection(info, select):
    """Check AA selections, allowing one residue or all residues at a position."""
    if not {"GENE", "AA_POS"}.issubset(info):
        raise ValueError("AA info must contain GENE and AA_POS.")
    residues = _get_residue_labels(info)
    selected = []
    all_positions = set()
    if isinstance(select, dict):
        if not select:
            raise ValueError("select must not be empty.")
        for gene, positions in select.items():
            if not isinstance(gene, str) or not isinstance(positions, dict) or not positions:
                raise ValueError("AA shorthand must map genes to position/residue dictionaries.")
            seen_positions = set()
            for position, residue in positions.items():
                position = _position(position)
                if position in seen_positions:
                    raise ValueError(f"Select {gene} position {position} only once.")
                seen_positions.add(position)
                if not isinstance(residue, str) or (residue != "all" and len(residue) != 1):
                    raise ValueError("Select one residue character or 'all' per AA position.")
                mask = info.GENE.astype(str).eq(gene) & info.AA_POS.astype(str).eq(position)
                if residue == "all":
                    labels = residues[mask & residues.str.len().eq(1)].unique()
                    if not len(labels):
                        raise ValueError(f"No stored residues at {gene} position {position}.")
                    all_positions.add((gene, position))
                else:
                    labels = [residue]
                for label in labels:
                    row = _check_marker(mask & residues.eq(label), f"{gene} {position} {label}")
                    selected.append((row, label))
    else:
        for marker in _check_marker_ids(select):
            row = _check_marker(info.index.astype(str) == marker, marker)
            selected.append((row, residues.iloc[row]))
    seen = set()
    features = []
    for row, residue in selected:
        gene, position = info.iloc[row][["GENE", "AA_POS"]]
        if pd.isna(gene) or pd.isna(position):
            raise ValueError("Selected AA markers need gene and position annotations.")
        if len(residue) != 1:
            raise ValueError(f"{info.index[row]} does not identify a single residue.")
        key = (str(gene), str(position))
        # Different full IDs can still describe the same biological position.
        if key in seen and key not in all_positions:
            raise ValueError(f"Select only one residue at {gene} position {position}.")
        seen.add(key)
        details = dict(marker=str(info.index[row]), gene=str(gene), position=str(position), residue=residue)
        if key in all_positions:
            details["reference_group"] = f"{gene}_{position}"
        features.append((row, f"{gene}_{position}_{residue}", details))
    return features


def _get_dosage(data, info, row, call_type):
    """Extract one marker without frequency filtering or reference dropping."""
    values = data.iloc[row].drop(labels=["alleleA", "alleleB"], errors="ignore").copy()
    values.index = sample_index(values.index, source="Genotypes")
    if call_type == "softcall":
        return pd.to_numeric(values, errors="raise").astype(float)
    if call_type != "hardcall":
        raise ValueError("data.type must be 'hardcall' or 'softcall'.")
    # Hapy hardcalls use IID and IID.1 for the two chromosome copies.
    ids = [iid for iid in values.index if not (iid.endswith(".1") and iid[:-2] in values.index)]
    if any(iid + ".1" not in values.index for iid in ids):
        raise ValueError("Hardcalls require a complete IID / IID.1 column pair per sample.")
    if len(ids) * 2 != len(values):
        raise ValueError("Ambiguous hardcall sample column pairs.")
    labels = info.iloc[row]
    presence = labels.get("alleleA")
    absence = labels.get("alleleB")
    if pd.notna(presence) and pd.notna(absence) and presence != absence:
        # A/T imputation uses T for presence, even when it is alleleB.
        alleles = info.iloc[[row]]
        if _checkAT_HLA_SNP(alleles["alleleA"], alleles["alleleB"]):
            presence, absence = absence, presence
        coding = {presence: 1., absence: 0.}
    else:
        coding = {"P": 1., "p": 1., "T": 1., "A": 0., "a": 0.}
    missing = values.isna() | values.isin(["?", "0", "N", "-"])
    unknown = ~missing & ~values.isin(coding)
    if unknown.any():
        raise ValueError(f"Unsupported hardcall states for {info.index[row]}: {values[unknown].unique().tolist()}")
    values = values.map(coding)
    first = values.reindex(ids).to_numpy()
    second = values.reindex([iid + ".1" for iid in ids]).to_numpy()
    return pd.Series(first + second, index=pd.Index(ids, name="IID"))


def _extract_HLA_AA(data, kind, select):
    """Extract the selected HLA or AA dosages and keep their marker details."""
    geno, info = _get_hladata(data, kind)
    if kind == "AA":
        selected = _check_AA_selection(info, select)
    else:
        selected = []
        for marker in _check_marker_ids(select):
            mask = info.index.astype(str) == marker
            if "AA_ID" in info:
                mask = mask | info.AA_ID.astype(str).eq(marker).to_numpy()
            row = _check_marker(mask, marker)
            selected.append((row, marker, dict(marker=str(info.index[row]), id=marker)))
        if len({row for row, _, _ in selected}) != len(selected):
            raise ValueError("Duplicate allele selections identify the same stored marker.")
    columns, features = {}, {}
    for row, name, details in selected:
        if name in columns:
            raise ValueError(f"Duplicate output column: {name}")
        columns[name] = _get_dosage(geno, info, row, getattr(data, "type", None))
        features[name] = dict(kind=kind, **details)
    return [(kind, pd.DataFrame(columns))], features


def _extract_motif(data, select):
    """Extract one motif or all motifs per gene from built motif outputs."""
    if not isinstance(data, dict) or not data or not isinstance(select, dict) or set(data) != set(select):
        raise ValueError("Motif data and select must be dictionaries with the same gene keys.")
    parts, features = [], {}
    for gene, source in data.items():
        motif = select[gene]
        if not isinstance(gene, str) or not isinstance(motif, str) or not motif:
            raise ValueError("Each gene must select one motif sequence or 'all'.")
        if isinstance(source, pd.DataFrame):
            if source.attrs.get("gene") != gene:
                raise ValueError(f"Motif dataframe for {gene} needs matching gene metadata from its builder.")
            if not source.columns.is_unique or (motif != "all" and motif not in source):
                raise ValueError(f"Unknown or duplicate motif {motif} for {gene}.")
            motifs = list(source.columns) if motif == "all" else [motif]
        else:
            geno, info = _get_hladata(source, "AA")
            if not {"GENE", "MOTIF"}.issubset(info) or not info.GENE.astype(str).eq(gene).all():
                raise ValueError(f"Expected a built motif HLAdata object for {gene}.")
            motifs = list(info.MOTIF) if motif == "all" else [motif]
        if not motifs:
            raise ValueError(f"No stored motifs for {gene}.")
        columns = {}
        for label in motifs:
            if not isinstance(label, str) or not label:
                raise ValueError(f"Motif sequences for {gene} must be nonempty strings.")
            name = f"{gene}_{label}"
            if isinstance(source, pd.DataFrame):
                dosage = pd.to_numeric(source[label], errors="raise").copy()
                dosage.index = sample_index(dosage.index, source=gene)
                details = dict(gene=gene, motif=label, positions=source.attrs.get("positions"))
            else:
                row = _check_marker(info.MOTIF.eq(label), f"{gene} motif {label}")
                dosage = _get_dosage(geno, info, row, source.type)
                details = dict(gene=gene, motif=label, marker=str(info.index[row]), positions=info.iloc[row].get("AA_POS"))
            if motif == "all":
                details["reference_group"] = gene
            columns[name] = dosage
            features[name] = dict(kind="motif", **details)
        parts.append((gene, pd.DataFrame(columns)))
    return parts, features


def model_dataframe(data, *, kind, select, covar=None, y=None,
                    samples="intersection", dropna=False, verbose=True):
    """Combine selected genetic dosages, covariates and phenotype by sample ID.

    Parameters
    ----------
    data : HLAdata or dict
        HLAdata for AA or HLA selection. For motifs, gene names mapped to
        built motif HLAdata objects or sample-by-motif dataframes.
    kind : {'AA', 'HLA', 'motif'}
        One feature type to extract.
    select : list or dict
        Full AA marker IDs, gene/position/residue dictionaries, or stored HLA
        IDs. Use 'all' as a position's residue to include every stored residue.
        For motifs, map each gene to one sequence or 'all' for its built motifs.
    covar : pandas.DataFrame, optional
        Covariates indexed by IID or containing an IID column. Phenotype
        and interaction variables can be included in this table.
    y : pandas.Series, optional
        Phenotype indexed by IID. Its name is preserved, or Y if unnamed.
    samples : {'intersection', 'union'}, default 'intersection'
        Keep shared sample IDs or all sample IDs across supplied inputs.
    dropna : bool, default False
        Remove rows with missing values after combining the inputs.
    verbose : bool, default True
        Print sample counts, missing values and rows removed.

    Returns
    -------
    pandas.DataFrame
        Selected dosages and covariate columns indexed by IID. Source details
        and merge counts are in attrs['features'] and attrs['sample_summary'].
        Feature details include AF, MAF and the number of observed samples.
        For 'all' groups, attrs['references'] records the column with the largest
        total dosage on the returned samples. Ties use stored order; groups
        with no observed copies have no reference. Reference columns are retained.
        Values are not recoded, scaled or filtered by frequency.
    """
    if kind not in ("AA", "HLA", "motif"):
        raise ValueError("kind must be 'AA', 'HLA' or 'motif'.")
    if samples not in ("intersection", "union"):
        raise ValueError("samples must be 'intersection' or 'union'.")
    if not isinstance(dropna, bool) or not isinstance(verbose, bool):
        raise TypeError("dropna and verbose must be booleans.")
    parts, features = _extract_motif(data, select) if kind == "motif" else _extract_HLA_AA(data, kind, select)
    if covar is not None:
        parts.append(("Covariates", _prepare_covariates(covar, "Covariates")))
    if y is not None:
        if not isinstance(y, pd.Series):
            raise TypeError("y must be a pandas Series indexed by IID.")
        phenotype = y.copy()
        phenotype.index = sample_index(phenotype.index, source="Phenotype")
        phenotype.name = "Y" if phenotype.name is None else phenotype.name
        parts.append(("Phenotype", phenotype.to_frame()))
    sample_ids = parts[0][1].index
    names = []
    for source, geno_df in parts:
        geno_df.index = sample_index(geno_df.index, source=source)
        names.extend(geno_df.columns)
        sample_ids = (sample_ids.intersection(geno_df.index, sort=False) if samples == "intersection"
                      else sample_ids.union(geno_df.index, sort=False))
    # Repeated column names could silently select the wrong modelling variable.
    if not pd.Index(names).is_unique:
        raise ValueError("Selected features, covariates and phenotype must have distinct column names.")
    tables = []
    summary = dict(samples=samples, inputs={}, n_before_dropna=len(sample_ids))
    for source, geno_df in parts:
        aligned = geno_df.reindex(sample_ids).copy()
        aligned.attrs = {}
        tables.append(aligned)
        summary["inputs"][source] = dict(n_input=len(geno_df),
            n_excluded=int((~geno_df.index.isin(sample_ids)).sum()),
            n_unmatched=int((~sample_ids.isin(geno_df.index)).sum()),
            n_missing_rows=int(aligned.isna().any(axis=1).sum()),
            n_missing_matched_rows=int(geno_df.reindex(sample_ids[sample_ids.isin(geno_df.index)]).isna().any(axis=1).sum()))
    other_data = pd.concat(tables[1:], axis=1) if len(tables) > 1 else None
    model_df = build_model_predictors(tables[0], other_data)
    summary["missing_values"] = {name: int(count) for name, count in model_df.isna().sum().items()}
    summary["n_missing_rows"] = int(model_df.isna().any(axis=1).sum())
    if dropna:
        model_df = model_df.dropna()
    summary.update(n_dropped_na=len(sample_ids) - len(model_df), n_used=len(model_df))
    # Use observed dosages in the final table; missing calls are not absence.
    for name, details in features.items():
        dosage = model_df[name]
        af = _af_from_col(dosage)
        details.update(af=af, maf=float(np.minimum(af, 1 - af)),
                       n_observed=int(dosage.notna().sum()))
    groups = {}
    for name, details in features.items():
        if "reference_group" in details:
            groups.setdefault(details["reference_group"], []).append(name)
    references = {}
    for group, columns in groups.items():
        counts = model_df[columns].sum(axis=0)
        reference = counts.idxmax() if counts.max() > 0 else None
        references[group] = reference
        for name in columns:
            features[name]["is_reference"] = name == reference
    model_df.attrs = dict(features=features, sample_summary=summary, references=references)
    if verbose:
        print(f"Samples: {samples}; {len(sample_ids)} before removing missing values.")
        for source, counts in summary["inputs"].items():
            details = [f"{counts['n_input']} input samples"]
            if counts["n_excluded"]:
                details.append(f"{counts['n_excluded']} excluded")
            if counts["n_unmatched"]:
                details.append(f"{counts['n_unmatched']} without matching IDs")
            if counts["n_missing_matched_rows"]:
                details.append(f"{counts['n_missing_matched_rows']} matched samples with missing values")
            print(f"{source}: " + "; ".join(details) + ".")
        if any(summary["missing_values"].values()):
            print(f"Missing values by column: {summary['missing_values']}")
        if summary["n_dropped_na"]:
            print(f"Removed {summary['n_dropped_na']} incomplete samples; kept {len(model_df)} samples.")
        else:
            print(f"Kept {len(model_df)} samples.")
        for name, details in features.items():
            message = f"{name}: AF={details['af']:.6g}"
            if details["n_observed"] != len(model_df):
                message += f"; {details['n_observed']} observed samples"
            print(message + ".")
        for group, reference in references.items():
            if reference is None:
                print(f"{group}: no reference category; no observed copies.")
            else:
                print(f"{group}: reference category {reference} (column retained).")
    return model_df
