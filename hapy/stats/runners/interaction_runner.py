"""
Interaction runner with progress reporting.

Pairwise:
- prints total task count (A_cols × B_cols over variant pairs, after optional pair_filter)
- updates progress as results complete
- reports genotype AFs or COV predictor means on final modelling rows

Omnibus:
- AA-only block omnibus rule enforced

Conditional A-side adjustment:
- optional same-kind condition_on variants are built from adapter_a
- conditioning columns are appended to the covariate dataframe
- any task whose tested A variant is in condition_on is skipped entirely
"""

from __future__ import annotations

import time
from copy import copy
from ..preprocess import prepare_analysis
from ...data.model import _get_dosage
from functools import partial
import numpy as np
import pandas as pd

from ..parallel import parallel_imap_batched
from ..progress import ProgressPrinter, format_seconds
from ..preprocess import prepare_phenotypes, prepare_y, prepare_covar, make_model_table, sample_index
from ..models.interaction import fit_pairwise_interaction, fit_block_omnibus_interaction, _failed_result
from ..adapters.aa import AAAdapter, aa_frequency
from ..models._residue import can_reverse, reverse_interaction
from .standard_runner import _many_saving_message, _shared_genotype


def _af_safe(series: pd.Series) -> float:
    if not pd.api.types.is_numeric_dtype(series):
        return np.nan
    return float(series.mean() / 2.0)

def _predictor_summary(series: pd.Series, kind: str, prefix: str) -> dict:
    """Report genotype AF, numeric covariate mean or a binary proportion.

    DF partners use the genotype-dosage convention; COV marks covariates.
    Binary categoricals report the second level; other categorical sizes are NaN.
    """
    if kind != "COV":
        return {f"{prefix}_AF": _af_safe(series)}
    if (not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)):
        proportion = np.nan
        levels = pd.Categorical(series).categories
        n = int(series.notna().sum())
        if len(levels) == 2 and n:
            proportion = float(series.eq(levels[1]).sum() / n)
        return {f"{prefix}_proportion": proportion}
    value = np.nan
    if pd.api.types.is_numeric_dtype(series):
        mean = series.mean()
        if pd.notna(mean):
            value = float(mean)
    return {f"{prefix}_mean": value}


def _clean_output(dataframe: pd.DataFrame) -> pd.DataFrame:
    df = dataframe.drop(columns=["N_total"], errors="ignore")
    if df.empty:
        return df
    if df.N_missing_Y.nunique()==1 and df.N_missing_Y.unique()[0]==0:
        df = df.drop(columns = ['N_missing_Y'])
    if df.N_dropped_other.nunique()==1 and df.N_dropped_other.unique()[0]==0:
        df = df.drop(columns = ['N_dropped_other'])

    if "INFO" in df:
        df["INFO"] = df["INFO"].replace("", np.nan)
    keep = set()
    if "INFO" in df and df["INFO"].notna().any():
        keep.update(("P-value", "Statistic", "LR_p", "DoF", "Beta", "StdErr",
                     "CI-lower", "CI-upper", "Variant_p", "Variant_Beta",
                     "Partner_p", "Partner_Beta"))
    df = df.drop(columns=[c for c in df if c not in keep and df[c].isna().all()])
    if "INFO" in df:
        df = df[[c for c in df.columns if c != "INFO"] + ["INFO"]]

    return df


def _order_interaction_output(out: pd.DataFrame) -> pd.DataFrame:
    """Order the already named interaction output columns."""
    first = [
        "VARIANT", "GENE", "AA_POS", "Amino_Acids", "Ref_AA", "AAcount","HLA_AF","MAF", "AA_AF",
        "Variant_col", "Partner_col", "Partner_mean", "Partner_proportion", "Partner_AF",
        "P-value", "Statistic", "Beta", "StdErr", "CI-lower", "CI-upper", "DoF",
        "Variant_p", "Variant_Beta", "Partner_p", "Partner_Beta",
    ]
    last = ["N_used", "N_case", "N_control", "INFO"]
    first = [c for c in first if c in out.columns]
    last = [c for c in last if c in out.columns]
    middle = [c for c in out.columns if c not in first + last]
    return out[first + middle + last]


def _normalize_condition_on(condition_on) -> list[str]:
    if condition_on is None:
        return []
    if isinstance(condition_on, str):
        return [condition_on]
    if isinstance(condition_on, (list, tuple, set, pd.Index, np.ndarray)):
        return [str(x) for x in condition_on]
    raise TypeError("condition_on must be None, a string, or a list-like of strings.")


def _safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(name))


def _build_condition_covariates(adapter_a, hladat, variant_ids: list[str], sample_index) -> tuple[pd.DataFrame | None, list[str]]:
    if not variant_ids:
        return None, []

    parts: list[pd.DataFrame] = []
    cond_cols: list[str] = []

    for vid in variant_ids:
        geno_df, _meta = adapter_a.build_geno(hladat, vid, sample_index=sample_index)
        if geno_df is None or geno_df.shape[1] == 0:
            continue

        prefix = f"COND_A_{_safe_name(vid)}"
        renamed = geno_df.copy()
        renamed.columns = [f"{prefix}__{_safe_name(c)}" for c in renamed.columns]
        parts.append(renamed)
        cond_cols.extend(list(renamed.columns))

    if not parts:
        return None, []

    cond_df = pd.concat(parts, axis=1)
    return cond_df, cond_cols


def _run_omnibus_task(task, *, state: dict) -> dict:
    """
    Run one omnibus interaction task.

    A task always tests:
    - one single partner column
    - against one multi-column AA block

    Returns one output row as a dict.
    """
    a_blocks = state["a_blocks"]
    b_blocks = state["b_blocks"]
    yser = state["yser"]
    if state["partner_kind"] == "COV":
        state = _covariate_partner_state(state, task[4])
    covdf_model = state["covdf_model"]
    baseline_covars_model = state["baseline_covars_model"]
    kind = state["kind"]
    partner_kind = state["partner_kind"]
    config = state["config"]
    tag = task[0]

    if tag == "A_BLOCK":
        # Task layout:
        # ("A_BLOCK", a_id, block_cols, b_id, partner_col)
        #
        # Here:
        # - A is the AA block
        # - B contributes the partner column
        _, a_id, block_cols, b_id, partner_col = task
        a_df, a_meta = a_blocks[a_id]
        b_df, b_meta = b_blocks[b_id]

        # Build genotype design:
        # - one partner column from B
        # - all AA block columns from A
        geno = pd.concat([b_df[[partner_col]], a_df[block_cols]], axis=1)

        # Join genotype data with phenotype/covariates and compute QC
        abt, qc = make_model_table(geno, yser, covdf_model,
                                   prepared=state.get("samples_prepared", False))

        # Start output row with QC metrics
        row = {}
        row.update(qc)

        # Add metadata describing this interaction test
        row.update(
            {
                **{k: v for k, v in a_meta.items()
                   if k not in {"AAcount", "VARIANT", "INFO"}},
                "VARIANT": a_id,
                "Partner_col": partner_col,
                ("Partner_mean" if partner_kind == "COV" else "Partner_AF"): np.nan,
                **{f"Partner_{k}": v for k, v in b_meta.items()
                   if k not in {"AAcount", "VARIANT"}},
            }
        )

        row["AA_AF"] = np.nan
        if partner_kind == "AA":
            row["Partner_AA_AF"] = np.nan

        # If no rows remain after merging / NA filtering, return empty stats
        if abt.shape[0] == 0:
            row.update(_failed_result("no complete-case samples", omnibus=True))
            return row
        full, _ = state["a_full_blocks"][a_id]
        if "residue_labels" in full.attrs:
            row["AA_AF"] = aa_frequency(full, abt.index)
        if partner_kind == "AA":
            other, _ = state["b_full_blocks"][b_id]
            row["Partner_AA_AF"] = aa_frequency(other, abt.index)
        row.update(_predictor_summary(abt[partner_col], partner_kind, "Partner"))

        # Fit omnibus interaction model:
        # partner_col x all block_cols jointly
        row.update(fit_block_omnibus_interaction(abt, partner_col, block_cols, baseline_covars_model, config.model_type))
        return row

    # B_BLOCK case
    #
    # Task layout:
    # ("B_BLOCK", a_id, partner_col, b_id, block_cols)
    #
    # Here:
    # - B is the AA block
    # - A contributes the partner column
    _, a_id, partner_col, b_id, block_cols = task
    a_df, a_meta = a_blocks[a_id]
    b_df, b_meta = b_blocks[b_id]

    # Build genotype design:
    # - one partner column from A
    # - all AA block columns from B
    geno = pd.concat([a_df[[partner_col]], b_df[block_cols]], axis=1)

    # Join genotype data with phenotype/covariates and compute QC
    abt, qc = make_model_table(geno, yser, covdf_model,
                                   prepared=state.get("samples_prepared", False))

    # Start output row with QC metrics
    row = {}
    row.update(qc)

    # Add metadata describing this interaction test
    row.update(
        {
            **{k: v for k, v in b_meta.items()
               if k not in {"AAcount", "VARIANT", "INFO"}},
            "VARIANT": b_id,
            "Partner_col": partner_col,
            "Partner_AF": np.nan,
            **{f"Partner_{k}": v for k, v in a_meta.items()
               if k not in {"AAcount", "VARIANT"}},
        }
    )



    row["AA_AF"] = np.nan
    if kind == "AA":
        row["Partner_AA_AF"] = np.nan

    # If analysis table is empty, return row with NA stats
    if abt.shape[0] == 0:
        row.update(_failed_result("no complete-case samples", omnibus=True))
        return row
    full, _ = state["b_full_blocks"][b_id]
    if "residue_labels" in full.attrs:
        row["AA_AF"] = aa_frequency(full, abt.index)
    if kind == "AA":
        other, _ = state["a_full_blocks"][a_id]
        row["Partner_AA_AF"] = aa_frequency(other, abt.index)
    row.update(_predictor_summary(abt[partner_col], kind, "Partner"))


    # Fit omnibus interaction model:
    # partner_col x all block_cols jointly
    row.update(fit_block_omnibus_interaction(abt, partner_col, block_cols, baseline_covars_model, config.model_type))
    return row


def _aa_pair_metadata(row, state, a_id, ac, b_id, bc, index):
    """Refresh AA frequencies on the actual pair's complete-case samples."""
    if "a_full_blocks" not in state:
        return
    for side, variant, col, prefix, kind in (
        ("a", a_id, ac, "", state["kind"]),
        ("b", b_id, bc, "Partner_", state["partner_kind"]),
    ):
        if kind != "AA":
            continue
        full, meta = state[f"{side}_full_blocks"][variant]
        if "residue_labels" not in full.attrs:
            continue
        ref_col = full.attrs.get("reference_column")
        extra = state.get("residue", False) and col == ref_col
        row[f"{prefix}AA_AF"] = aa_frequency(full, index, tested=col if extra else None)
        if extra:
            row[f"{prefix}Ref_AA"] = f"tested: {full.attrs['residue_labels'][col]}"


def _covariate_partner_state(state, partner):
    """Keep other adjustment columns while adding the tested COV partner once."""
    if state["partner_kind"] != "COV" or state.get("cov_partner") == partner:
        return state
    local = dict(state)
    local["cov_partner"] = partner
    local["covdf_model"] = state["covdf_model"].drop(columns=[partner], errors="ignore")
    local["baseline_covars_model"] = [c for c in state["baseline_covars_model"] if c != partner]
    return local


def _run_residue_pairs(task, state):
    """Keep all residue combinations for a position pair in the existing worker."""
    a_id, pairs, b_id, _ = task
    if state["partner_kind"] == "COV" and "cov_partner" not in state:
        rows = {}
        for bc in dict.fromkeys(bc for ac, bc in pairs):
            selected = tuple(pair for pair in pairs if pair[1] == bc)
            local = _covariate_partner_state(state, bc)
            for key in ("b_blocks", "b_full_blocks"):
                frame, meta = state[key][b_id]
                local[key] = {b_id: (frame[[bc]], meta)}
            rows.update(zip(selected, _run_residue_pairs((a_id, selected, b_id, None), local)))
        return [rows[pair] for pair in pairs]
    a_full, _ = state["a_full_blocks"][a_id]
    b_full, _ = state["b_full_blocks"][b_id]
    # Reuse one ABT when all residue/partner columns share a missingness mask.
    # Otherwise retain the original per-combination complete-case construction.
    occupied = set(a_full.columns) | set(state["baseline_covars_model"]) | {"Y"}
    b_names = {}
    for col in b_full.columns:
        alias = str(col)
        while alias in occupied:
            alias = "_partner_" + alias
        occupied.add(alias)
        b_names[col] = alias
    genotype = pd.concat([a_full, b_full.rename(columns=b_names)], axis=1)
    prepared = None
    if state.get("samples_prepared", False):
        same_missingness = True
    else:
        missing = genotype.isna()
        same_missingness = missing.any(axis=1).equals(missing.all(axis=1))
    if same_missingness:
        shared, qc = make_model_table(genotype, state["yser"], state["covdf_model"],
                                      prepared=state.get("samples_prepared", False))
        prepared = (shared, qc, b_names)
    groups = {}
    for ac, bc in pairs:
        source = []
        reverse = []
        for side, variant, col in (("a", a_id, ac), ("b", b_id, bc)):
            full, _ = state[f"{side}_full_blocks"][variant]
            original = list(full.attrs.get("test_columns", full.columns))
            is_reverse = (col == full.attrs.get("reference_column")
                          and len(original) == 1 and len(full.columns) == 2)
            source.append(original[0] if is_reverse else col)
            reverse.append(is_reverse)
        groups.setdefault(tuple(source), []).append((ac, bc, source, reverse))
    rows = {}
    for group in groups.values():
        fitted = {}
        for ac, bc, source, reverse in group:
            rows[(ac, bc)] = _fit_residue_pair(a_id, ac, b_id, bc, source, reverse, fitted, state, prepared)
    return [rows[pair] for pair in pairs]


def _fit_residue_pair(a_id, ac, b_id, bc, source, reverse, fitted, state, prepared):
    key = tuple(source)
    inferred = None
    if any(reverse) and key in fitted:
        old_row, model, abt = fitted[key]
        # The opposite residue can have a different missingness pattern.
        # Validate against its own final modelling rows before inferring.
        a_full, _ = state["a_full_blocks"][a_id]
        b_full, _ = state["b_full_blocks"][b_id]
        target_bc = bc if ac != bc else "__partner_dosage"
        if prepared is not None:
            target = prepared[0]
        else:
            target, _ = make_model_table(pd.concat([a_full[[ac]], b_full[[bc]].rename(columns={bc: target_bc})], axis=1),
                                         state["yser"], state["covdf_model"],
                                         prepared=state.get("samples_prepared", False))
        valid = (model is not None and pd.notna(old_row.get("P-value"))
                 and target.index.equals(abt.index))
        for side, variant, col, source_col, flip in zip(("a", "b"), (a_id, b_id), (ac, bc), source, reverse):
            if flip and valid:
                full, _ = state[f"{side}_full_blocks"][variant]
                valid = can_reverse(target, full[source_col].reindex(target.index),
                                    full[col].reindex(target.index), model, state["config"].model_type,
                                    state["baseline_covars_model"])
        if valid:
            model_bc = prepared[2][source[1]] if prepared is not None else (source[1] if source[0] != source[1] else "__partner_dosage")
            inferred = reverse_interaction(old_row, model, source[0], model_bc, *reverse)
        if inferred is not None:
            if "Variant_col" in inferred:
                inferred["Variant_col"] = ac
            inferred["Partner_col"] = bc
            _aa_pair_metadata(inferred, state, a_id, ac, b_id, bc, abt.index)
            b_full, _ = state["b_full_blocks"][b_id]
            inferred.update(_predictor_summary(b_full[bc].reindex(abt.index), state["partner_kind"], "Partner"))
    if inferred is None:
        row, model, abt = _run_pairwise_task((a_id, ac, b_id, bc), state=state, _details=True, _prepared=prepared)
        fitted[(ac, bc)] = (row, model, abt)
        return row
    return inferred


def _run_pairwise_task(task: tuple[str, str, str, str], *, state: dict, _details=False, _prepared=None) -> dict:
    if isinstance(task[1], tuple):
        return _run_residue_pairs(task, state)
    state = _covariate_partner_state(state, task[3])
    a_blocks = state["a_blocks"]
    b_blocks = state["b_blocks"]
    yser = state["yser"]
    covdf_model = state["covdf_model"]
    baseline_covars_model = state["baseline_covars_model"]
    kind = state["kind"]
    partner_kind = state["partner_kind"]
    config = state["config"]
    a_id, ac, b_id, bc = task
    a_df, a_meta = state.get("a_full_blocks", a_blocks)[a_id]
    b_df, b_meta = state.get("b_full_blocks", b_blocks)[b_id]

    if _prepared is not None:
        abt, qc, b_names = _prepared
        model_bc = b_names[bc]
    else:
        model_bc = bc if ac != bc else "__partner_dosage"
        geno = pd.concat([a_df[[ac]], b_df[[bc]].rename(columns={bc: model_bc})], axis=1)
        abt, qc = make_model_table(geno, yser, covdf_model,
                                   prepared=state.get("samples_prepared", False))

    row: dict = {}
    row.update(qc)
    row.update(
        {
            **{k: v for k, v in a_meta.items() if k not in {"VARIANT", "INFO"}},
            "VARIANT": a_id,
            **({"Variant_col": ac} if len(a_blocks[a_id][0].columns) > 1 else {}),
            "Partner_col": bc,
            **{f"Partner_{k}": v for k, v in b_meta.items()
               if k not in {"AAcount", "VARIANT"}},
        }
    )

    _aa_pair_metadata(row, state, a_id, ac, b_id, bc, abt.index)
    if abt.shape[0] == 0:
        row.update(_failed_result("no complete-case samples"))
        return (row, None, abt) if _details else row

    if kind == "HLA":
        row["HLA_AF"] = _af_safe(abt[ac])
    elif kind == "SNP":
        frequency = _af_safe(abt[ac])
        row["MAF"] = min(frequency, 1.0 - frequency)
    row.update(_predictor_summary(abt[model_bc], partner_kind, "Partner"))

    if _details:
        result, model = fit_pairwise_interaction(abt, ac, model_bc, baseline_covars_model, config.model_type, _return_model=True)
        row.update(result)
        return row, model, abt
    row.update(fit_pairwise_interaction(abt, ac, model_bc, baseline_covars_model, config.model_type))
    return row


def _filter_a_variants(hladat, kind, variant_ids, variant_filter):
    """Filter reader metadata once per A variant without constructing genotypes."""
    info = getattr(hladat, kind).info
    if "AA_ID" in info.columns:
        metadata = info.drop_duplicates("AA_ID").set_index("AA_ID", drop=False)
    else:
        metadata = info.loc[~info.index.duplicated()]
    selected = []
    for variant_id in variant_ids:
        meta = metadata.loc[variant_id].to_dict() if variant_id in metadata.index else {}
        ctx = {"analysis": "interaction", "side": "A", "kind": kind,
               "variant_id": variant_id, "meta": meta, "geno_cols": []}
        if variant_filter(ctx):
            selected.append(variant_id)
    return selected


def _prepare_interaction(
    adapter_a,
    adapter_b,
    hladat,
    config,
    kind: str,
    partner_kind: str,
    covar=None,
    yser=None,
    pair_filter=None,
    cov_block_cols: list[str] | None = None,
    baseline_covar_cols: list[str] | None = None,
    partner_data: pd.DataFrame | None = None,
    condition_on=None,
    *,
    variant_filter=None,
    residue: bool = False, simple_qc=True, maf_filter=None, _shared=None, qc_verbose=False):
    """Prepare shared genotype blocks, covariates and interaction tasks once."""
    if residue and config.mode != "pairwise":
        raise ValueError("residue=True requires mode='pairwise'.")
    if variant_filter is not None and not callable(variant_filter):
        raise TypeError("variant_filter must be callable or None; use the ID/gene filter helpers.")

    covdf = prepare_covar(covar, yser.index)
    index = yser.dropna().index
    if covdf is not None:
        index = index.intersection(covdf.dropna().index)
    if partner_kind == "DF" and partner_data is not None:
        index = index.intersection(partner_data.dropna().index)
    hladat = copy(hladat)
    for name in dict.fromkeys(k for k in (kind, partner_kind) if k in ("AA", "HLA", "SNP")):
        obj = getattr(hladat, name)
        complete = obj.data.columns[obj.data.notna().all(axis=0)]
        index = index[index.isin(complete)]
        if hladat.type == "hardcall":
            index = index[(index + ".1").isin(complete)]
    yser = yser.reindex(index)
    for name in dict.fromkeys(k for k in (kind, partner_kind) if k in ("AA", "HLA", "SNP")):
        obj = copy(getattr(hladat, name))
        geno = obj.data
        if hladat.type == "hardcall":
            geno = pd.DataFrame([_get_dosage(geno, obj.info, i, "hardcall")
                                 for i in range(len(geno))], index=geno.index)
        filtered, yser, covdf = prepare_analysis(
            geno, yser, covdf, kind=name, simple_qc=simple_qc, maf_filter=maf_filter,
            verbose=qc_verbose,
            variant_ids=obj.info["AA_ID"],
        )
        if name == "AA" and "MOTIF" in obj.info:
            motifs = obj.info["AA_ID"].astype(str).str.startswith("MOTIF_")
            removed = geno.loc[motifs & ~geno.index.isin(filtered.index)]
            carriers = removed.ge(1).any(axis=0)
            yser = yser.drop(index=carriers.index[carriers], errors="ignore")
        obj.data = obj.data.loc[filtered.index].copy()
        obj.info = obj.info.loc[filtered.index].copy()
        setattr(hladat, name, obj)
    index = yser.index
    yser = yser.reindex(index)
    if covdf is not None:
        covdf = covdf.reindex(index)


    # ----------------------------
    # Validate B block selection
    # ----------------------------
    if partner_kind == "DF":
        if partner_data is None:
            raise ValueError("partner_kind='DF' requires partner_data.")
        if not isinstance(partner_data, pd.DataFrame):
            raise TypeError("partner_data must be a pandas DataFrame.")
        # align by IID index; keep only modelling rows later via make_model_table
        partner_data = partner_data.copy()
        partner_data.index = sample_index(partner_data.index, source="Interaction block")
        partner_data = partner_data.reindex(yser.index)

    # ----------------------------
    # Normalize / validate condition_on
    # ----------------------------
    condition_on_list = _normalize_condition_on(condition_on)
    condition_on_set = set(condition_on_list)


    # baseline covars
    if partner_kind == "COV":
        if covdf is None:
            raise ValueError("partner_kind='COV' requires covar.")
        if cov_block_cols is None:
            raise ValueError("partner_kind='COV' requires cov_block_cols.")
        missing = [c for c in cov_block_cols if c not in covdf.columns]
        if missing:
            raise ValueError(f"cov_block_cols not found: {missing}")
        baseline_covars = (
            list(baseline_covar_cols)
            if baseline_covar_cols is not None
            else list(covdf.columns)
        )
    else:
        baseline_covars = []
        if covdf is not None:
            baseline_covars = list(baseline_covar_cols) if baseline_covar_cols is not None else list(covdf.columns)

    # AA-only omnibus rule
    if config.mode == "one_vs_block_omnibus":
        # Omnibus interaction is defined as: (partner_col) x (AA_block_cols)
        # Partner can come from genotypes, covariates, or an external DF block.
        if not (kind == "AA" or partner_kind == "AA"):
            raise ValueError("one_vs_block_omnibus requires AA on A or B.")


    # ----------------------------
    # Build blocks (memory-heavy)
    # ----------------------------
    a_ids = list(adapter_a.iter_variants(hladat))
    a_id_set = set(a_ids)

    missing_condition_ids = [vid for vid in condition_on_list if vid not in a_id_set]
    if missing_condition_ids:
        raise ValueError(
            f"condition_on contains variant ids not found in A block ({kind}): {missing_condition_ids}"
        )

    # Conditioning blocks are built separately and are never removed by the filter.
    a_ids = [vid for vid in a_ids if vid not in condition_on_set]
    if variant_filter is not None:
        a_ids = _filter_a_variants(hladat, kind, a_ids, variant_filter)
        if not a_ids:
            return None, []

    def build(adapter, variant_id):
        extra = {"retain_reference": True} if adapter is AAAdapter else {}
        if _shared is not None and hladat.type == "softcall":
            original, index, blocks = _shared
            key = adapter.KIND, variant_id
            if key not in blocks:
                blocks[key] = adapter.build_geno(original, variant_id, index, **extra)
            prepared = _shared_genotype(adapter, original, hladat, variant_id, yser.index, blocks[key])
            if prepared is not None:
                return prepared
        return adapter.build_geno(hladat, variant_id, yser.index, **extra)

    a_full_blocks = {vid: build(adapter_a, vid) for vid in a_ids}
    a_blocks = {vid: (df[list(df.attrs.get("test_columns", df.columns))], meta)
                for vid, (df, meta) in a_full_blocks.items()}

    if partner_kind == "COV":
        b_blocks = {"COV_BLOCK": (covdf[cov_block_cols].copy(), {"VARIANT": "COV_BLOCK"})}
    elif partner_kind == "DF":

        b_blocks = {"DF_BLOCK": (partner_data.copy(), {"VARIANT": "DF_BLOCK"})}
    else:
        b_ids = list(adapter_b.iter_variants(hladat))
        b_blocks = {vid: build(adapter_b, vid) for vid in b_ids}

    b_full_blocks = b_blocks
    b_blocks = {vid: (df[list(df.attrs.get("test_columns", df.columns))], meta)
                for vid, (df, meta) in b_full_blocks.items()}

    cond_df, cond_cols = _build_condition_covariates(
        adapter_a=adapter_a,
        hladat=hladat,
        variant_ids=condition_on_list,
        sample_index=yser.index,
    )

    covdf_model = (
        covdf[baseline_covars].copy()
        if partner_kind == "COV"
        else covdf
    )

    if cond_df is not None:
        covdf_model = (
            cond_df.copy()
            if covdf_model is None
            else pd.concat([covdf_model, cond_df], axis=1)
        )
        baseline_covars_model = list(baseline_covars) + cond_cols
    else:
        baseline_covars_model = list(baseline_covars)

    # Check actual designs once, including conditioning, before skipping per-fit checks.
    samples_prepared = True
    for df, _ in list(a_full_blocks.values()) + list(b_full_blocks.values()):
        if not df.index.equals(yser.index) or df.isna().to_numpy().any():
            samples_prepared = False
            break
    if covdf_model is not None:
        samples_prepared = (samples_prepared
                            and covdf_model.index.equals(yser.index)
                            and not covdf_model.isna().to_numpy().any())

    worker_state = {
        "samples_prepared": samples_prepared,
        "a_blocks": a_blocks,
        "a_full_blocks": a_full_blocks,
        "b_full_blocks": b_full_blocks,
        "residue": residue,
        "b_blocks": b_blocks,
        "yser": yser,
        "covdf_model": covdf_model,
        "baseline_covars_model": baseline_covars_model,
        "kind": kind,
        "partner_kind": partner_kind,
        "config": config,
    }

    # ==============
    # Pairwise mode
    # ==============
    if config.mode == "pairwise":
        tasks: list[tuple[str, str, str, str]] = []
        for a_id, (a_df, a_meta) in a_blocks.items():
            if a_id in condition_on_set:
                continue
            for b_id, (b_df, b_meta) in b_blocks.items():
                pairs = []
                a_columns = a_full_blocks[a_id][0].columns if residue and len(a_df.columns) else a_df.columns
                b_columns = b_full_blocks[b_id][0].columns if residue and len(b_df.columns) else b_df.columns
                for ac in a_columns:
                    for bc in b_columns:
                        ctx = {
                            "analysis": "interaction",
                            "kind": kind,
                            "partner_kind": partner_kind,
                            "a_id": a_id,
                            "b_id": b_id,
                            "a_meta": a_meta,
                            "b_meta": b_meta,
                            "a_col": ac,
                            "b_col": bc,
                        }
                        if pair_filter is not None and not pair_filter(ctx):
                            continue
                        if residue:
                            pairs.append((ac, bc))
                        else:
                            tasks.append((a_id, ac, b_id, bc))
                if residue and pairs:
                    tasks.append((a_id, tuple(pairs), b_id, None))

        return worker_state, tasks

    # =============
    # Omnibus mode
    # =============
    # Decide which side should be treated as the AA "block".
    #
    # Idea:
    # - If only A is AA, then A is the AA block.
    # - If only B is AA, then B is the AA block.
    # - If both are AA, or neither is AA, default to treating B as the block side.
    if kind == "AA" and partner_kind != "AA":
        aa_block_side = "A"
    elif partner_kind == "AA" and kind != "AA":
        aa_block_side = "B"
    else:
        aa_block_side = "B"

    # This will store all omnibus interaction tasks to run later.
    # Each task represents:
    # - one partner column (single predictor)
    # - tested against one AA block (multiple columns together)
    tasks_omni = []

    if aa_block_side == "A":
        # A is the AA block, B provides the partner column.
        #
        # For each AA variant in A:
        #   - get all columns in that AA block
        # For each variant in B:
        #   - test each column from B as the partner
        for a_id, (a_df, a_meta) in a_blocks.items():
            if a_id in condition_on_set:
                continue

            block_cols = list(a_df.columns)

            # Skip empty AA blocks
            if not block_cols:
                continue

            for b_id, (b_df, b_meta) in b_blocks.items():
                for partner_col in b_df.columns:
                    # Build a context dict for optional filtering.
                    # This lets pair_filter decide whether this partner/block test
                    # should be kept or skipped.
                    ctx = {
                        "analysis": "interaction",
                        "kind": kind,
                        "partner_kind": partner_kind,
                        "a_id": a_id,
                        "b_id": b_id,
                        "a_meta": a_meta,
                        "b_meta": b_meta,
                        "partner_col": partner_col,
                        "block_cols": block_cols,
                    }

                    # Skip task if user-supplied filter says so
                    if pair_filter is not None and not pair_filter(ctx):
                        continue

                    # Store task in a compact tuple.
                    #
                    # Format for A_BLOCK:
                    # ("A_BLOCK", a_id, block_cols, b_id, partner_col)
                    #
                    # Meaning:
                    # - AA block is on side A
                    # - use a_id block_cols as the omnibus block
                    # - use b_id / partner_col as the single partner variable
                    tasks_omni.append(("A_BLOCK", a_id, block_cols, b_id, partner_col))
    else:
        # B is the AA block, A provides the partner column.
        #
        # For each AA variant in B:
        #   - get all columns in that AA block
        # For each variant in A:
        #   - test each column from A as the partner
        for b_id, (b_df, b_meta) in b_blocks.items():
            block_cols = list(b_df.columns)

            # Skip empty AA blocks
            if not block_cols:
                continue

            for a_id, (a_df, a_meta) in a_blocks.items():
                if a_id in condition_on_set:
                    continue
                for partner_col in a_df.columns:
                    # Build filter context for this candidate partner/block pair
                    ctx = {
                        "analysis": "interaction",
                        "kind": kind,
                        "partner_kind": partner_kind,
                        "a_id": a_id,
                        "b_id": b_id,
                        "a_meta": a_meta,
                        "b_meta": b_meta,
                        "partner_col": partner_col,
                        "block_cols": block_cols,
                    }

                    # Skip if filtered out
                    if pair_filter is not None and not pair_filter(ctx):
                        continue

                    # Store task in compact tuple.
                    #
                    # Format for B_BLOCK:
                    # ("B_BLOCK", a_id, partner_col, b_id, block_cols)
                    #
                    # Meaning:
                    # - AA block is on side B
                    # - use b_id block_cols as the omnibus block
                    # - use a_id / partner_col as the single partner variable
                    tasks_omni.append(("B_BLOCK", a_id, partner_col, b_id, block_cols))

    return worker_state, tasks_omni


def _clean_interaction_results(rows, pairwise):
    """Use the same result cleaning and column order for each phenotype."""
    out = pd.DataFrame(rows)
    if not pairwise:
        if "I_block_coefs" in out:
            out["I_block_coefs"] = out["I_block_coefs"].replace("", np.nan)
        if "P-value" in out:
            out = out.sort_values("P-value")
    out = _clean_output(out)
    return _order_interaction_output(out)


def _run_prepared_interaction(state, tasks, *, verbose, use_progress_bar, print_every, started=None):
    """Fit prepared interaction tasks for one phenotype using the existing workers."""
    if state is None:
        return pd.DataFrame()
    started = time.perf_counter() if started is None else started
    config = state["config"]
    pairwise = config.mode == "pairwise"
    label = f"interaction[{state['kind']} x {state['partner_kind']}]"
    worker = _run_pairwise_task if pairwise else _run_omnibus_task
    progress = ProgressPrinter(total=len(tasks), desc=label,
        use_tqdm=use_progress_bar, print_every=print_every) if verbose else None
    rows = []
    try:
        for result in parallel_imap_batched(partial(worker, state=state), tasks,
                config.n_jobs, config.backend,
                batch_size=getattr(config, "batch_size", 32),
                max_in_flight=getattr(config, "chunksize", None)):
            rows.extend(result if isinstance(result, list) else [result])
            if progress is not None:
                progress.update(1)
    finally:
        if progress is not None:
            progress.close()
    if verbose:
        print(f"{label} done in {format_seconds(time.perf_counter() - started)}", flush=True)
    return _clean_interaction_results(rows, pairwise)


def run_interaction(
    adapter_a,
    adapter_b,
    hladat,
    config,
    kind: str,
    partner_kind: str,
    famfile: pd.DataFrame=None,
    covar=None,
    y=None,
    pair_filter=None,
    cov_block_cols: list[str] | None = None,
    baseline_covar_cols: list[str] | None = None,
    partner_data: pd.DataFrame | None = None,
    condition_on=None,
    *,
    variant_filter=None,
    residue: bool = False,
    verbose: bool = True,
    use_progress_bar: bool = False,
    print_every: int = 500,
    simple_qc=True,
    maf_filter=None,
) -> pd.DataFrame:
    """Prepare and run interaction analysis for one phenotype."""
    started = time.perf_counter()
    yser = prepare_y(famfile, y=y)
    state, tasks = _prepare_interaction(
        adapter_a, adapter_b, hladat, config, kind, partner_kind,
        covar=covar, yser=yser, pair_filter=pair_filter,
        cov_block_cols=cov_block_cols, baseline_covar_cols=baseline_covar_cols,
        partner_data=partner_data, condition_on=condition_on,
        variant_filter=variant_filter, residue=residue, simple_qc=simple_qc, maf_filter=maf_filter,
        qc_verbose=verbose)
    if verbose:
        n_variants = len(state["a_blocks"]) if state is not None else 0
        conditions = _normalize_condition_on(condition_on)
        print("----------------", flush=True)
        print(f"STARTING INTERACTION ANALYSES on: {kind} x {partner_kind}, "
              f"model={config.model_type} MODE: {config.mode}", flush=True)
        print(f"VARIANTS SCHEDULED FOR ANALYSIS:\t{n_variants}", flush=True)
        if conditions:
            print(f"CONDITIONING ON:\t{conditions}", flush=True)
        print(f"parallel: n_jobs={config.n_jobs}, backend={config.backend}, "
              f"batch_size={getattr(config, 'batch_size', 32)}, "
              f"chunksize={getattr(config, 'chunksize', None)}", flush=True)
        print("----------------", flush=True)
        print()
    return _run_prepared_interaction(state, tasks, verbose=verbose,
        use_progress_bar=use_progress_bar, print_every=print_every, started=started)


def run_interaction_many(
    adapter_a,
    adapter_b,
    hladat,
    config,
    kind: str,
    partner_kind: str,
    famfile: pd.DataFrame=None,
    covar=None,
    phenotypes=None,
    pair_filter=None,
    cov_block_cols: list[str] | None = None,
    baseline_covar_cols: list[str] | None = None,
    partner_data: pd.DataFrame | None = None,
    condition_on=None,
    *,
    variant_filter=None,
    residue: bool = False,
    verbose: bool = True,
    use_progress_bar: bool = False,
    print_every: int = 500,
    simple_qc=True,
    maf_filter=None,
) -> dict[str, pd.DataFrame]:
    """Test each pair against its eligible phenotypes using one worker pool."""
    ys = prepare_phenotypes(phenotypes, famfile)
    covdf = prepare_covar(covar, next(iter(ys.values())).index)
    index = pd.DataFrame(ys).dropna(how="all").index
    # Prepare the genotype inputs once for this call.
    shared = (hladat, index, {})
    states, tasks = {}, {}
    for name, y in ys.items():
        if verbose and (simple_qc or maf_filter is not None):
            print(f"QC for phenotype {name!r}:", flush=True)
        try:
            state, phenotype_tasks = _prepare_interaction(
                adapter_a, adapter_b, hladat, config, kind, partner_kind,
                covar=covdf, yser=y, pair_filter=pair_filter,
                cov_block_cols=cov_block_cols, baseline_covar_cols=baseline_covar_cols,
                partner_data=partner_data, condition_on=condition_on,
                variant_filter=variant_filter, residue=residue,
                simple_qc=simple_qc, maf_filter=maf_filter, _shared=shared, qc_verbose=verbose,
            )
        except Exception as exc:
            exc.add_note(f"While preparing phenotype {name!r}.")
            raise
        allowed = {}
        for task in phenotype_tasks:
            if config.mode == "one_vs_block_omnibus":
                key = (task[0], task[1], task[3], task[4]) if task[0] == "A_BLOCK" else task[:4]
            elif residue:
                key = task[0], task[2]
            else:
                key = task
            allowed[key] = task
            tasks[key] = None
        if state is not None:
            states[name] = (state, allowed)
    rows = {name: {} for name in ys}
    if verbose:
        variants = {variant for state, _ in states.values() for variant in state["a_blocks"]}
        conditions = _normalize_condition_on(condition_on)
        print("----------------", flush=True)
        print(f"STARTING INTERACTION ANALYSES on: {kind} x {partner_kind}, "
              f"model={config.model_type} MODE: {config.mode}", flush=True)
        print(f"VARIANTS SCHEDULED FOR ANALYSIS:\t{len(variants)}", flush=True)
        print(f"Analysing {len(ys)} phenotypes across {len(tasks)} interaction tasks.", flush=True)
        if conditions:
            print(f"CONDITIONING ON:\t{conditions}", flush=True)
        print(f"parallel: n_jobs={config.n_jobs}, backend={config.backend}, "
              f"batch_size={getattr(config, 'batch_size', 32)}, "
              f"chunksize={getattr(config, 'chunksize', None)}", flush=True)
        print("----------------", flush=True)
        print()
    progress = ProgressPrinter(total=len(tasks), desc=f"interaction_many[{kind} x {partner_kind}]",
        use_tqdm=use_progress_bar, print_every=print_every) if verbose else None
    worker = partial(_run_many_interaction_task, states=states)
    try:
        for key, output in parallel_imap_batched(worker, list(tasks), config.n_jobs, config.backend,
                batch_size=config.batch_size, max_in_flight=config.chunksize):
            for name, result in output.items():
                rows[name][key] = result if isinstance(result, list) else [result]
            if progress is not None:
                progress.update(1)
    finally:
        if progress is not None:
            progress.close()
    results = {}
    for name in ys:
        values = []
        if name in states:
            for key in states[name][1]:
                values.extend(rows[name][key])
        results[name] = _clean_interaction_results(values, config.mode == "pairwise")
    _many_saving_message(verbose)
    return results


def _run_many_interaction_task(key, *, states):
    """Run each phenotype's own design for the same interaction pair."""
    results = {}
    for name, (state, tasks) in states.items():
        if key not in tasks:
            continue
        worker = _run_pairwise_task if state["config"].mode == "pairwise" else _run_omnibus_task
        try:
            results[name] = worker(tasks[key], state=state)
        except Exception as exc:
            exc.add_note(f"While analysing phenotype {name!r}, interaction task {tasks[key]!r}.")
            raise
    return key, results
