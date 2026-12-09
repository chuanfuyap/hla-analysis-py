"""
Standard runner for linear/logit association.

This runner:
1) prepares Y and covariates
2) iterates over variants (via adapter)
3) builds a modelling table (abt) and QC counts
4) computes frequency summaries on FINAL modelling rows
5) fits univariate or omnibus model
6) reports progress + timing

Outputs are CSV-friendly scalars + string summaries.
"""

from __future__ import annotations

import re
import time
from copy import copy
from ..preprocess import prepare_analysis
from ...data.model import _get_dosage
from functools import partial
from patsy import dmatrix
from ..models.common import categorical_term
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .logger import get_runner_logger
from ..parallel import parallel_imap_batched
from ..progress import ProgressPrinter, format_seconds
from ..preprocess import prepare_phenotypes, prepare_y, prepare_covar, make_model_table, build_model_predictors, _case_control_counts
from ..models.standard import fit_univariate, fit_omnibus
from ..models import standard as standard_models
from ..adapters._samples import null_sample_ids
from ..adapters.aa import AAAdapter, aa_frequency
from ..models._residue import can_reverse, reverse_standard
from statsmodels.tools.sm_exceptions import PerfectSeparationError




def _order_output(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Put annotations/tests first and modelling sample counts/INFO last."""
    first = [
        "VARIANT", "GENE", "AA_POS", "Amino_Acids", "Ref_AA", "AAcount", "MAF","HLA_AF","AA_AF",
        "TEST", "P-value", "Statistic", "Beta", "StdErr", "CI-lower", "CI-upper", "DoF",
    ]
    last = ["N_used", "N_case", "N_control", "INFO"]
    first = [c for c in first if c in dataframe.columns]
    last = [c for c in last if c in dataframe.columns]
    middle = [c for c in dataframe.columns if c not in first + last]
    return dataframe[first + middle + last]


def _clean_output(dataframe: pd.DataFrame) -> pd.DataFrame:
    df = dataframe.drop(columns=["N_total"], errors="ignore")
    if "N_missing_Y" in df.columns and df.N_missing_Y.nunique() == 1 and df.N_missing_Y.unique()[0] == 0:
        df = df.drop(columns=["N_missing_Y"])
    if "N_COND_VARIANTS" in df.columns and df.N_COND_VARIANTS.nunique() == 1 and df.N_COND_VARIANTS.unique()[0] == 0:
        df = df.drop(columns=["N_COND_VARIANTS"])
    if "N_dropped_other" in df.columns and df.N_dropped_other.nunique() == 1 and df.N_dropped_other.unique()[0] == 0:
        df = df.drop(columns=["N_dropped_other"])
    # Preserve missing statistics when fitted models fail diagnostic checks.
    keep = ["INFO"]
    if "INFO" in df and df["INFO"].fillna("").ne("").any():
        keep.extend(c for c in ("P-value", "Beta", "StdErr", "CI-lower", "CI-upper")
                    if c in df)
    df = df.drop(columns=[c for c in df if c not in keep and df[c].isna().all()])
    return _order_output(df)


def _ensure_aa_output_info(out):
    """Keep INFO and missing P-values available even when every test skips."""
    if 'INFO' not in out:
        out['INFO'] = ''
    if out.INFO.eq('insufficient variation').any():
        if "P-value" not in out:
            out[ "P-value"] = np.nan
    return _order_output(out)


def _report_aa_skips(tables):
    variants = set()
    for table in tables:
        if 'INFO' in table:
            variants.update(table.loc[table.INFO.eq('insufficient variation'), 'VARIANT'])
    if variants:
        plural = 'position' if len(variants) == 1 else 'positions'
        print(f'{len(variants)} AA {plural} skipped because insufficient variation remained '
              'after subsetting to analysis samples. See INFO.', flush=True)


def _af_from_col(s: pd.Series) -> float:
    return float(s.mean() / 2.0)


def _maf_from_col(s: pd.Series) -> float:
    p = _af_from_col(s)
    return min(p, 1.0 - p)


def _normalize_condition_on(condition_on) -> list[str]:
    if condition_on is None:
        return []

    if isinstance(condition_on, str):
        vals = [condition_on]
    elif isinstance(condition_on, Sequence):
        vals = list(condition_on)
    else:
        raise TypeError("condition_on must be None, a string, or a sequence of strings.")

    out: list[str] = []
    seen: set[str] = set()

    for v in vals:
        if not isinstance(v, str):
            raise TypeError("All condition_on values must be strings.")
        vv = v.strip()
        if not vv:
            raise ValueError("condition_on cannot contain empty strings.")
        if vv not in seen:
            out.append(vv)
            seen.add(vv)

    return out


def _safe_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(value)).strip("_")


def _validate_conditioning_variants(adapter, hladat, condition_on_list: list[str]) -> None:
    if not condition_on_list:
        return

    valid_ids = {str(v) for v in adapter.iter_variants(hladat)}
    missing = [v for v in condition_on_list if v not in valid_ids]
    if missing:
        raise ValueError(
            f"The following conditioning variant(s) were not found in the {adapter.KIND} block: {missing}"
        )


def _prepare_conditions(adapter, hladat, index, covdf, conditions):
    """Construct the same adjustment columns once, independently of tested variants."""
    covar_cols = list(covdf.columns) if covdf is not None else []
    for variant in conditions:
        adjustment, _ = adapter.build_geno(hladat, variant, sample_index=index)
        if adjustment.shape[1] == 0:
            raise ValueError(f"Conditioning variant {variant!r} has no eligible genotype columns.")
        adjustment = adjustment.copy()
        adjustment.columns = [f'COND_{_safe_name(variant)}__{c}' for c in adjustment.columns]
        if not adjustment.columns.is_unique or (covdf is not None and
                not adjustment.columns.intersection(covdf.columns).empty):
            raise ValueError(f"Conditioning column name collision for {variant!r}.")
        covdf = adjustment if covdf is None else pd.concat([covdf, adjustment], axis=1)
        covar_cols.extend(adjustment.columns)
    return covdf, covar_cols


def _prepare_shared_null(ids, y, covdf, covar_cols, model_type):
    if ids is None or len(ids) == 0:
        return None
    baseline, _ = make_model_table(pd.DataFrame(index=ids), y.reindex(ids),
                                   covdf.reindex(ids) if covdf is not None else None)
    try:
        return standard_models.fit_standard_null(baseline, covar_cols, model_type)
    except (PerfectSeparationError, np.linalg.LinAlgError, FloatingPointError, ValueError, ZeroDivisionError):
        # Optional pre-fitting must not change exception behaviour for tests that
        # turn out to be univariate/skipped. An actual omnibus refits locally,
        # retaining the original error reporting if its baseline cannot fit.
        return None


def _fit_prepared_row(abt, qc, meta, variant_id, adapter, geno_cols,
                      covar_cols_local, model_type, used_conditions, skipped_conditions, null_cache=None, aa_geno=None, residue=False, ovr_source=None):
    """Fit one phenotype."""
    row = dict(meta)
    row["VARIANT"] = variant_id
    row["COND_KIND"] = adapter.KIND if used_conditions else np.nan
    row["COND_VARIANTS"] = ";".join(used_conditions) if used_conditions else np.nan
    row["N_COND_VARIANTS"] = len(used_conditions)
    row["SKIPPED_COND_VARIANTS"] = ";".join(skipped_conditions) if skipped_conditions else np.nan
    row.update(qc)
    row.setdefault("INFO", "")

    if adapter.KIND == "SNP":
        row.setdefault("MAF", np.nan)
    elif adapter.KIND == "HLA":
        row.setdefault("HLA_AF", np.nan)

    row.setdefault("P-value", np.nan)
    row.setdefault("TEST", np.nan)
    row.setdefault("Statistic", np.nan)
    row.setdefault("Beta", np.nan)
    row.setdefault("StdErr", np.nan)
    row.setdefault("CI-lower", np.nan)
    row.setdefault("CI-upper", np.nan)

    if aa_geno is not None:
        row["AA_AF"] = aa_frequency(aa_geno, abt.index)

    if len(geno_cols) == 0 or (qc["N_used"] == 0 and not residue):
        return row

    if len(geno_cols) == 1:
        if adapter.KIND == "SNP":
            row["MAF"] = _maf_from_col(abt[geno_cols[0]])
        elif adapter.KIND == "HLA":
            row["HLA_AF"] = _af_from_col(abt[geno_cols[0]])

    model = None
    if qc["N_used"]:
        if len(geno_cols) == 1:
            if residue:
                fitted, model = fit_univariate(abt, geno_cols[0], covar_cols_local, model_type, _return_model=True)
                row.update(fitted)
            else:
                row.update(fit_univariate(abt, geno_cols[0], covar_cols_local, model_type))
        else:
            row.update(fit_omnibus(abt, geno_cols, covar_cols_local, model_type, null_cache=null_cache,
                                   term_labels=aa_geno.attrs.get("residue_labels", {})
                                   if aa_geno is not None else None))
    if not residue or aa_geno is None:
        return row
    rows = [row]
    labels = aa_geno.attrs.get("residue_labels", {})
    # SINGLE already tests its one non-reference residue. MULTI needs every residue.
    extra = [c for c in aa_geno if len(geno_cols) > 1 or c not in geno_cols]
    for col in extra:
        source = ovr_source if ovr_source is not None else abt.assign(**{col: aa_geno[col].reindex(abt.index)})
        ovr_abt = source[[col, *covar_cols_local, "Y"]].dropna()
        dosage = aa_geno[col].reindex(ovr_abt.index)
        ovr = {k: v for k, v in row.items() if k not in {
            "P-value", "Statistic", "Beta", "StdErr", "CI-lower", "CI-upper", "DoF", "TEST", "INFO"}}
        if len(ovr_abt) == 0:
            result = {"INFO": "no complete-case samples"}
        elif (len(geno_cols) == 1 and len(aa_geno.columns) == 2
              and can_reverse(ovr_abt, aa_geno[geno_cols[0]].reindex(ovr_abt.index), dosage, model, model_type, covar_cols_local)
              and pd.notna(row.get("P-value"))):
            result = reverse_standard(row)
        else:
            result = fit_univariate(ovr_abt, col, covar_cols_local, model_type)
        ovr.update(result)
        ovr["Ref_AA"] = f"tested: {labels.get(col, col)}"
        ovr["AA_AF"] = aa_frequency(aa_geno, ovr_abt.index, tested=col)
        ovr["TEST"] = "OVR"
        ovr["N_used"] = len(ovr_abt)
        ovr["N_dropped_other"] = qc["N_total"] - qc["N_missing_Y"] - len(ovr_abt)
        ovr.update(_case_control_counts(ovr_abt))
        rows.append(ovr)
    return rows


def _fit_stepwise_row(abt, qc, meta, variant_id, adapter, geno_cols,
                      covar_cols, model_type, conditions, null_cache=None, aa_geno=None,
                      check_rank: bool = True):
    """Optionally reject conditional aliases; retain numerical failures as rows."""
    failed = dict(meta, VARIANT=variant_id, **qc)
    failed.update({"P-value": np.nan, "TEST": "SINGLE" if len(geno_cols) == 1 else "MULTI",
                   "COND_KIND": adapter.KIND if conditions else np.nan,
                   "COND_VARIANTS": ";".join(conditions) if conditions else np.nan,
                   "N_COND_VARIANTS": len(conditions)})
    if not geno_cols or abt.empty:
        failed["INFO"] = "insufficient variation" if not geno_cols else "no complete-case samples"
        return failed
    try:
        if check_rank:
            terms = [categorical_term(c, abt[c].dtype) for c in covar_cols]
            # Construct the baseline with the same categorical encoding as the model.
            baseline = np.asarray(dmatrix("1" + (" + " + " + ".join(terms) if terms else ""), abt))
            full = np.column_stack([baseline, abt[geno_cols].to_numpy(dtype=float)])
            if np.linalg.matrix_rank(full) <= np.linalg.matrix_rank(baseline):
                failed["INFO"] = "no additional information after conditioning"
                return failed
        return _fit_prepared_row(abt, qc, meta, variant_id, adapter, geno_cols,
            covar_cols, model_type, conditions, [], null_cache=null_cache, aa_geno=aa_geno)
    except (PerfectSeparationError, np.linalg.LinAlgError, FloatingPointError, OverflowError,
            ZeroDivisionError) as exc:
        failed["INFO"] = f"numerical fit failure: {type(exc).__name__}: {exc}"
        return failed


def _run_standard_one_variant(variant_id: str, *, state: dict, _prepared=None) -> dict:
    try:
        adapter = state["adapter"]
        hladat = state["hladat"]
        yser = state["yser"]
        covdf = state["covdf"]
        covar_cols = state["covar_cols"]
        model_type = state["model_type"]
        variant_filter = state["variant_filter"]
        condition_on_list = state["condition_on_list"]

        # Main tested genotype
        if _prepared is None:
            all_geno, meta = adapter.build_geno(hladat, variant_id, sample_index=yser.index,
                **({"retain_reference": True} if adapter is AAAdapter else {}))
        else:
            all_geno, meta = _prepared
        aa_geno = all_geno if adapter is AAAdapter else None
        geno_cols = list(all_geno.attrs.get("test_columns", all_geno.columns))
        geno_df = all_geno[geno_cols]

        covdf_local = covdf
        covar_cols_local = covar_cols
        used_conditions = condition_on_list
        skipped_conditions = []

        if variant_filter is not None:
            ctx = {
                "analysis": "standard",
                "kind": adapter.KIND,
                "variant_id": variant_id,
                "meta": meta,
                "geno_cols": geno_cols,
            }
            if not variant_filter(ctx):
                return {**meta, "VARIANT": variant_id, "INFO": "excluded by variant filter"}

        abt, qc = make_model_table(geno_df, yser, covdf_local,
                                   prepared=state.get("samples_prepared", False))
        ovr_source = None
        if state.get("residue", False) and aa_geno is not None:
            ovr_source = pd.concat([build_model_predictors(aa_geno, covdf_local), yser.rename("Y")], axis=1)

        if state.get("stepwise_scan", False):
            return _fit_stepwise_row(abt, qc, meta, variant_id, adapter, geno_cols,
                covar_cols_local, model_type, used_conditions,
                null_cache=state.get("null_cache"), aa_geno=aa_geno,
                check_rank=state.get("stepwise_check_rank", True))

        return _fit_prepared_row(abt, qc, meta, variant_id, adapter, geno_cols,
                                 covar_cols_local, model_type, used_conditions, skipped_conditions,
                                 null_cache=state.get("null_cache"), aa_geno=aa_geno, residue=state.get("residue", False), ovr_source=ovr_source)

    except Exception:
        logger = get_runner_logger()
        logger.exception(
            "standard runner FAILED on variant_id=%r (kind=%s)",
            variant_id,
            state["adapter"].KIND if state else "UNKNOWN",
        )
        raise


def _prepare_standard(
    adapter,
    hladat,
    config,
    famfile: pd.DataFrame = None,
    covar=None,
    y=None,
    variant_filter=None,
    condition_on=None,
    *,
    residue: bool = False,
    _stepwise_scan: int | None = None,
    _stepwise_positions=None,
    _stepwise_check_rank: bool = True,
    verbose: bool = True,
    simple_qc=True,
    maf_filter=None,
    qc_verbose=None,
):
    """Prepare one phenotype's samples, QC, adjustments and null model."""
    yser = prepare_y(famfile, y=y)
    covdf = prepare_covar(covar, yser.index)
    covar_cols = list(covdf.columns) if covdf is not None else []

    if _stepwise_scan is None:
        index = yser.dropna().index
        if covdf is not None:
            index = index.intersection(covdf.dropna().index)
        hladat = copy(hladat)
        obj = copy(getattr(hladat, adapter.KIND))
        geno = obj.data
        if hladat.type == "hardcall":
            geno = pd.DataFrame([_get_dosage(geno, obj.info, i, "hardcall")
                                 for i in range(len(geno))], index=geno.index)
        filtered, yser, covdf = prepare_analysis(
            geno, yser, covdf, kind=adapter.KIND, simple_qc=simple_qc, maf_filter=maf_filter,
            verbose=verbose if qc_verbose is None else qc_verbose,
            variant_ids=obj.info["AA_ID"],
        )
        if adapter.KIND == "AA" and "MOTIF" in obj.info:
            motifs = obj.info["AA_ID"].astype(str).str.startswith("MOTIF_")
            removed = geno.loc[motifs & ~geno.index.isin(filtered.index)]
            carriers = removed.ge(1).any(axis=0)
            yser = yser.drop(index=carriers.index[carriers], errors="ignore")
        obj.data = obj.data.loc[filtered.index].copy()
        obj.info = obj.info.loc[filtered.index].copy()
        setattr(hladat, adapter.KIND, obj)
        index = yser.index
        yser = yser.reindex(index)
        if covdf is not None:
            covdf = covdf.reindex(index)

    condition_on_list = _normalize_condition_on(condition_on)
    _validate_conditioning_variants(adapter, hladat, condition_on_list)

    variant_ids = list(adapter.iter_variants(hladat))
    if _stepwise_positions is not None:
        variant_ids = [v for v in variant_ids if v in _stepwise_positions]
    if variant_filter is not None and _stepwise_scan is None:
        block = getattr(hladat, adapter.KIND)
        info_df = block.info
        filtered = []
        for vid in variant_ids:
            if "AA_ID" in info_df.columns:
                row = info_df[info_df["AA_ID"] == vid]
            else:
                row = info_df[info_df.index == vid]
            meta = row.iloc[0].to_dict() if len(row) > 0 else {}
            ctx = {
                "analysis": "standard",
                "kind": adapter.KIND,
                "variant_id": vid,
                "meta": meta,
                "geno_cols": [],
            }
            if variant_filter(ctx):
                filtered.append(vid)
        variant_ids = filtered

    if condition_on_list:
        condition_set = set(condition_on_list)
        variant_ids = [vid for vid in variant_ids if vid not in condition_set]

    if verbose and _stepwise_scan is None:
        print("----------------", flush=True)
        print(f"STARTING ANALYSES on:\t{adapter.KIND}, model={config.model_type}", flush=True)
        print(f"VARIANTS SCHEDULED FOR ANALYSIS:\t{len(variant_ids)}", flush=True)
        if condition_on_list:
            print(f"CONDITIONING ON:\t{condition_on_list}", flush=True)
        print(
            f"parallel: n_jobs={config.n_jobs}, backend={config.backend}, "
            f"batch_size={getattr(config, 'batch_size', 32)}, chunksize={getattr(config, 'chunksize', None)}",
            flush=True,
        )
        print("----------------", flush=True)
        print()

    if variant_ids:
        covdf, covar_cols = _prepare_conditions(adapter, hladat, yser.index, covdf, condition_on_list)
    # Hardcall grouping and stepwise inputs still need their per-model sample checks.
    samples_prepared = _stepwise_scan is None and hladat.type == "softcall"
    if covdf is not None:
        samples_prepared = (samples_prepared
                            and covdf.index.equals(yser.index)
                            and not covdf.isna().to_numpy().any())
    genetic_ids = null_sample_ids(adapter, hladat, yser.index, variant_ids)
    null_cache = _prepare_shared_null(genetic_ids, yser, covdf, covar_cols, config.model_type)

    state = {
        "adapter": adapter,
        "samples_prepared": samples_prepared,
        "hladat": hladat,
        "yser": yser,
        "covdf": covdf,
        "covar_cols": covar_cols,
        "model_type": config.model_type,
        "variant_filter": variant_filter,
        "condition_on_list": condition_on_list,
        "null_cache": null_cache,
        "residue": residue,
        "stepwise_scan": _stepwise_scan is not None,
        "stepwise_check_rank": _stepwise_check_rank,
    }

    return state, variant_ids


def run_standard(
    adapter,
    hladat,
    config,
    famfile: pd.DataFrame = None,
    covar=None,
    y=None,
    variant_filter=None,
    condition_on=None,
    *,
    residue: bool = False,
    _stepwise_scan: int | None = None,
    _stepwise_positions=None,
    _stepwise_check_rank: bool = True,
    verbose: bool = True,
    use_progress_bar: bool = False,
    print_every: int = 100,
    simple_qc=True,
    maf_filter=None,
) -> pd.DataFrame:
    """Run standard association testing for a single block kind."""
    t0 = time.perf_counter()

    state, variant_ids = _prepare_standard(
        adapter, hladat, config, famfile, covar=covar, y=y,
        variant_filter=variant_filter, condition_on=condition_on, residue=residue,
        _stepwise_scan=_stepwise_scan, _stepwise_positions=_stepwise_positions,
        _stepwise_check_rank=_stepwise_check_rank, verbose=verbose,
        simple_qc=simple_qc, maf_filter=maf_filter,
    )

    prog = (
        ProgressPrinter(
            total=len(variant_ids),
            desc=f"Step {_stepwise_scan}" if _stepwise_scan is not None else f"standard[{adapter.KIND}]",
            use_tqdm=use_progress_bar,
            print_every=print_every,
        )
        if verbose
        else None
    )

    rows: list[dict] = []
    for r in parallel_imap_batched(
        partial(_run_standard_one_variant, state=state),
        variant_ids,
        config.n_jobs,
        config.backend,
        batch_size=getattr(config, "batch_size", 32),
        max_in_flight=getattr(config, "chunksize", None),
    ):
        rows.extend(r if isinstance(r, list) else [r])
        if prog is not None:
            prog.update(1)

    if prog is not None:
        prog.close()

    out = pd.DataFrame(rows)

    for c in ("COND_VARIANTS", "SKIPPED_COND_VARIANTS"):
        if c in out.columns:
            out[c] = out[c].replace("", np.nan)

    out = _clean_output(out)
    if adapter.KIND == 'AA':
        out = _ensure_aa_output_info(out)

    if verbose and _stepwise_scan is None:
        if adapter.KIND == 'AA':
            _report_aa_skips([out])
        print(f"standard[{adapter.KIND}] done in {format_seconds(time.perf_counter() - t0)}", flush=True)

    return out


def _many_saving_message(verbose):
    if verbose:
        print('You can save multiple output files with:\n\n'
              'for name, result in results.items():\n'
              '    result.to_csv(f"output.{name}.txt", sep="\\t", index=False)', flush=True)


def _shared_genotype(adapter, original, hladat, variant_id, index, prepared):
    """Subset a shared dosage matrix only when its encoding is unchanged."""
    if original.type != "softcall":
        return None
    before = getattr(original, adapter.KIND).info
    after = getattr(hladat, adapter.KIND).info
    before = before.loc[before["AA_ID"].eq(variant_id)]
    after = after.loc[after["AA_ID"].eq(variant_id)]
    if not before.index.equals(after.index):
        return None
    geno, meta = prepared
    geno = geno.reindex(index).sort_index()
    meta = dict(meta)
    if adapter is AAAdapter:
        # A new residue set, reference or hardcall grouping needs its own design.
        if len(after) < 2 or str(variant_id).startswith("MOTIF_"):
            return None
        labels = after.index.astype(str).str.rsplit("_", n=1).str[-1]
        if any(len(label) != 1 for label in labels):
            return None
        data = hladat.AA.data.loc[after.index, index]
        reference = str(data.sum(axis=1).idxmax()).rsplit("_", 1)[-1]
        if reference != meta["Ref_AA"]:
            return None
        columns = list(geno.attrs.get("test_columns", geno.columns))
        if not columns or not any(geno[c].nunique(dropna=True) > 1 for c in columns):
            return None
        meta["AA_AF"] = aa_frequency(geno, geno.index)
    return geno, meta


def _run_many_one_variant(variant_id, *, adapter, original, index, states):
    """Prepare a variant once where possible, then test eligible phenotypes."""
    shared = None
    if original.type == "softcall":
        shared = adapter.build_geno(original, variant_id, index,
            **({"retain_reference": True} if adapter is AAAdapter else {}))
    results = {}
    for name, state in states.items():
        if variant_id not in state["variant_ids"]:
            continue
        try:
            prepared = None if shared is None else _shared_genotype(
                adapter, original, state["hladat"], variant_id, state["yser"].index, shared)
            results[name] = _run_standard_one_variant(variant_id, state=state, _prepared=prepared)
        except Exception as exc:
            exc.add_note(f"While analysing phenotype {name!r}, variant {variant_id!r}.")
            raise
    return results


def run_standard_many(adapter, hladat, config, phenotypes, famfile=None, covar=None,
                      condition_on=None, *, variant_filter=None, verbose=True,
                      use_progress_bar=False, print_every=100,
                      simple_qc=True, maf_filter=None):
    """Test each variant against its eligible phenotypes using one worker pool."""
    ys = prepare_phenotypes(phenotypes, famfile)
    covdf = prepare_covar(covar, next(iter(ys.values())).index)
    states, variants = {}, {}
    for name, y in ys.items():
        if verbose and (simple_qc or maf_filter is not None):
            print(f"QC for phenotype {name!r}:", flush=True)
        try:
            state, ids = _prepare_standard(
                adapter, hladat, config, y=y, covar=covdf,
                condition_on=condition_on, variant_filter=variant_filter, verbose=False,
                simple_qc=simple_qc, maf_filter=maf_filter, qc_verbose=verbose,
            )
        except Exception as exc:
            exc.add_note(f"While preparing phenotype {name!r}.")
            raise
        states[name] = dict(state, variant_ids=set(ids))
        variants.update(dict.fromkeys(ids))
    index = pd.DataFrame(ys).dropna(how="all").index
    rows = {name: [] for name in ys}
    if verbose:
        conditions = _normalize_condition_on(condition_on)
        print("----------------", flush=True)
        print(f"STARTING ANALYSES on:\t{adapter.KIND}, model={config.model_type}", flush=True)
        print(f"VARIANTS SCHEDULED FOR ANALYSIS:\t{len(variants)}", flush=True)
        print(f"Analysing {len(ys)} phenotypes across {len(variants)} variants.", flush=True)
        if conditions:
            print(f"CONDITIONING ON:\t{conditions}", flush=True)
        print(
            f"parallel: n_jobs={config.n_jobs}, backend={config.backend}, "
            f"batch_size={getattr(config, 'batch_size', 32)}, chunksize={getattr(config, 'chunksize', None)}",
            flush=True,
        )
        print("----------------", flush=True)
        print()
    progress = ProgressPrinter(total=len(variants), desc=f"standard_many[{adapter.KIND}]",
        use_tqdm=use_progress_bar, print_every=print_every) if verbose else None
    worker = partial(_run_many_one_variant, adapter=adapter, original=hladat, index=index, states=states)
    try:
        for output in parallel_imap_batched(worker, list(variants), config.n_jobs, config.backend,
                batch_size=config.batch_size, max_in_flight=config.chunksize):
            for name, result in output.items():
                rows[name].extend(result if isinstance(result, list) else [result])
            if progress is not None:
                progress.update(1)
    finally:
        if progress is not None:
            progress.close()
    results = {}
    for name, values in rows.items():
        df = pd.DataFrame(values)
        for column in ("COND_VARIANTS", "SKIPPED_COND_VARIANTS"):
            if column in df:
                df[column] = df[column].replace("", np.nan)
        results[name] = _clean_output(df)
        if adapter is AAAdapter:
            results[name] = _ensure_aa_output_info(results[name])
    _many_saving_message(verbose)
    return results
