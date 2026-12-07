"""
Fold-internal CAT (Computerized Adaptive Testing) Item-and-Score-Conditioned Biomarker Residuals.
Eliminates adaptive-difficulty Simpson's Paradox with zero test-set leakage.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from fe_grandmaster import _safe_float


def compute_cat_adjusted_biomarkers(
    fit_st: List[Dict[str, str]],
    eval_lists: List[List[Dict[str, str]]],
    clips_by_subj: Dict[str, List[Dict[str, str]]],
    w2v_map: Dict[str, Dict[str, float]],
    rhy_map: Dict[str, Dict[str, float]],
    pask_map: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[np.ndarray]:
    by_item: Dict[Tuple[str, str, str, int], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    by_task: Dict[Tuple[str, str, int], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    def _clip_metrics(fn: str) -> Optional[Dict[str, float]]:
        wm = w2v_map.get(fn)
        rm = rhy_map.get(fn)
        pm = pask_map.get(fn) if pask_map is not None else None
        w_ok = wm is not None and wm.get("non_empty", 0.0) > 0.5
        p_ok = pm is not None and pm.get("pask_non_empty", 0.0) > 0.5
        if not w_ok and not p_ok and rm is None:
            return None
        out: Dict[str, float] = {}
        if w_ok and p_ok:
            out["sim"] = 0.58 * pm["pask_window_sim"] + 0.42 * wm["window_sim"]
            out["skel"] = 0.58 * pm["pask_skel_sim"] + 0.42 * wm["phonetic_sim"]
            out["nll"] = 0.58 * min(pm["pask_ctc_nll"], 12.0) + 0.42 * min(wm["ctc_nll"], 12.0)
            out["ent"] = 0.58 * pm["pask_ent"] + 0.42 * wm["ctc_ent"]
        elif p_ok:
            out["sim"] = pm["pask_window_sim"]
            out["skel"] = pm["pask_skel_sim"]
            out["nll"] = min(pm["pask_ctc_nll"], 12.0)
            out["ent"] = pm["pask_ent"]
        elif w_ok:
            out["sim"] = wm["window_sim"]
            out["skel"] = wm["phonetic_sim"]
            out["nll"] = min(wm["ctc_nll"], 12.0)
            out["ent"] = wm["ctc_ent"]
        if rm is not None:
            out["dmfcc"] = rm["dmfcc_vel_mean"]
        return out

    for s in fit_st:
        inst = s.get("instrument", "wj4")
        for c in clips_by_subj.get(s["subject_id"], []):
            sc = _safe_float(c.get("item_score", ""))
            if math.isnan(sc):
                continue
            sbin = 1 if sc >= 0.5 else 0
            tk = c.get("task", "")
            txt = (c.get("expected_text") or "").strip()
            cm = _clip_metrics(c["filename"])
            if not cm:
                continue
            for k, v in cm.items():
                by_item[(inst, tk, txt, sbin)][k].append(v)
                by_task[(inst, tk, sbin)][k].append(v)

    task_prior: Dict[Tuple[str, str, int, str], float] = {}
    for (inst, tk, sbin), md in by_task.items():
        for k, vals in md.items():
            task_prior[(inst, tk, sbin, k)] = float(np.mean(vals)) if vals else 0.0

    item_eb_mean: Dict[Tuple[str, str, str, int, str], float] = {}
    shrink_m = 6.0
    for (inst, tk, txt, sbin), md in by_item.items():
        for k, vals in md.items():
            pr = task_prior.get((inst, tk, sbin, k), 0.0)
            n = len(vals)
            item_eb_mean[(inst, tk, txt, sbin, k)] = (n * float(np.mean(vals)) + shrink_m * pr) / (n + shrink_m)

    outs: List[np.ndarray] = []
    for st_list in eval_lists:
        rows = []
        for s in st_list:
            inst = s.get("instrument", "wj4")
            acc: Dict[str, List[float]] = defaultdict(list)
            for c in clips_by_subj.get(s["subject_id"], []):
                sc = _safe_float(c.get("item_score", ""))
                if math.isnan(sc):
                    continue
                sbin = 1 if sc >= 0.5 else 0
                tk = c.get("task", "")
                txt = (c.get("expected_text") or "").strip()
                cm = _clip_metrics(c["filename"])
                if not cm:
                    continue
                for k, v in cm.items():
                    base = item_eb_mean.get(
                        (inst, tk, txt, sbin, k),
                        task_prior.get((inst, tk, sbin, k), 0.0),
                    )
                    res = v - base
                    acc[f"{k}_all"].append(res)
                    acc[f"{k}_c{sbin}"].append(res)
                    acc[f"{tk}_{k}"].append(res)

            def _m(key: str) -> float:
                vals = acc.get(key)
                return float(np.mean(vals)) if vals else math.nan

            rows.append([
                _m("sim_all"), _m("sim_c1"), _m("sim_c0"),
                _m("skel_all"), _m("skel_c1"), _m("skel_c0"),
                _m("nll_all"), _m("nll_c1"), _m("nll_c0"),
                _m("ent_all"), _m("ent_c1"), _m("ent_c0"),
                _m("dmfcc_all"), _m("dmfcc_c1"), _m("dmfcc_c0"),
                _m("blending_sim"), _m("deletion_sim"), _m("sentence_repetition_sim"),
                _m("blending_nll"), _m("sentence_repetition_nll"),
            ])
        outs.append(np.asarray(rows, dtype=np.float64))
    return outs
