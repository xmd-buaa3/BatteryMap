"""
Priority-guided Redundancy-Safe SHAP pre-filter.

Provides SafeRedundancyFilter, a BaseFilter-compatible replacement for the
correlation-filter stage.  It does not perform SHAP selection itself; it
returns survivor features for the existing SHAP selector.

Algorithm summary
-----------------
1. Build redundancy groups via connected components on the correlation graph.
2. Compute combined target relevance (LinearRel + MI) for every feature.
3. Within each multi-feature component, select an initial representative via
   lexicographic ordering (priority → target_relevance → column_order).
4. For every non-representative candidate, apply four safety gates:
   - direct redundancy  (|Pearson| ≥ τ)
   - target relevance   (candidate not clearly more relevant than retained)
   - residual relevance (Ridge-residualised candidate has no target signal)
   - incremental gain   (adding candidate does not improve CV performance)
5. Delete only when ALL gates pass.  Keep otherwise.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from feature_selection.selectors.filter_methods import BaseFilter

PriorityGetter = Callable[[str], int]


# ---------------------------------------------------------------------------
# Default priority getter (extracted from CorrelationFilter._get_priority)
# ---------------------------------------------------------------------------

def default_priority_getter(feature_name: str) -> int:
    """Replicate the five-level physical-priority mapping (Appendix A.4).

    Returns 1 (highest) through 5 (lowest).  Unmatched features default to 5.
    Level 1: Core mechanism
    Level 2: Morphological
    Level 3: Statistical
    Level 4: Outcome
    Level 5: Others
    """
    f_lower = feature_name.lower()

    # Level 2 — morphological features (match first to avoid substring clashes)
    l2_keywords = [
        'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
        't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
        'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
        'tevi_', 'tevd_',
    ]
    if any(x in f_lower for x in l2_keywords):
        return 2

    # Level 1 — core mechanism
    l1_keywords = [
        'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
        'icp', 'dvp', 'icv', 'dvv',
        'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
        'ambient_temperature',
    ]
    if any(x in f_lower for x in l1_keywords):
        return 1

    # Level 3 — statistical features
    l3_keywords = ['skew_', 'kurtosis_', 'var_', 'median_']
    if any(x in f_lower for x in l3_keywords):
        return 3

    # Level 4 — outcome features
    l4_keywords = [
        'discharge_capacity', 'charge_capacity',
        'discharge_energy', 'charge_energy',
    ]
    if any(x in f_lower for x in l4_keywords):
        return 4

    return 5


# ---------------------------------------------------------------------------
# Swap priority getters for TrackFS ablation experiments
# ---------------------------------------------------------------------------

def swap_l1l2_priority_getter(feature_name: str) -> int:
    """L1↔L2 swap: 原 L2 升为 L1，原 L1 降为 L2。

    物理意义：测试将曲线形态特征置于最高优先级。
    """
    f_lower = feature_name.lower()

    # 原 L2 → 升为 L1
    l2_keywords = [
        'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
        't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
        'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
        'tevi_', 'tevd_',
    ]
    if any(x in f_lower for x in l2_keywords):
        return 1

    # 原 L1 → 降为 L2
    l1_keywords = [
        'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
        'icp', 'dvp', 'icv', 'dvv',
        'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
        'ambient_temperature',
    ]
    if any(x in f_lower for x in l1_keywords):
        return 2

    # L3、L4、L5 保持不变
    if any(x in f_lower for x in ['skew_', 'kurtosis_', 'var_', 'median_']):
        return 3
    if any(x in f_lower for x in ['discharge_capacity', 'charge_capacity', 'discharge_energy', 'charge_energy']):
        return 4

    return 5


def swap_l1l3_priority_getter(feature_name: str) -> int:
    """L1↔L3 swap: 原 L3 统计特征升为 L1，原 L1 降为 L3。

    物理意义：测试将统计特征置于最高优先级。
    """
    f_lower = feature_name.lower()

    # 原 L2 保持不变（优先匹配）
    l2_keywords = [
        'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
        't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
        'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
        'tevi_', 'tevd_',
    ]
    if any(x in f_lower for x in l2_keywords):
        return 2

    # 原 L3 统计特征 → 升为 L1
    if any(x in f_lower for x in ['skew_', 'kurtosis_', 'var_', 'median_']):
        return 1

    # 原 L1 → 降为 L3
    l1_keywords = [
        'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
        'icp', 'dvp', 'icv', 'dvv',
        'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
        'ambient_temperature',
    ]
    if any(x in f_lower for x in l1_keywords):
        return 3

    # L4 结果特征保持不变
    if any(x in f_lower for x in ['discharge_capacity', 'charge_capacity', 'discharge_energy', 'charge_energy']):
        return 4

    return 5


def swap_l1l4_priority_getter(feature_name: str) -> int:
    """L1↔L4 swap: 原 L4 结果特征升为 L1，原 L1 降为 L4。

    物理意义：测试将容量/能量结果特征置于最高优先级。
    """
    f_lower = feature_name.lower()

    # 原 L2 保持不变（优先匹配）
    l2_keywords = [
        'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
        't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
        'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
        'tevi_', 'tevd_',
    ]
    if any(x in f_lower for x in l2_keywords):
        return 2

    # 原 L4 结果特征 → 升为 L1
    if any(x in f_lower for x in ['discharge_capacity', 'charge_capacity', 'discharge_energy', 'charge_energy']):
        return 1

    # 原 L1 → 降为 L4
    l1_keywords = [
        'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
        'icp', 'dvp', 'icv', 'dvv',
        'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
        'ambient_temperature',
    ]
    if any(x in f_lower for x in l1_keywords):
        return 4

    # L3 统计特征保持不变
    if any(x in f_lower for x in ['skew_', 'kurtosis_', 'var_', 'median_']):
        return 3

    return 5


def swap_l1l5_priority_getter(feature_name: str) -> int:
    """L1↔L5 swap: 原 L5 升为 L1，原 L1 降为 L5。

    物理意义：完全反转物理先验，测试「其他特征」优先保留的效果。
    """
    f_lower = feature_name.lower()

    # 原 L2 保持不变（优先匹配）
    l2_keywords = [
        'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
        't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
        'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
        'tevi_', 'tevd_',
    ]
    if any(x in f_lower for x in l2_keywords):
        return 2

    # 原 L1 → 降为 L5
    l1_keywords = [
        'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
        'icp', 'dvp', 'icv', 'dvv',
        'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
        'ambient_temperature',
    ]
    if any(x in f_lower for x in l1_keywords):
        return 5

    # L3、L4 保持不变
    if any(x in f_lower for x in ['skew_', 'kurtosis_', 'var_', 'median_']):
        return 3
    if any(x in f_lower for x in ['discharge_capacity', 'charge_capacity', 'discharge_energy', 'charge_energy']):
        return 4

    # 原 L5 兜底 → 升为 L1
    return 1


# ---------------------------------------------------------------------------
# Configuration & data records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrackFSConfig:
    """Hyper-parameter container for SafeRedundancyFilter.

    Notes
    -----
    Between-group Pearson pruning is not needed: BFS connected-component
    grouping at ``corr_threshold`` already captures every feature pair whose
    |Pearson| exceeds that threshold, so a stricter cross-component pass
    would never find any remaining redundant pair.
    """

    corr_threshold: float = 0.85
    delta_rel: float = 0.03
    epsilon_residual: float = 0.02
    epsilon_gain: float = 0.005

    w_priority: float = 0.45
    w_relevance: float = 0.55
    w_corr_rel: float = 0.40
    w_mi_rel: float = 0.60

    representative_strategy: str = "lexicographic"
    cv_folds: int = 5
    random_state: int = 42
    evaluate_incremental_gain: bool = False

    priority_table_path: Optional[str] = None
    min_component_size: int = 2


@dataclass
class RedundancyComponent:
    component_id: int
    features: Tuple[str, ...]
    initial_representative: Optional[str] = None


@dataclass(frozen=True)
class TargetRelevance:
    feature: str
    pearson_abs: float
    spearman_abs: float
    linear_rel: float
    mutual_info: float
    linear_rel_norm: float
    mutual_info_norm: float
    combined_score: float


@dataclass(frozen=True)
class DeletionDecision:
    feature: str
    component_id: int
    delete_stage: str
    retained_against: Tuple[str, ...]
    redundant_gate: bool
    target_relevance_gate: bool
    residual_gate: bool
    incremental_gain_gate: bool
    incremental_gain_evaluated: bool
    deleted: bool
    reason: str
    residual_pearson_abs: float = 0.0
    residual_spearman_abs: float = 0.0
    residual_relevance: float = 0.0
    baseline_score: Optional[float] = None
    candidate_score: Optional[float] = None
    incremental_gain: Optional[float] = None


# ---------------------------------------------------------------------------
# Main filter class
# ---------------------------------------------------------------------------

class SafeRedundancyFilter(BaseFilter):
    """BaseFilter-compatible supervised redundancy-safe feature filter.

    Replaces the traditional hard-deletion correlation stage with four-gate
    safety checks before any feature is removed.

    Parameters
    ----------
    config : TrackFSConfig, optional
    priority_getter : PriorityGetter, optional
        Defaults to `default_priority_getter`.
    priority_table : dict, optional
        Mapping from feature name to priority level (1-5).  Entries in this
        table override the built-in keyword-based priority getter.
    """

    _PRIORITY_SCORE_MAP: Dict[int, float] = {
        1: 1.00, 2: 0.80, 3: 0.60, 4: 0.40, 5: 0.20,
    }

    def __init__(
        self,
        config: Optional[TrackFSConfig] = None,
        priority_getter: Optional[PriorityGetter] = None,
        priority_table: Optional[Dict[str, int]] = None,
    ) -> None:
        super().__init__(mode=0, threshold=config.corr_threshold if config else 0.85)
        self.config = config or TrackFSConfig()
        self._priority_getter = priority_getter or default_priority_getter
        self._priority_table = priority_table or {}
        self.logger = logging.getLogger(
            f"BatteryFeatureProject.{self.__class__.__name__}"
        )

        # Extended diagnostics (in addition to BaseFilter.drop_report_)
        self.component_report_: pd.DataFrame = pd.DataFrame()
        self.relevance_report_: pd.DataFrame = pd.DataFrame()
        self.decision_report_: pd.DataFrame = pd.DataFrame()
        self._group_membership_: pd.DataFrame = pd.DataFrame()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """Run the full redundancy-safe selection pipeline.

        Returns
        -------
        List[str]
            Feature names that survived all safety gates.
        """
        self._validate_inputs(X, y)

        corr_abs = self._compute_abs_correlation_matrix(X)
        components = self._build_redundancy_components(corr_abs)
        relevance = self._compute_target_relevance(X, y)

        self.logger.info(
            "TrackFS: %d features → %d redundancy components",
            len(X.columns), len(components),
        )

        survivors: List[str] = []
        all_decisions: List[DeletionDecision] = []

        singletons = [c for c in components if len(c.features) < self.config.min_component_size]
        multi = [c for c in components if len(c.features) >= self.config.min_component_size]

        for comp in singletons:
            survivors.extend(comp.features)

        multi.sort(key=lambda c: len(c.features), reverse=True)

        for comp in multi:
            comp_survivors, comp_decisions = self._select_component_survivors(
                comp, X, y, relevance, corr_abs,
            )
            survivors.extend(comp_survivors)
            all_decisions.extend(comp_decisions)

        # --- build drop_report_ (BaseFilter compatibility) ---
        drop_records = []
        for d in all_decisions:
            if d.deleted:
                ref = d.retained_against[0] if d.retained_against else ""
                corr_val = corr_abs.loc[d.feature, ref] if ref in corr_abs.columns else np.nan
                cand_rel = relevance.get(d.feature)
                ref_rel = relevance.get(ref) if ref else None
                drop_records.append({
                    'deleted_feature': d.feature,
                    'kept_representative': ref,
                    'source_group': d.component_id,
                    'feature_feature_corr_abs': corr_val,
                    'delete_stage': d.delete_stage,
                    'deleted_priority': self._get_priority(d.feature),
                    'representative_priority': self._get_priority(ref) if ref else None,
                    'deleted_target_relevance': cand_rel.combined_score if cand_rel else 0.0,
                    'representative_target_relevance': ref_rel.combined_score if ref_rel else 0.0,
                    'residual_relevance': d.residual_relevance,
                    'incremental_gain': d.incremental_gain,
                    'baseline_score': d.baseline_score,
                    'candidate_score': d.candidate_score,
                    'epsilon_residual': self.config.epsilon_residual,
                    'epsilon_gain': self.config.epsilon_gain if self.config.evaluate_incremental_gain else None,
                    'delete_reason': d.reason,
                    'method': 'trackfs',
                })
        self.drop_report_ = pd.DataFrame(drop_records)
        if not self.drop_report_.empty:
            self.drop_report_ = self.drop_report_.sort_values(
                by='feature_feature_corr_abs', ascending=False,
            )

        # --- build extended reports ---
        self._build_component_report(components, relevance, survivors)
        self._build_relevance_report(relevance)
        self._build_decision_report(all_decisions)
        self._build_group_membership(components, survivors)

        self.selected_features_ = survivors
        n_deleted = sum(1 for d in all_decisions if d.deleted)
        self.logger.info(
            "TrackFS done: %d survivors, %d deleted, %d components",
            len(survivors), n_deleted, len(components),
        )
        return survivors

    def get_component_report(self) -> pd.DataFrame:
        return self.component_report_

    def get_relevance_report(self) -> pd.DataFrame:
        return self.relevance_report_

    def get_decision_report(self) -> pd.DataFrame:
        return self.decision_report_

    # ------------------------------------------------------------------
    # Internal: validation & priority
    # ------------------------------------------------------------------

    def _validate_inputs(self, X: pd.DataFrame, y: pd.Series) -> None:
        if X.shape[0] != len(y):
            raise ValueError(
                f"X has {X.shape[0]} rows but y has {len(y)} rows"
            )
        if X.shape[0] < 5:
            raise ValueError("Need at least 5 samples for stable correlation")

    def _get_priority(self, feature: str) -> int:
        if feature in self._priority_table:
            return self._priority_table[feature]
        return self._priority_getter(feature)

    def _priority_score(self, feature: str) -> float:
        level = self._get_priority(feature)
        return self._PRIORITY_SCORE_MAP.get(level, 0.20)

    # ------------------------------------------------------------------
    # Internal: correlation & graph
    # ------------------------------------------------------------------

    def _compute_abs_correlation_matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.corr(method='pearson').abs()

    def _build_redundancy_components(
        self, corr_abs: pd.DataFrame,
    ) -> List[RedundancyComponent]:
        threshold = self.config.corr_threshold
        adj = corr_abs >= threshold
        np.fill_diagonal(adj.values, False)

        features = list(corr_abs.columns)
        visited: set = set()
        components: List[RedundancyComponent] = []

        for feat in features:
            if feat in visited:
                continue
            queue = [feat]
            visited.add(feat)
            comp_feats: List[str] = []
            while queue:
                node = queue.pop(0)
                comp_feats.append(node)
                neighbors = adj.columns[adj.loc[node]].tolist()
                for nb in neighbors:
                    if nb not in visited:
                        visited.add(nb)
                        queue.append(nb)
            components.append(RedundancyComponent(
                component_id=len(components),
                features=tuple(comp_feats),
            ))

        return components

    # ------------------------------------------------------------------
    # Internal: target relevance
    # ------------------------------------------------------------------

    def _compute_target_relevance(
        self, X: pd.DataFrame, y: pd.Series,
    ) -> Dict[str, TargetRelevance]:
        linear_rel_raw = self._compute_linear_relevance(X, y)
        mi_scores = self._compute_mutual_information(X, y)

        linear_rel_max = {k: max(v[0], v[1]) for k, v in linear_rel_raw.items()}
        linear_norm = self._normalize_scores(linear_rel_max)
        mi_norm = self._normalize_scores(mi_scores)

        w_l = self.config.w_corr_rel
        w_m = self.config.w_mi_rel

        result: Dict[str, TargetRelevance] = {}
        for feat in X.columns:
            pearson_val, spearman_val = linear_rel_raw.get(feat, (0.0, 0.0))
            mi_val = mi_scores.get(feat, 0.0)
            combined = w_l * linear_norm.get(feat, 0.0) + w_m * mi_norm.get(feat, 0.0)
            result[feat] = TargetRelevance(
                feature=feat,
                pearson_abs=pearson_val,
                spearman_abs=spearman_val,
                linear_rel=max(pearson_val, spearman_val),
                mutual_info=mi_val,
                linear_rel_norm=linear_norm.get(feat, 0.0),
                mutual_info_norm=mi_norm.get(feat, 0.0),
                combined_score=combined,
            )
        return result

    def _compute_linear_relevance(
        self, X: pd.DataFrame, y: pd.Series,
    ) -> Dict[str, Tuple[float, float]]:
        result: Dict[str, Tuple[float, float]] = {}
        for col in X.columns:
            series = X[col].fillna(0)
            if series.std() < 1e-12:
                result[col] = (0.0, 0.0)
                continue
            try:
                p = abs(pearsonr(series, y)[0])
            except Exception:
                p = 0.0
            try:
                s = abs(spearmanr(series, y)[0])
            except Exception:
                s = 0.0
            result[col] = (p, s)
        return result

    def _compute_mutual_information(
        self, X: pd.DataFrame, y: pd.Series,
    ) -> Dict[str, float]:
        X_clean = X.fillna(0)
        try:
            mi = mutual_info_regression(
                X_clean, y, random_state=self.config.random_state,
            )
            return dict(zip(X.columns, mi))
        except Exception:
            self.logger.warning("MI computation failed; falling back to zeros")
            return {c: 0.0 for c in X.columns}

    @staticmethod
    def _normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
        vals = list(scores.values())
        vmin = min(vals)
        vmax = max(vals)
        denom = vmax - vmin
        if denom < 1e-12:
            return {k: 0.0 for k in scores}
        return {k: (v - vmin) / denom for k, v in scores.items()}

    # ------------------------------------------------------------------
    # Internal: component-level survivor selection
    # ------------------------------------------------------------------

    def _select_component_survivors(
        self,
        component: RedundancyComponent,
        X: pd.DataFrame,
        y: pd.Series,
        relevance: Dict[str, TargetRelevance],
        corr_abs: pd.DataFrame,
    ) -> Tuple[List[str], List[DeletionDecision]]:
        ranked = self._rank_component_features(component.features, relevance)
        retained = [ranked[0]]
        component.initial_representative = ranked[0]
        decisions: List[DeletionDecision] = []

        for candidate in ranked[1:]:
            R_direct = self._find_directly_redundant(candidate, retained, corr_abs)

            if not R_direct:
                retained.append(candidate)
                continue

            gate_redundant = True
            gate_target = self._check_target_relevance_gate(candidate, R_direct, relevance)
            gate_residual, res_p, res_s, res_max = self._check_residual_gate(candidate, R_direct, X, y)

            gain_evaluated = False
            gate_gain = True
            baseline_score = None
            candidate_score = None
            inc_gain = None
            if self.config.evaluate_incremental_gain:
                gain_evaluated = True
                gate_gain, baseline_score, candidate_score, inc_gain = (
                    self._check_incremental_gain_gate(candidate, retained, X, y)
                )

            deleted = gate_redundant and gate_target and gate_residual and gate_gain
            reason = (
                "redundant_and_no_incremental_target_information" if deleted
                else "kept_by_safety_gate"
            )

            decisions.append(DeletionDecision(
                feature=candidate,
                component_id=component.component_id,
                delete_stage="within_group",
                retained_against=tuple(R_direct),
                redundant_gate=gate_redundant,
                target_relevance_gate=gate_target,
                residual_gate=gate_residual,
                incremental_gain_gate=gate_gain,
                incremental_gain_evaluated=gain_evaluated,
                deleted=deleted,
                reason=reason,
                residual_pearson_abs=res_p,
                residual_spearman_abs=res_s,
                residual_relevance=res_max,
                baseline_score=baseline_score,
                candidate_score=candidate_score,
                incremental_gain=inc_gain,
            ))

            if not deleted:
                retained.append(candidate)

        return retained, decisions

    def _rank_component_features(
        self,
        features: Sequence[str],
        relevance: Dict[str, TargetRelevance],
    ) -> List[str]:
        strategy = self.config.representative_strategy
        scored: List[Tuple] = []
        for f in features:
            prio_level = self._get_priority(f)
            prio_score = self._priority_score(f)
            rel = relevance.get(f)
            combined = rel.combined_score if rel else 0.0
            if strategy == "weighted":
                group_score = (
                    self.config.w_priority * prio_score
                    + self.config.w_relevance * combined
                )
                scored.append((-group_score, prio_level, -combined, f))
            else:
                scored.append((prio_level, -combined, f))
        scored.sort(key=lambda x: tuple(x[:-1]))
        return [s[-1] for s in scored]

    def _find_directly_redundant(
        self,
        candidate: str,
        retained: Sequence[str],
        corr_abs: pd.DataFrame,
    ) -> List[str]:
        threshold = self.config.corr_threshold
        result = []
        for r in retained:
            if r in corr_abs.columns and corr_abs.loc[candidate, r] >= threshold:
                result.append(r)
        # Sort by correlation descending so [0] is the most redundant
        result.sort(key=lambda r: corr_abs.loc[candidate, r], reverse=True)
        return result

    # ------------------------------------------------------------------
    # Internal: safety gates
    # ------------------------------------------------------------------

    def _check_target_relevance_gate(
        self,
        candidate: str,
        R_direct: Sequence[str],
        relevance: Dict[str, TargetRelevance],
    ) -> bool:
        cand_rel = relevance.get(candidate)
        cand_score = cand_rel.combined_score if cand_rel else 0.0

        best_ref_score = max(
            (relevance.get(r).combined_score if relevance.get(r) else 0.0)
            for r in R_direct
        )
        return cand_score <= best_ref_score + self.config.delta_rel

    def _check_residual_gate(
        self,
        candidate: str,
        R_direct: Sequence[str],
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[bool, float, float, float]:
        try:
            residual, r2_score = self._fit_residual(candidate, R_direct, X)
            if r2_score > 0.999:
                return True, 0.0, 0.0, 0.0
            p = abs(pearsonr(residual, y)[0])
            s = abs(spearmanr(residual, y)[0])
            linear_rel = max(p, s)
            return linear_rel < self.config.epsilon_residual, p, s, linear_rel
        except Exception:
            self.logger.debug(
                "Residual gate failed for %s; keeping (conservative)", candidate,
            )
            return False, 0.0, 0.0, 0.0

    def _fit_residual(
        self,
        candidate: str,
        R_direct: Sequence[str],
        X: pd.DataFrame,
    ) -> Tuple[pd.Series, float]:
        X_pred = X[list(R_direct)].fillna(0)
        y_true = X[candidate].fillna(0)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_pred)

        model = Ridge(alpha=1.0, fit_intercept=True, random_state=self.config.random_state)
        model.fit(X_scaled, y_true)
        predicted = model.predict(X_scaled)
        r2 = model.score(X_scaled, y_true)
        residual = pd.Series(y_true.values - predicted, index=X.index)
        return residual, r2

    def _check_incremental_gain_gate(
        self,
        candidate: str,
        retained_context: Sequence[str],
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[bool, float, float, float]:
        try:
            from sklearn.model_selection import cross_val_score

            import lightgbm as lgb

            baseline_cols = list(retained_context)
            candidate_cols = baseline_cols + [candidate]

            model = lgb.LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                objective='regression_l1',
                metric='mae',
                verbose=-1,
                random_state=self.config.random_state,
            )

            score_base = cross_val_score(
                model, X[baseline_cols].fillna(0), y,
                cv=min(self.config.cv_folds, X.shape[0]),
                scoring='neg_mean_absolute_error',
            ).mean()

            score_cand = cross_val_score(
                model, X[candidate_cols].fillna(0), y,
                cv=min(self.config.cv_folds, X.shape[0]),
                scoring='neg_mean_absolute_error',
            ).mean()

            gain = score_cand - score_base
            return gain < self.config.epsilon_gain, score_base, score_cand, gain
        except Exception:
            self.logger.debug(
                "Incremental gain gate failed for %s; keeping (conservative)", candidate,
            )
            return False, 0.0, 0.0, 0.0

    # ------------------------------------------------------------------
    # Internal: report builders
    # ------------------------------------------------------------------

    def _build_component_report(
        self,
        components: List[RedundancyComponent],
        relevance: Dict[str, TargetRelevance],
        survivors: List[str],
    ) -> None:
        rows = []
        survivor_set = set(survivors)
        for comp in components:
            for feat in comp.features:
                rel = relevance.get(feat)
                prio_level = self._get_priority(feat)
                prio_score = self._priority_score(feat)
                is_rep = feat == comp.initial_representative
                init_score = None
                if self.config.representative_strategy == "weighted":
                    init_score = (
                        self.config.w_priority * prio_score
                        + self.config.w_relevance * (rel.combined_score if rel else 0.0)
                    )
                rows.append({
                    'group_id': comp.component_id,
                    'component_size': len(comp.features),
                    'feature': feat,
                    'priority_level': prio_level,
                    'priority_score': prio_score,
                    'target_relevance': rel.combined_score if rel else 0.0,
                    'initial_selection_score': init_score,
                    'is_initial_representative': is_rep,
                    'is_retained_after_safety_check': feat in survivor_set,
                })
        self.component_report_ = pd.DataFrame(rows)

    def _build_relevance_report(
        self, relevance: Dict[str, TargetRelevance],
    ) -> None:
        rows = []
        for feat, rel in relevance.items():
            rows.append({
                'feature': feat,
                'pearson_abs': rel.pearson_abs,
                'spearman_abs': rel.spearman_abs,
                'linear_rel': rel.linear_rel,
                'mutual_info': rel.mutual_info,
                'linear_rel_norm': rel.linear_rel_norm,
                'mutual_info_norm': rel.mutual_info_norm,
                'combined_score': rel.combined_score,
            })
        self.relevance_report_ = pd.DataFrame(rows).sort_values(
            by='combined_score', ascending=False,
        )

    def _build_decision_report(
        self, decisions: List[DeletionDecision],
    ) -> None:
        if not decisions:
            self.decision_report_ = pd.DataFrame()
            return
        rows = []
        for d in decisions:
            rows.append({
                'feature': d.feature,
                'component_id': d.component_id,
                'delete_stage': d.delete_stage,
                'retained_against': ';'.join(d.retained_against),
                'redundant_gate': d.redundant_gate,
                'target_relevance_gate': d.target_relevance_gate,
                'residual_gate': d.residual_gate,
                'residual_pearson_abs': d.residual_pearson_abs,
                'residual_spearman_abs': d.residual_spearman_abs,
                'residual_relevance': d.residual_relevance,
                'incremental_gain_gate': d.incremental_gain_gate,
                'incremental_gain_evaluated': d.incremental_gain_evaluated,
                'baseline_score': d.baseline_score,
                'candidate_score': d.candidate_score,
                'incremental_gain': d.incremental_gain,
                'deleted': d.deleted,
                'reason': d.reason,
            })
        self.decision_report_ = pd.DataFrame(rows)

    def _build_selection_summary(self) -> Dict[str, Any]:
        n_deleted = int((self.decision_report_['deleted'] == True).sum()) if not self.decision_report_.empty else 0  # noqa: E712
        n_within = int((self.decision_report_['delete_stage'] == 'within_group').sum()) if not self.decision_report_.empty else 0
        n_components = len(self.component_report_['group_id'].unique()) if not self.component_report_.empty else 0
        n_singletons = int((self.component_report_['component_size'] == 1).sum()) if not self.component_report_.empty else 0
        return {
            'input_feature_count': len(self.relevance_report_) if not self.relevance_report_.empty else 0,
            'redundancy_group_count': n_components,
            'singleton_count': n_singletons,
            'candidate_before_shap_count': len(self.selected_features_),
            'deleted_within_group_count': n_deleted,
            'final_feature_count': len(self.selected_features_),
            'trackfs_config': {
                'corr_threshold': self.config.corr_threshold,
                'delta_rel': self.config.delta_rel,
                'epsilon_residual': self.config.epsilon_residual,
                'epsilon_gain': self.config.epsilon_gain,
                'representative_strategy': self.config.representative_strategy,
                'evaluate_incremental_gain': self.config.evaluate_incremental_gain,
            },
            'incremental_gain_enabled': self.config.evaluate_incremental_gain,
        }

    # ------------------------------------------------------------------
    # Public: persistence & group membership
    # ------------------------------------------------------------------

    def save_reports(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        prefix = os.path.join(output_dir, 'trackfs')

        if not self.component_report_.empty:
            self.component_report_.to_csv(f'{prefix}_redundancy_groups.csv', index=False)
        if not self.relevance_report_.empty:
            self.relevance_report_.to_csv(f'{prefix}_target_relevance_scores.csv', index=False)
        if not self.drop_report_.empty:
            self.drop_report_.to_csv(f'{prefix}_deleted_features_audit.csv', index=False)
        if self.selected_features_:
            gm = self._group_membership_
            if not gm.empty:
                gm_survivors = gm[gm['is_retained']][['feature', 'component_id']]
                gm_survivors.to_csv(
                    f'{prefix}_candidate_features_before_shap.csv', index=False,
                )
        if not self.decision_report_.empty:
            self.decision_report_.to_csv(f'{prefix}_decision_report.csv', index=False)

        summary = self._build_selection_summary()
        with open(f'{prefix}_selection_summary.json', 'w', encoding='utf-8') as fh:
            json.dump(summary, fh, indent=2, default=str)

        self.logger.info("TrackFS reports saved to %s", output_dir)

    def get_group_membership(self) -> pd.DataFrame:
        return self._group_membership_

    def _build_group_membership(
        self,
        components: List[RedundancyComponent],
        survivors: List[str],
    ) -> None:
        survivor_set = set(survivors)
        rows = []
        for comp in components:
            for feat in comp.features:
                rows.append({
                    'feature': feat,
                    'component_id': comp.component_id,
                    'canonical_group_id': comp.component_id,
                    'is_retained': feat in survivor_set,
                    'component_size': len(comp.features),
                })
        self._group_membership_ = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Public: group-level SHAP
    # ------------------------------------------------------------------

    def compute_group_shap(
        self, shap_importance_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Aggregate SHAP importance by TrackFS redundancy group.

        Parameters
        ----------
        shap_importance_df : pd.DataFrame
            Must contain columns ``feature`` and ``importance``.

        Returns
        -------
        pd.DataFrame
            Columns: group_id, representative_feature, members,
            scored_members, missing_members, group_shap_importance,
            group_shap_rank.
        """
        gm = self._group_membership_
        if gm.empty:
            return pd.DataFrame()

        shap_features = set(shap_importance_df['feature'].tolist())
        importance_map = dict(zip(
            shap_importance_df['feature'], shap_importance_df['importance'],
        ))

        groups: Dict[int, Dict] = {}
        for _, row in gm.iterrows():
            gid = row['component_id']
            feat = row['feature']
            if gid not in groups:
                groups[gid] = {
                    'group_id': gid,
                    'representative_feature': feat if row['is_retained'] else None,
                    'all_members': [],
                    'scored': [],
                    'missing': [],
                    'importance_sum': 0.0,
                }
            groups[gid]['all_members'].append(feat)
            if feat in shap_features:
                groups[gid]['scored'].append(feat)
                groups[gid]['importance_sum'] += importance_map.get(feat, 0.0)
            else:
                groups[gid]['missing'].append(feat)

        rows = []
        for gid in sorted(groups.keys()):
            g = groups[gid]
            rep = g['representative_feature']
            if rep is None and g['all_members']:
                rep = g['all_members'][0]
            rows.append({
                'group_id': gid,
                'representative_feature': rep or '',
                'members': ';'.join(g['all_members']),
                'scored_members': ';'.join(g['scored']),
                'missing_members': ';'.join(g['missing']),
                'group_shap_importance': g['importance_sum'],
            })

        result = pd.DataFrame(rows)
        if result.empty:
            return result

        result = result.sort_values(
            by=['group_shap_importance', 'representative_feature', 'group_id'],
            ascending=[False, True, True],
        ).reset_index(drop=True)
        result['group_shap_rank'] = range(1, len(result) + 1)
        return result

    # ------------------------------------------------------------------
    # Public: Markdown audit report
    # ------------------------------------------------------------------

    def save_audit_markdown(
        self,
        output_path: str,
        dataset_name: str,
        shap_importance_df: pd.DataFrame,
        final_selected_features: List[str],
        group_shap_df: Optional[pd.DataFrame] = None,
    ) -> None:
        """Write a human-readable Markdown audit report.

        Parameters
        ----------
        output_path : str
            Full path for the output ``.md`` file.
        dataset_name : str
            Dataset identifier used in the report title.
        shap_importance_df : pd.DataFrame
            SHAP importance table (columns ``feature``, ``importance``).
        final_selected_features : list of str
            Features selected by the final SHAP stage.
        group_shap_df : pd.DataFrame, optional
            Pre-computed group-level SHAP.  Computed via
            :meth:`compute_group_shap` if not provided.
        """
        if group_shap_df is None and not self._group_membership_.empty:
            group_shap_df = self.compute_group_shap(shap_importance_df)

        lines: List[str] = []
        w = lines.append

        w(f"# TrackFS Audit Report: {dataset_name}")
        w("")

        # 1. Selection Summary
        w("## 1. Selection Summary")
        w("")
        summary = self._build_selection_summary()
        w("| Key | Value |")
        w("| --- | --- |")
        for k, v in summary.items():
            if k == 'trackfs_config':
                continue
            w(f"| {k} | {v} |")
        w("")
        w("**TrackFSConfig:**")
        w("")
        cfg = summary.get('trackfs_config', {})
        for k, v in cfg.items():
            w(f"- `{k}`: {v}")
        w("")

        # 2. Final Selected Features
        w("## 2. Final Selected Features")
        w("")
        w(f"Source: `{dataset_name}_selected_features.csv`")
        w("")
        if final_selected_features:
            w("| Rank | Feature | SHAP Importance |")
            w("| --- | --- | --- |")
            imp_map = dict(zip(
                shap_importance_df['feature'], shap_importance_df['importance'],
            ))
            for i, feat in enumerate(final_selected_features, 1):
                imp = imp_map.get(feat, 0.0)
                w(f"| {i} | {feat} | {imp:.6f} |")
        else:
            w("No records.")
        w("")

        # 3. SHAP Importance
        w("## 3. SHAP Importance")
        w("")
        w(f"Source: `{dataset_name}_feature_importance.png`")
        w("")
        if not shap_importance_df.empty:
            w("| Rank | Feature | Importance |")
            w("| --- | --- | --- |")
            shap_sorted = shap_importance_df.sort_values(
                by='importance', ascending=False,
            )
            for i, (_, row) in enumerate(shap_sorted.iterrows(), 1):
                w(f"| {i} | {row['feature']} | {row['importance']:.6f} |")
        else:
            w("No records.")
        w("")

        # 4. Candidate Features Before SHAP
        w("## 4. Candidate Features Before SHAP")
        w("")
        w("Source: `trackfs_candidate_features_before_shap.csv`")
        w("")
        gm = self._group_membership_
        if not gm.empty:
            gm_surv = gm[gm['is_retained']]
            w("| Feature | Component ID |")
            w("| --- | --- |")
            for _, row in gm_surv.iterrows():
                w(f"| {row['feature']} | {row['component_id']} |")
            w("")
            w(f"Total: {len(gm_surv)} features")
        else:
            w("No records.")
        w("")

        # 5. Redundancy Groups
        w("## 5. Redundancy Groups")
        w("")
        w("Source: `trackfs_redundancy_groups.csv`")
        w("")
        cr = self.component_report_
        if not cr.empty:
            w("| Group ID | Size | Feature | Priority Level | Priority Score |"
              " Target Relevance | Initial Rep | Retained |")
            w("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for _, row in cr.iterrows():
                w(
                    f"| {row['group_id']} | {row['component_size']} | "
                    f"{row['feature']} | {row['priority_level']} | "
                    f"{row['priority_score']:.2f} | "
                    f"{row['target_relevance']:.4f} | "
                    f"{row['is_initial_representative']} | "
                    f"{row['is_retained_after_safety_check']} |"
                )
        else:
            w("No records.")
        w("")

        # 6. Target Relevance Scores
        w("## 6. Target Relevance Scores")
        w("")
        w("Source: `trackfs_target_relevance_scores.csv`")
        w("")
        rr = self.relevance_report_
        if not rr.empty:
            w("| Feature | Pearson | Spearman | LinearRel | MI | LinearRel(norm) |"
              " MI(norm) | Combined |")
            w("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for _, row in rr.iterrows():
                w(
                    f"| {row['feature']} | {row['pearson_abs']:.4f} | "
                    f"{row['spearman_abs']:.4f} | {row['linear_rel']:.4f} | "
                    f"{row['mutual_info']:.4f} | {row['linear_rel_norm']:.4f} | "
                    f"{row['mutual_info_norm']:.4f} | "
                    f"{row['combined_score']:.4f} |"
                )
        else:
            w("No records.")
        w("")

        # 7. Deleted Feature Audit
        w("## 7. Deleted Feature Audit")
        w("")
        w("Source: `trackfs_deleted_features_audit.csv`")
        w("")
        dr = self.drop_report_
        if not dr.empty:
            cols = ['deleted_feature', 'kept_representative', 'source_group',
                    'feature_feature_corr_abs', 'delete_stage', 'deleted_priority',
                    'representative_priority', 'residual_relevance',
                    'incremental_gain', 'delete_reason']
            available = [c for c in cols if c in dr.columns]
            w("| " + " | ".join(available) + " |")
            w("| " + " | ".join("---" for _ in available) + " |")
            for _, row in dr.iterrows():
                vals = []
                for c in available:
                    v = row[c]
                    if isinstance(v, float):
                        vals.append(f"{v:.4f}")
                    else:
                        vals.append(str(v))
                w("| " + " | ".join(vals) + " |")
        else:
            w("No records.")
        w("")

        # 8. Safety Gate Decisions
        w("## 8. Safety Gate Decisions")
        w("")
        w("Source: `trackfs_decision_report.csv`")
        w("")
        dcr = self.decision_report_
        if not dcr.empty:
            cols = ['feature', 'component_id', 'delete_stage', 'redundant_gate',
                    'target_relevance_gate', 'residual_gate',
                    'residual_relevance', 'incremental_gain_gate',
                    'incremental_gain_evaluated', 'deleted', 'reason']
            available = [c for c in cols if c in dcr.columns]
            w("| " + " | ".join(available) + " |")
            w("| " + " | ".join("---" for _ in available) + " |")
            for _, row in dcr.iterrows():
                vals = []
                for c in available:
                    v = row[c]
                    if isinstance(v, float):
                        vals.append(f"{v:.4f}")
                    elif isinstance(v, bool):
                        vals.append(str(v))
                    else:
                        vals.append(str(v))
                w("| " + " | ".join(vals) + " |")
        else:
            w("No records.")
        w("")

        # 9. Group-Level SHAP
        w("## 9. Group-Level SHAP")
        w("")
        w("Source: `trackfs_group_shap_scores.csv`")
        w("")
        if group_shap_df is not None and not group_shap_df.empty:
            w("| Group ID | Representative | Members | Scored | Missing |"
              " Group SHAP | Rank |")
            w("| --- | --- | --- | --- | --- | --- | --- |")
            for _, row in group_shap_df.iterrows():
                w(
                    f"| {row['group_id']} | {row['representative_feature']} | "
                    f"{row['members']} | {row['scored_members']} | "
                    f"{row['missing_members']} | "
                    f"{row['group_shap_importance']:.6f} | "
                    f"{row['group_shap_rank']} |"
                )
        else:
            w("No records.")
        w("")

        # 10. Notes
        w("## 10. Notes")
        w("")
        w(f"- **Correlation threshold**: {self.config.corr_threshold}")
        w(f"- **Delta relevance**: {self.config.delta_rel}")
        w(f"- **Epsilon residual**: {self.config.epsilon_residual}")
        w(f"- **Epsilon gain**: {self.config.epsilon_gain}")
        w(f"- **Representative strategy**: {self.config.representative_strategy}")
        w(f"- **Incremental gain enabled**: {self.config.evaluate_incremental_gain}")
        w(f"- **Priority table**: "
          f"{self.config.priority_table_path or 'built-in rules only'}")
        w(f"- **Selection performed on training split only**: "
          f"{'Yes' if self.selected_features_ else 'N/A'}")
        w("")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(lines))
        self.logger.info("TrackFS audit Markdown saved to %s", output_path)


# ---------------------------------------------------------------------------
# TrackFS Swap Filter classes (ablation experiments)
# ---------------------------------------------------------------------------

class SwapL1L2TrackFSFilter(SafeRedundancyFilter):
    """L1↔L2 互换的 TrackFS 消融实验 Filter。"""
    def __init__(self, config: Optional[TrackFSConfig] = None) -> None:
        super().__init__(config=config, priority_getter=swap_l1l2_priority_getter)


class SwapL1L3TrackFSFilter(SafeRedundancyFilter):
    """L1↔L3 互换的 TrackFS 消融实验 Filter。"""
    def __init__(self, config: Optional[TrackFSConfig] = None) -> None:
        super().__init__(config=config, priority_getter=swap_l1l3_priority_getter)


class SwapL1L4TrackFSFilter(SafeRedundancyFilter):
    """L1↔L4 互换的 TrackFS 消融实验 Filter。"""
    def __init__(self, config: Optional[TrackFSConfig] = None) -> None:
        super().__init__(config=config, priority_getter=swap_l1l4_priority_getter)


class SwapL1L5TrackFSFilter(SafeRedundancyFilter):
    """L1↔L5 互换的 TrackFS 消融实验 Filter。"""
    def __init__(self, config: Optional[TrackFSConfig] = None) -> None:
        super().__init__(config=config, priority_getter=swap_l1l5_priority_getter)
