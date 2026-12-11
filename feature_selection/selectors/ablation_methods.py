"""
ablation_methods.py
-------------------
消融实验特征选择器集合。

包含7种方法（对应消融实验①~⑦）：
  ① LassoSelector           - LassoCV 按系数绝对值 Top K
  ② MutualInfoSelector      - 互信息分数 Top K
  ③ NoPrioritySpearmanFilter - Spearman 去冗余（无物理层级，所有特征优先级相同）
     NoPriorityPearsonFilter  - Pearson 版本（供 CALB 系列使用）
  ④ SwapL1L4PriorityFilter  - L1↔L4 层级互换的 Pearson 去冗余
  ⑤ SwapL1L3PriorityFilter  - L1↔L3 层级互换的 Pearson 去冗余
  ⑥ SwapL1L2PriorityFilter  - L1↔L2 层级互换的 Pearson 去冗余
  ⑦ SwapL1L5PriorityFilter  - L1↔L5 层级互换的 Pearson 去冗余

阈值规范（基于 run.py 原始设定）：
  - Pearson 方法：threshold = 0.98
  - Spearman 方法：threshold = 0.95

所有类均继承自 filter_methods.py / wrapper_methods.py 的抽象基类，保持接口一致。
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

from feature_selection.selectors.filter_methods import CorrelationFilter
from feature_selection.selectors.wrapper_methods import BaseSelector


# =============================================================================
# ① LASSO Selector
# =============================================================================

class LassoSelector(BaseSelector):
    """
    基于 LassoCV 的特征选择器（消融实验①）。

    流程：
      1. 对训练集 X 进行 Z-Score 标准化（LASSO 对量纲敏感）。
      2. 使用 LassoCV(cv=5) 自动搜索最优 alpha。
      3. 按系数绝对值降序取 Top K 特征。

    兜底：若所有系数均为 0（极端情况），取绝对系数排序后的 Top K。
    """

    def __init__(self, top_k: int = 20, random_state: int = 42,
                 cv: int = 5, max_iter: int = 10000, **kwargs):
        super().__init__(top_k=top_k, random_state=random_state)
        self.cv = cv
        self.max_iter = max_iter

    def select(self, X: pd.DataFrame, y: pd.Series) -> Tuple[List[str], pd.DataFrame]:
        self.logger.info("应用 LASSO (LassoCV, cv=%d) 筛选...", self.cv)
        X_filled = self._validate_and_prepare(X)

        # Z-Score 标准化（仅用于 LASSO 拟合，不影响后续导出的 scaler）
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_filled)

        model = LassoCV(cv=self.cv, max_iter=self.max_iter,
                        random_state=self.random_state, n_jobs=-1)
        try:
            model.fit(X_scaled, y)
        except Exception as e:
            self.logger.error("LassoCV 拟合失败: %s", e)
            raise

        coef_abs = np.abs(model.coef_)
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': coef_abs
        })

        # 检查是否有非零系数
        n_nonzero = (coef_abs > 0).sum()
        if n_nonzero == 0:
            self.logger.warning(
                "LassoCV 所有系数均为 0（alpha=%.4f 过大），仍按绝对值排序取 Top %d。",
                model.alpha_, self.top_k
            )
        else:
            self.logger.info(
                "LassoCV alpha=%.6f，非零系数特征数: %d / %d",
                model.alpha_, n_nonzero, len(X.columns)
            )

        return self._finalize_selection(importance_df)


# =============================================================================
# ② Mutual Information Selector
# =============================================================================

class MutualInfoSelector(BaseSelector):
    """
    基于互信息（Mutual Information）的特征选择器（消融实验②）。

    流程：
      1. 对 NaN 填充 0（mutual_info_regression 不接受 NaN）。
      2. 计算每个特征与 y 的互信息分数。
      3. 按分数降序取 Top K 特征。
    """

    def __init__(self, top_k: int = 20, random_state: int = 42, **kwargs):
        super().__init__(top_k=top_k, random_state=random_state)

    def select(self, X: pd.DataFrame, y: pd.Series) -> Tuple[List[str], pd.DataFrame]:
        self.logger.info("应用 Mutual Information 筛选...")
        X_filled = self._validate_and_prepare(X)

        try:
            mi_scores = mutual_info_regression(
                X_filled, y, random_state=self.random_state
            )
        except Exception as e:
            self.logger.error("mutual_info_regression 失败: %s", e)
            raise

        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': mi_scores
        })

        self.logger.info(
            "MI 计算完成，最大分数=%.4f，最小分数=%.4f",
            mi_scores.max(), mi_scores.min()
        )
        return self._finalize_selection(importance_df)


# =============================================================================
# ③ 无先验相关性过滤（No-Priority Correlation Filter）
# =============================================================================

class NoPrioritySpearmanFilter(CorrelationFilter):
    """
    无物理先验的 Spearman 相关性去冗余（消融实验③，默认方法）。

    所有特征赋予相同的物理优先级（Level 5），
    仅依赖与目标 y 的相关性作为 tie-breaker。
    用于除 CALB 系列外的所有数据集。
    """

    CORR_METHOD = 'spearman'

    def _get_priority(self, feature_name: str) -> int:
        """所有特征返回相同优先级 5，退化为纯数据驱动筛选。"""
        return 5


class NoPriorityPearsonFilter(CorrelationFilter):
    """
    无物理先验的 Pearson 相关性去冗余（消融实验③，CALB 系列专用）。

    与 NoPrioritySpearmanFilter 相同逻辑，但相关性方法改为 Pearson，
    以与原 run.py 中 CALB 数据集的处理保持一致。
    """

    CORR_METHOD = 'pearson'

    def _get_priority(self, feature_name: str) -> int:
        """所有特征返回相同优先级 5。"""
        return 5


def get_nopriority_filter(dataset_id: str) -> CorrelationFilter:
    """
    根据 dataset_id 动态选择 NoPriority 过滤器：
    - CALB 系列（含 CALB1/CALB2）→ Pearson（threshold=0.98）
    - 其他数据集 → Spearman（threshold=0.95）
    """
    if 'CALB' in dataset_id.upper():
        return NoPriorityPearsonFilter(mode=0, threshold=0.98)
    return NoPrioritySpearmanFilter(mode=0, threshold=0.95)


# =============================================================================
# ④ L1↔L4 层级调换 Priority Filter
# =============================================================================

class SwapL1L4PriorityFilter(CorrelationFilter):
    """
    L1↔L4 层级调换的 Pearson 相关性去冗余（消融实验④）。

    调换规则：
      - 原 Level 1 核心机理特征（ICP, DVP, Internal_Resistance 等）→ 降为 Level 4
      - 原 Level 4 结果特征（Discharge_Capacity, Charge_Capacity 等）→ 升为 Level 1
      - Level 2、Level 3 保持不变

    物理解释：测试去除电化学核心机理先验（改用容量特征作为最优先保留对象）
    对筛选结果的影响。
    """

    CORR_METHOD = 'pearson'

    def _get_priority(self, feature_name: str) -> int:
        f_lower = feature_name.lower()

        # Level 2 形态特征（保持不变，优先匹配避免误判）
        l2_keywords = [
            'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
            't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
            'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
            'tevi_', 'tevd_'
        ]
        if any(x in f_lower for x in l2_keywords):
            return 2

        # 原 L4 结果特征 → 升级为 Level 1（最高优先级）
        l4_keywords = [
            'discharge_capacity', 'charge_capacity',
            'discharge_energy', 'charge_energy'
        ]
        if any(x in f_lower for x in l4_keywords):
            return 1  # 原为 4，调换后升为 1

        # 原 L1 核心机理特征 → 降级为 Level 4
        l1_keywords = [
            'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
            'icp', 'dvp', 'icv', 'dvv',
            'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
            'ambient_temperature'
        ]
        if any(x in f_lower for x in l1_keywords):
            return 4  # 原为 1，调换后降为 4

        # Level 3 统计特征（保持不变）
        l3_keywords = ['skew_', 'kurtosis_', 'var_', 'median_']
        if any(x in f_lower for x in l3_keywords):
            return 3

        # 兜底最低优先级
        return 5


# =============================================================================
# ⑤ L1↔L3 层级调换 Priority Filter
# =============================================================================

class SwapL1L3PriorityFilter(CorrelationFilter):
    """
    L1↔L3 层级调换的 Pearson 相关性去冗余（消融实验⑤）。

    调换规则：
      - 原 Level 1 核心机理特征（ICP, DVP, Internal_Resistance 等）→ 降为 Level 3
      - 原 Level 3 统计特征（Skewness, Variance, Median 等）→ 升为 Level 1
      - Level 2、Level 4 保持不变

    物理解释：测试将统计衍生特征置于最高优先级（替代电化学机理特征）
    对筛选结果的影响。
    """

    CORR_METHOD = 'pearson'

    def _get_priority(self, feature_name: str) -> int:
        f_lower = feature_name.lower()

        # Level 2 形态特征（保持不变，优先匹配）
        l2_keywords = [
            'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
            't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
            'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
            'tevi_', 'tevd_'
        ]
        if any(x in f_lower for x in l2_keywords):
            return 2

        # 原 L3 统计特征 → 升级为 Level 1（最高优先级）
        l3_keywords = ['skew_', 'kurtosis_', 'var_', 'median_']
        if any(x in f_lower for x in l3_keywords):
            return 1  # 原为 3，调换后升为 1

        # 原 L1 核心机理特征 → 降级为 Level 3
        l1_keywords = [
            'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
            'icp', 'dvp', 'icv', 'dvv',
            'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
            'ambient_temperature'
        ]
        if any(x in f_lower for x in l1_keywords):
            return 3  # 原为 1，调换后降为 3

        # Level 4 结果特征（保持不变）
        l4_keywords = [
            'discharge_capacity', 'charge_capacity',
            'discharge_energy', 'charge_energy'
        ]
        if any(x in f_lower for x in l4_keywords):
            return 4

        # 兜底最低优先级
        return 5


# =============================================================================
# ⑥ L1↔L2 层级调换 Priority Filter
# =============================================================================

class SwapL1L2PriorityFilter(CorrelationFilter):
    """
    L1↔L2 层级调换的 Pearson 相关性去冗余（消融实验⑥）。

    调换规则：
      - 原 Level 1 核心机理特征（ICP, DVP, Internal_Resistance 等）→ 降为 Level 2
      - 原 Level 2 形态特征（ICP_Area, DVP_Area, ICP_FWHM 等）→ 升为 Level 1
      - Level 3、Level 4 保持不变

    物理解释：测试将曲线形态特征（半高宽、峰面积）置于最高优先级
    （替代峰位/峰高等核心机理特征）对筛选结果的影响。
    """

    CORR_METHOD = 'pearson'

    def _get_priority(self, feature_name: str) -> int:
        f_lower = feature_name.lower()

        # 原 L2 形态特征 → 升级为 Level 1（最高优先级）
        l2_keywords = [
            'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
            't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
            'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
            'tevi_', 'tevd_'
        ]
        if any(x in f_lower for x in l2_keywords):
            return 1  # 原为 2，调换后升为 1

        # 原 L1 核心机理特征 → 降级为 Level 2
        l1_keywords = [
            'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
            'icp', 'dvp', 'icv', 'dvv',
            'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
            'ambient_temperature'
        ]
        if any(x in f_lower for x in l1_keywords):
            return 2  # 原为 1，调换后降为 2

        # Level 3 统计特征（保持不变）
        l3_keywords = ['skew_', 'kurtosis_', 'var_', 'median_']
        if any(x in f_lower for x in l3_keywords):
            return 3

        # Level 4 结果特征（保持不变）
        l4_keywords = [
            'discharge_capacity', 'charge_capacity',
            'discharge_energy', 'charge_energy'
        ]
        if any(x in f_lower for x in l4_keywords):
            return 4

        # 兜底最低优先级
        return 5


# =============================================================================
# ⑦ L1↔L5 层级调换 Priority Filter
# =============================================================================

class SwapL1L5PriorityFilter(CorrelationFilter):
    """
    L1↔L5 层级调换的 Pearson 相关性去冗余（消融实验⑦）。

    调换规则：
      - 原 Level 1 核心机理特征（ICP, DVP, Internal_Resistance 等）→ 降为 Level 5（最低）
      - 原 Level 5 兜底特征（不匹配任何已知关键词的特征）→ 升为 Level 1（最高）
      - Level 2、Level 3、Level 4 保持不变

    物理解释：测试将未被物理规则显式标记的「其他特征」置于最高优先级
    （即完全反转核心机理先验）对筛选结果的影响。
    """

    CORR_METHOD = 'pearson'

    def _get_priority(self, feature_name: str) -> int:
        f_lower = feature_name.lower()

        # Level 2 形态特征（保持不变，优先匹配避免 L1 误判）
        l2_keywords = [
            'icp_area', 'dvp_area', 'icp_fwhm', 'centroid_voltage',
            't_rise_discharge', 'dtp', 'heatrate', 'ichv', 'idv', 'v_rest_end',
            'uvp_time', 'lvp_time', 'charge_slope_', 'discharge_slope_',
            'tevi_', 'tevd_'
        ]
        if any(x in f_lower for x in l2_keywords):
            return 2

        # 原 L1 核心机理特征 → 降级为 Level 5（最低优先级）
        l1_keywords = [
            'icpl_v', 'dvpl_v', 'icvl_v', 'dvvl_v',
            'icp', 'dvp', 'icv', 'dvv',
            'internal_resistance', 'cv_current_tau', 'rcv', 'coulombic_efficiency',
            'ambient_temperature'
        ]
        if any(x in f_lower for x in l1_keywords):
            return 5  # 原为 1，调换后降为 5

        # Level 3 统计特征（保持不变）
        l3_keywords = ['skew_', 'kurtosis_', 'var_', 'median_']
        if any(x in f_lower for x in l3_keywords):
            return 3

        # Level 4 结果特征（保持不变）
        l4_keywords = [
            'discharge_capacity', 'charge_capacity',
            'discharge_energy', 'charge_energy'
        ]
        if any(x in f_lower for x in l4_keywords):
            return 4

        # 原 Level 5 兜底特征 → 升级为 Level 1（最高优先级）
        return 1
