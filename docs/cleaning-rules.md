# 清洗规则（Cleaning Rules）

原则：**不静默丢弃任何一行**。每条输入要么进入 `measurements.csv`（可带软标记），要么进入 `rejects.csv`（带原因）。

## 硬规则 → `rejects.csv`

| `reason` | 触发条件 |
|---|---|
| `unknown_property` | 性质名未在 `PROPERTIES` 中登记 |
| `formula_parse_error` | 主化学式和备用化学式都无法解析（未知元素、括号不配对、空值等） |
| `missing_value` | 数值为空 |
| `unparseable_value` | 数值无法解析（如 `n.d.`、`abc`） |
| `unknown_unit` | 单位无法换算 |
| `nonpositive_value` | 对数尺度性质的值 ≤ 0 |
| `value_out_of_range` | 超出该性质的物理合理范围（电导率 1e-20–10 S/cm） |
| `unparseable_temperature` | 温度无法解析 |
| `temperature_out_of_range` | 换算后温度 ≤ 0 K 或 > 2500 K |
| `exact_duplicate` | 同一来源内 `(formula_key, property, T, value, censor, doi)` 完全相同；`detail` 记录保留的那一条 |

## 软标记 → `measurements.csv` 的 `flags`

| 标记 | 含义 | 建模建议 |
|---|---|---|
| `censored_upper` / `censored_lower` | 原值为 `<x` / `>x`，`value` 存储界限值 | 回归时剔除或按删失数据处理 |
| `approximate` | 原值带 `~` | 可保留 |
| `temperature_assumed_rt` | 来源只写了 “RT” 或未给温度，按 298.15 K 处理 | 室温子集可用，温度依赖拟合慎用 |
| `formula_whitespace_fixed` | 化学式内部有空格，已去除 | 无需处理 |
| `formula_quotes_stripped` | 化学式外层带有 CSV 导出残留的引号，已去除 | 无需处理 |
| `formula_from_alt_column` | 主化学式列无法解析，使用备用列（如 OBELiX 的 `True Composition`） | 建议人工抽查 |
| `missing_doi` | 无可用 DOI | 无法回溯，慎用 |
| `mobile_ion_absent` | 声明的传导离子不在化学式中 | 很可能是录入错误 |
| `invalid_space_group_number` | 空间群编号不在 1–230 | 编号已置空 |
| `source_id_collision` | 来源内行号重复，`record_id` 已加后缀 | 无需处理 |

## 化学式规范化

* 支持 `()`/`[]`/`{}` 嵌套、`·`/`*` 加合物与前置系数（`0.75Li2S*0.25P2S5`）、下标数字、任意空白。
* 玻璃/复合物的配比写法（`(Li2O)50 (Al2O3)2 (P2O5)48`、`(Li2S)0.75 (P2S5)0.25`）按每个化学式单元直接求和。由于 `formula_key` 与整体缩放无关，mol% 和摩尔分数两种写法会得到同一个 key。
* `formula_key` 基于原子分数（保留 4 位小数），对整体缩放不敏感，用于跨来源去重与合并。
* 未知元素符号直接拒绝，**不做猜测性纠错**（例如不会把 `CO` 改成 `Co`）。

## 物相标记

`phase_state` 依次取自：来源给定的提示 → 家族名含 `glass`/`amorphous` 时记为 `amorphous` → 有空间群时记为 `crystalline` → 其余为 `unknown`。
构建晶体结构数据集（如晶体生成模型的训练集）时，请先过滤 `phase_state == "crystalline"`。

## 共识与冲突

* 同一 `formula_key × property × 温度桶 × 是否玻璃态` 合并为一组；室温（15–35 °C）统一为 `RT` 桶。玻璃态与同组成晶体（如 75Li₂S·25P₂S₅ 与 Li₃PS₄）不会合并。
* 有未删失值时，删失值不参与中位数计算。
* `n_sources` 统计数据集个数，`n_dois` 统计不同原始文献数。整理类数据集常互相收录（OBELiX 就包含 Liverpool 和 Laskowski 的条目），判断是否有独立证据请看 `n_dois`。
* 跨度 > `--conflict-threshold`（默认 1.0 个数量级）时标记 `conflict`。文献电导率受致密度、晶界和测试方法影响，冲突组应回到 `record_ids` / `dois` 人工判断。
