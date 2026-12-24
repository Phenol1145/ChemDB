<div align="center">

# ChemDB

**整理与清洗化合物性质数据的开源工具链：从多个文献数据集到一张可追溯、可建模的表**

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)](#roadmap)

[快速上手](#快速上手) · [功能](#功能) · [数据源](#数据源) · [架构](#架构) · [文档](#文档) · [Roadmap](#roadmap)

</div>

---

## ChemDB 是什么？

文献里的化合物性质数据（离子电导率、活化能等）分散在不同数据集中，格式各不相同：
`<1E-10` 这样的删失值、`Li0.022 La0.117 Ti0.208 O0.626` 这样带空格的化学式、°C 和 K 混用、
同一材料在不同数据集里重复出现且数值相差几个数量级……

ChemDB 把这些数据**统一到同一个长表规范**，按明确的规则清洗，并保留完整来源：

| | 直接拼接原始表 | ChemDB |
|---|---|---|
| 化学式 | 原样字符串，`Li7.0Bi1.0O6.0` ≠ `Li7BiO6` | 解析 + 尺度无关 `formula_key` |
| 单位 / 温度 | 混用 | 统一为 S/cm、eV、K |
| `<1E-10` | 解析失败或被当成普通数值 | 保留界限值并标记 `censored_upper` |
| 坏数据 | 静默丢失或混进训练集 | 写入 `rejects.csv`，附原因 |
| 跨数据集重复 | 重复计数 | `consensus.csv` 合并，并标出冲突 |
| 可复现 | 依赖手工下载 | 上游文件固定到 commit + sha256 校验 |

第一批数据为**锂固体电解质的实验离子电导率**（OBELiX + Liverpool Ionics Dataset）。规范本身不限于电解质，新增性质或数据源只需登记，见[文档](#文档)。

## 快速上手

```bash
git clone https://github.com/Phenol1145/ChemDB.git
cd ChemDB
python -m pip install -e ".[dev]"

chemdb sources                 # 查看内置数据源
chemdb build                   # 下载（校验 sha256）→ 清洗 → 合并 → 写入 data/processed/
```

输出：

```
data/processed/
├── measurements.csv   # 清洗后的逐条测量（含 flags）
├── rejects.csv        # 被拒绝的行及原因
├── consensus.csv      # 跨来源共识值与冲突标记
├── report.md          # 质控报告
└── build_info.json    # 版本、源文件 URL / sha256、许可证、引用
```

清洗你自己的表格（无需写代码）：

```bash
chemdb ingest my_table.csv --mapping my_mapping.json --name mylab
```

在 Python 中使用：

```python
import pandas as pd
from chemdb import parse_formula

m = pd.read_csv("data/processed/measurements.csv")
rt = m[(m.property == "ionic_conductivity") & m.is_room_temperature
       & ~m.flags.fillna("").str.contains("censored") & (m.phase_state == "crystalline")]

parse_formula("Li1.3Al0.3Ti1.7(PO4)3").key   # 尺度无关的身份键
```

## 功能

- **严格的化学式解析器**（无依赖）：支持嵌套括号、加合物 `0.75Li2S*0.25P2S5`、下标数字、空白；遇到未知元素直接拒绝，不做猜测。
- **数值解析**：`<1E-10`、`1.2×10^-4`、`3.4 ± 0.2`、Unicode 负号等。
- **单位换算**：电导率（S/cm、mS/cm、S/m…）、能量（eV、meV、kJ/mol、kcal/mol）、温度（K、°C、°F）。
- **规则化清洗**：10 类硬规则拒绝，11 种软标记，详见 [cleaning-rules.md](docs/cleaning-rules.md)。
- **跨来源共识**：按 `formula_key × property × 温度桶` 聚合（玻璃态单独成组），在对数空间取中位数，跨度大于 1 个数量级的组标记为 `conflict`。同时统计 `n_dois`，避免把不同数据集收录的同一篇文献算作两次独立测量。
- **物相标记**：区分 `crystalline` / `amorphous`，避免玻璃态电解质混入晶体结构数据集。
- **可复现**：上游 URL 固定到 commit，下载后校验 sha256；CI 定期检测上游文件是否变化。

## 数据源

| 名称 | 内容 | 许可证 | 引用 |
|---|---|---|---|
| `obelix` | 599 个锂固体电解质的室温电导率、空间群、晶格参数，约 320 个附 CIF | CC BY 4.0 | Therrien et al., *Digital Discovery* 2026, [10.1039/d5dd00441a](https://doi.org/10.1039/d5dd00441a) |
| `liion` | 约 820 条交流阻抗电导率，5–873 °C，200+ 篇文献 | 未声明（仅本地构建，不入库） | Hargreaves et al., *npj Comput. Mater.* 2023, [10.1038/s41524-022-00951-z](https://doi.org/10.1038/s41524-022-00951-z) |

> [!IMPORTANT]
> 本仓库只包含**代码**（MIT）。原始数据和构建产物默认不提交到 git（见 `.gitignore`），使用数据时请遵守各上游许可证并引用原始文献。
> OBELiX 公开的 CIF 文件对原子坐标加了随机噪声，`structure_ref` 不能当作精修坐标使用。

## 架构

```
             ┌─────────────── sources/ ───────────────┐
 upstream →  │ obelix.py   liion.py   generic.py (CSV) │  fetch：固定 URL + sha256
             └──────────────────┬──────────────────────┘
                                │ staged table（STAGED_COLUMNS）
                                ▼
             clean.standardize ── formula.py  values.py  units.py
                │                         │
                ▼                         ▼
        measurements.csv              rejects.csv
                │
                ▼
     consensus.build_consensus ──► consensus.csv
                │
                ▼
        report.render_report ──► report.md + build_info.json
```

技术栈：Python ≥ 3.10 · pandas · pytest · ruff · GitHub Actions

## 设计原则

| 原则 | 体现 |
|---|---|
| 不静默丢数据 | 每一行要么被接收，要么进入 `rejects.csv` 并附原因 |
| 宁可拒绝，不要猜 | 化学式、单位、温度无法确定时直接拒绝 |
| 来源可追溯 | 每条记录保留 `source`、`source_record_id`、`doi`、`formula_raw` |
| 冲突要暴露 | 共识表保留最小值、最大值、跨度和全部 DOI，不只给一个平均数 |
| 尊重许可证 | 只在本地构建，未明确开放许可的数据不入库 |
| 可复现 | 上游固定 commit + sha256；`build_info.json` 记录完整构建信息 |

## 开发

```bash
python -m pip install -e ".[dev]"
pytest -m "not network"     # 离线单元测试
pytest -m network           # 校验上游下载与 sha256
ruff check src tests
```

## 文档

| 文档 | 内容 |
|---|---|
| [docs/schema.md](docs/schema.md) | 化合物性质长表输出文件与字段定义、支持的性质 |
| [docs/cleaning-rules.md](docs/cleaning-rules.md) | 性质测量硬规则、软标记、化学式规范化、共识与冲突 |
| [docs/adding-a-source.md](docs/adding-a-source.md) | 用 JSON 映射清洗自有 CSV；注册新数据源 |
| [docs/crystal-sources.md](docs/crystal-sources.md) | 千万级无机晶体与实验无序结构（Tier 1–3）数据源全景及许可证审计 |
| [docs/crystal-structure-schema.md](docs/crystal-structure-schema.md) | 晶体结构层规范：有序/统计无序统一占据表（Parquet）与零拷贝 CSR 归档 |
| [docs/crystal-cleaning-pipeline.md](docs/crystal-cleaning-pipeline.md) | 跨库晶体硬校验、`MP2020` 化学势校准、两阶段 3D 拓扑去重与防泄漏切分 |

## Roadmap

- ✅ 统一长表规范、化学式和数值解析、单位换算
- ✅ OBELiX、Liverpool Ionics 接入；跨来源共识与冲突检测
- ✅ `chemdb ingest`：用 JSON 映射清洗自有 CSV
- ✅ 结构层规范设计：千万级多源 DFT + 实验分数占据 CIF 数据源审计、Parquet/CSR 统一占据表与跨库校准去重规程（见 [crystal-sources.md](docs/crystal-sources.md)、[crystal-structure-schema.md](docs/crystal-structure-schema.md)、[crystal-cleaning-pipeline.md](docs/crystal-cleaning-pipeline.md)）
- 🚧 `v0.2.0` 晶体与无序结构层施工（见施工树 Epic [#1](https://github.com/Phenol1145/ChemDB/issues/1) · [Milestone v0.2.0](https://github.com/Phenol1145/ChemDB/milestone/1)）：`chemdb crystal build / ingest-cif` 一键清洗校准工具链 + `CC-BY-4.0 / CC0` 预清洗开放晶体主库发布包（`structures.parquet` & `export_csr_v4.pt`）
- 🚧 Laskowski 2023（EES）SI 数据接入
- 🚧 DDSE / DigBat、PEDatamine（聚合物电解质）
- 🚧 Na⁺ / Mg²⁺ 等多价离子体系；活化能、电化学窗口等性质

已知限制：`formula_key` 按原子分数保留 4 位小数，极接近的掺杂组成可能被合并；温度桶对室温以外的测量按 1 K 取整。

## License

代码采用 [MIT](LICENSE) 许可。数据遵循各上游许可证，见 [数据源](#数据源)。
