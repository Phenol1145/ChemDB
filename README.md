<div align="center">

# ChemDB

**整理、清洗与校准化合物性质及百万级三维/无序晶体结构的开源工具链与开放主库**

[![Release: v0.2.0](https://img.shields.io/badge/release-v0.2.0-2ea44f.svg)](https://github.com/Phenol1145/ChemDB/releases/tag/v0.2.0)
[![Tests](https://img.shields.io/badge/offline_tests-144_passed-2ea44f.svg)](tests/)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

[快速上手](#快速上手) · [v0.2.0 预清洗开放晶体主库](#v020-预清洗开放晶体主库) · [功能](#功能) · [数据源](#数据源) · [架构](#架构) · [文档](#文档) · [Roadmap](#roadmap)

</div>

---

## ChemDB 是什么？

材料与化学数据库跨越**化合物宏观实验性质**（如固体电解质离子电导率 `<1E-10 S/cm`、`°C/K` 混用、多文献量级冲突）与**三维周期性/统计无序晶体结构**（`PBE / PBE+U / PBEsol / OptB88vdW` 泛函零点漂移、非本征超胞、共位分数占据 `_atom_site_occupancy < 1.0`、跨库同质多晶重复）两大模态。

ChemDB 严格按**行守恒律（`accepted + rejected == raw`）**将多源异构数据统一为强类型规范表与零拷贝训练张量，保留完整溯源并显式暴露冲突：

| 维度 | 直接拼接原始数据集 | ChemDB `v0.2.0` |
|---|---|---|
| **行守恒与坏数据** | 解析异常静默丢弃或混入训练集 | `accepted + rejected == raw` 严格守恒，逐条写入 `rejects.csv` / `structure_rejects.csv` 附确定性 `reject_code` |
| **化学式与微量掺杂** | 原样字符串，`Li7.0Bi1.0O6.0` ≠ `Li7BiO6` | 无依赖严格解析器 + 尺度无关 `formula_key`（4 位）与 `formula_key_6dp`（6 位，保留 $10^{-4}$ 掺杂梯度） |
| **有序 + 分数占据无序晶体** | 丢弃 `_atom_site_occupancy < 1` 或破坏空间群 | `119` 维化学+结构空位（$z=0$）单纯形 $\Delta^{118}$ + 占据感知 `spglib` 978 对称原胞投影与子群自动降阶 |
| **跨库 DFT 能量不可比** | 不同赝势/`+U` 混算导致虚假凸包距离 | 基于跨库共享多晶型锚点的 `MP2020` Huber 鲁棒化学势与 8 过渡金属 `+U` 校准 + `118` 元素单质零点闭合凸包 |
| **跨数据集重复与冲突** | 同相重复计数，S.U.N. 测试集数据泄漏 | 两阶段 3D VCA 拓扑去重（`ck_<16-hex>`）、`structure_consensus.parquet` 冲突暴露、双轨零泄漏 S.U.N. 切分 |
| **大模型加载吞吐** | 数百万 CIF/JSON 多进程解析耗时数十分钟 | 零拷贝 `mmap` 18 张量归档 `export_csr_v4.pt`（`134 万` 晶体冷启动实测 **`< 8 ms`**） |

---

## 快速上手

### 1. 安装

```bash
git clone https://github.com/Phenol1145/ChemDB.git
cd ChemDB
python -m pip install -e ".[crystal,dev]"
```

### 2. 直接加载 `v0.2.0` 预清洗开放晶体主库（推荐，30 秒开箱即用）

从 [GitHub Release `v0.2.0`](https://github.com/Phenol1145/ChemDB/releases/tag/v0.2.0) 下载预清洗资产并校验 `SHA256SUMS.txt`：

```bash
gh release download v0.2.0 --repo Phenol1145/ChemDB -D data/open_master_v0.2.0
(cd data/open_master_v0.2.0 && shasum -a 256 -c SHA256SUMS.txt)
```

在 PyTorch / PyArrow 中零拷贝加载（冷启动 `< 10 ms`）：

```python
import pyarrow.parquet as pq
import torch

# 1. 零拷贝 mmap 加载 1.34M (或 1.18M 去重唯一晶相) CSR v4 张量包
csr = torch.load("data/open_master_v0.2.0/export_csr_v4_dedup.pt", mmap=True, weights_only=True)
print(csr["sg_number"].shape, csr["gram_6"].shape, csr["site_ptr"].shape)

# 2. 按列投影读取 47 列强类型统一占据表（split_id: 0=train, 1=val, 2=id_test, 3=ood_chemsys_test）
tbl = pq.read_table(
    "data/open_master_v0.2.0/structures.parquet",
    columns=["record_id", "source", "formula", "sg_number", "structure_key",
             "e_form_mp2020_cal_eV_per_atom", "e_above_hull_mp2020_eV_per_atom", "split_id"],
)
```

### 3. 一键重跑开放晶体主库或合流本地私有 / 受限 CIF（如 `OQMD` / `AFLOW` / `ICSD`）

```bash
# 查看全部 11 个已登记晶体数据源及其许可证重分发属性
chemdb crystal sources

# 从上游拉取（校验固定 SHA-256）→ 五阶段清洗校准去重 → 导出 Parquet 与 CSR v4
chemdb crystal build --out-dir data/processed/crystal_master --export-csr --public-release --workers 8

# 将本地受限或课题组私有 CIF/POSCAR/归档包按同一套 MP2020 校准参数无损合流至开放主库（纯本地，不外发）
chemdb ingest-cif /path/to/local_cifs_or_zip \
  --name mylab_xrd \
  --allow-local-unlicensed \
  --merge-master data/open_master_v0.2.0 \
  --out-dir data/processed/merged_local_master \
  --export-csr
```

### 4. 清洗化合物宏观性质长表（固体电解质离子电导率）

```bash
chemdb sources                 # 查看内置性质数据源（obelix, liion）
chemdb build                   # 下载（校验 sha256）→ 清洗 → 共识合并 → 写入 data/processed/
chemdb ingest my_table.csv --mapping my_mapping.json --name mylab
```

---

## `v0.2.0` 预清洗开放晶体主库

[Release `v0.2.0` (`ChemDB-Crystal-Open-Master-v0.2.0`)](https://github.com/Phenol1145/ChemDB/releases/tag/v0.2.0) 汇总了全部 7 个明确允许开放重分发（`redistributable=True`）的数据源，实测质控报告存档于 [docs/releases/v0.2.0/report.md](docs/releases/v0.2.0/report.md)（构建清单与校验和见 [build_info.json](docs/releases/v0.2.0/build_info.json) · [SHA256SUMS.txt](docs/releases/v0.2.0/SHA256SUMS.txt)）：

- **原始扫描记录总数**：`1,475,425` 条
- **Stage 1–2 接收规范化原胞**：`1,449,952` 条（含替代固溶体无序记录 `243` 条、结构空位无序记录 `116` 条）
- **Stage 1 确定性硬规则拒绝**：`25,473` 条（**行守恒校验 `1,449,952 + 25,473 == 1,475,425`：`True`**）
- **Stage 4 唯一 3D 多晶型等价类（`structure_consensus.parquet`）**：`1,284,726` 个（显式标出跨源能量跨度 $>50\;\text{meV/atom}$ 或体积跨度 $>6\%$ 冲突组 `41,627` 个）
- **零拷贝 CSR v4 张量包**：
  - `export_csr_v4.pt`（`723 MB`）：`1,341,543` 个晶胞（`21,173,723` 个原胞晶位，`21,175,464` 条非零占据项，`mmap` 冷启动 **`7.79 ms`**）
  - `export_csr_v4_dedup.pt`（`655 MB`）：`1,182,494` 个按多晶型 `1-per-structure_key` 规范去重晶胞（`19,228,927` 个原胞晶位，`mmap` 冷启动 **`4.34 ms`**）
- **双轨零泄漏 S.U.N. 切分**：`train = 1,280,439` · `val = 71,738` · `id_test = 70,963` · `ood_chemsys_test = 26,812`（跨切分 `structure_key` 交集为 `0`，`ood_chemsys_test` 化学体系交集为 `0`）

| 数据源 | 层级 | 原始记录数 | 接收原胞数 | 拒绝数 | 接收率 | 许可证 |
|---|---|---:|---:|---:|---:|---|
| `gnome` | `tier1_equilibrium` | 554,054 | 553,960 | 94 | 99.98% | `CC-BY-4.0` |
| `alexandria` | `tier1_equilibrium` | 400,000 | 378,205 | 21,795 | 94.55% | `CC-BY-4.0` |
| `wbm` | `tier1_equilibrium` | 256,963 | 256,280 | 683 | 99.73% | `Academic-Open (Matbench-Discovery)` |
| `mp2020` | `tier1_equilibrium` | 154,718 | 152,998 | 1,720 | 98.89% | `CC-BY-4.0` |
| `jarvis_dft` | `tier1_equilibrium` | 75,993 | 75,011 | 982 | 98.71% | `CC0-1.0` |
| `mc3d` | `tier1_equilibrium` | 33,142 | 33,107 | 35 | 99.89% | `CC-BY-4.0` |
| `cod` | `tier2_exp_disordered` | 555 | 391 | 164 | 70.45% | `CC0-1.0` |

---

## 功能

- **晶体与分数占据无序 CIF/POSCAR/OPTIMADE 统一几何引擎**：
  - 周期边界 $d_{\text{PBC}} \le 10^{-4}\;\text{\AA}$ 共位分裂原子合并 + 4 位小数特殊位置轨道聚拢 + 实物过满拦截（$>1.005$）与结构空位显式补齐（$z=0$）；
  - 9 类固定优先级硬拒绝码（`unverified_license`、`unparseable_structure`、`non_spd_lattice`、`occupancy_overfull`、`interatomic_collision`、`density_out_of_bounds`、`dft_unconverged_or_outlier`、`organic_molecular_crystal`、`exact_upstream_duplicate`）；
  - 占据感知 `spglib` 标准原胞约化、点群 Reynolds $\text{SPD}(3)$ 度规投影（`gram_6`）与 $\mathbb{T}^3$ Wyckoff 稳定子子空间坐标理想化。
- **跨库热力学统一与两阶段百万级 3D VCA 拓扑去重**：
  - `Stage 4a` 双精度 `symprec` 并查集微桶预划分 + `Stage 4b` 48 轴符号置换匈牙利匹配与缓存 Niggli 不变量 + 119 维 VCA 晶位占据 $L_1 \le 0.05$ 判定，赋确定性多晶型键 `ck_<16-hex>`；
  - `Stage 3` 基于共享 `structure_key` 锚点的稀疏 `lsqr` 预热 FP64 Huber 回归校准（[calibration_params_v0.2.json](docs/releases/v0.2.0/calibration_params_v0.2.json)）与 `118` 元素显式单质零点闭合单纯形凸包（百万晶体实测 `< 3 s`）；
  - `Stage 5` 防淹没轨迹隔离（`trajectories/` 独立分区）+ 双轨零泄漏 S.U.N. 切分审计 + `--public-release` 自动化许可证门禁。
- **化合物宏观性质清洗管线**：
  - 无依赖严格化学式解析（支持嵌套括号与加合物 `0.75Li2S*0.25P2S5`）、删失值 `<1E-10` 保留、电导率/能量/温度单位统一、`crystalline / amorphous` 物相区分与对数中位数跨源冲突暴露。

---

## 数据源

### 1. 晶体与无序结构层（`chemdb crystal`）

| 名称 | 内容 | 重分发门禁 | 引用 |
|---|---|---|---|
| `mp2020` | Materials Project MP2020 `ComputedStructureEntries`（全局热力学参考零点） | `redistributable=True` (`CC-BY-4.0`) | Jain et al., *APL Mater.* 2013, [10.1063/1.4812323](https://doi.org/10.1063/1.4812323) |
| `alexandria` | Bochum ICAMS Alexandria `PBE / PBEsol / SCAN` 无机晶库（可配置扩展至全量 45 分片） | `redistributable=True` (`CC-BY-4.0`) | Schmidt et al., *Adv. Mater.* 2023, [10.1002/adma.202210788](https://doi.org/10.1002/adma.202210788) |
| `gnome` | Google DeepMind GNoME 公开稳定无机晶体全集（`55.4` 万 CIF + 热力学摘要） | `redistributable=True` (`CC-BY-4.0`) | Merchant et al., *Nature* 2023, [10.1038/s41586-023-06735-9](https://doi.org/10.1038/s41586-023-06735-9) |
| `wbm` | Wang–Botti–Marques `step 1..5` 元素替换晶体集（`25.7` 万条） | `redistributable=True` (`Academic-Open`) | Wang et al., *npj Comput. Mater.* 2021, [10.1038/s41524-020-00481-6](https://doi.org/10.1038/s41524-020-00481-6) |
| `jarvis_dft` | NIST JARVIS-DFT 3D（`OptB88vdW` 色散修正结构与 `TBmBJ` 带隙，`7.6` 万条） | `redistributable=True` (`CC0-1.0`) | Choudhary et al., *npj Comput. Mater.* 2020, [10.1038/s41524-020-00440-1](https://doi.org/10.1038/s41524-020-00440-1) |
| `mc3d` | Materials Cloud 3D（Quantum ESPRESSO SSSP `PBEsol` 精修，`3.3` 万条） | `redistributable=True` (`CC-BY-4.0`) | Huber et al., *Materials Cloud* 2022, [10.24435/materialscloud:rw-t0](https://doi.org/10.24435/materialscloud:rw-t0) |
| `cod` | Crystallography Open Database 实验衍射无机与分数占据无序子集（商图同调滤除 0D 有机分子晶） | `redistributable=True` (`CC0-1.0`) | Gražulis et al., *NAR* 2012, [10.1093/nar/gkr900](https://doi.org/10.1093/nar/gkr900) |
| `oqmd` / `aflow` / `icsd_local` / `pcd_local` | 受限或需机构授权数据库本地无损清洗合流适配器（`--public-release` 自动硬拦截） | `redistributable=False`（仅本地合流） | 详见 [docs/crystal-sources.md](docs/crystal-sources.md) |

### 2. 化合物宏观性质层（`chemdb build`）

| 名称 | 内容 | 许可证 | 引用 |
|---|---|---|---|
| `obelix` | 599 个锂固体电解质的室温电导率、空间群、晶格参数 | `CC-BY-4.0` | Therrien et al., *Digital Discovery* 2026, [10.1039/d5dd00441a](https://doi.org/10.1039/d5dd00441a) |
| `liion` | 约 820 条交流阻抗电导率，5–873 °C，200+ 篇文献 | 未声明（仅本地构建，不入库） | Hargreaves et al., *npj Comput. Mater.* 2023, [10.1038/s41524-022-00951-z](https://doi.org/10.1038/s41524-022-00951-z) |

> [!IMPORTANT]
> Git 仓库仅包含 **MIT 开源工具链代码与轻量化校准/质控元数据**。大规模数据产物仅对 `redistributable=True` 的开放许可源通过 GitHub Release 分发；受限源请使用 `chemdb crystal build --include-local` 或 `chemdb ingest-cif` 在本地合规构建，并引用各上游原始文献。

---

## 架构

```
  ┌─────────────────────────── src/chemdb/crystal/ ───────────────────────────┐
  │ sources/{tier1, tier2_and_local}.py  (固定上游 URL + SHA-256 + WAF 守卫)  │
  └─────────────────────────────────────┬─────────────────────────────────────┘
                                        │ O(1)-RAM 流式迭代 RawCrystalInput
                                        ▼
  Stage 1-2: parser.py + validate.py + symmetry.py (有界多进程池)
             ├─► structure_rejects.csv  (9 类确定性 reject_code，行守恒)
             └─► StandardizedCrystal    (spglib 原胞 + SPD(3) gram_6 + 978 Wyckoff 投影)
                                        │
                                        ▼
  Stage 3-5: dedup.py ──► calibration.py ──► hull.py ──► consensus.py ──► splits.py
             ├─► structures.parquet           (47 列 Zstd 统一占据主表)
             ├─► structure_consensus.parquet  (22 列唯一多晶型共识与冲突暴露表)
             ├─► export_csr_v4[_dedup].pt     (18 张量零拷贝 mmap 归档，<10 ms 启动)
             └─► calibration_params_v0.2.json + report.md + build_info.json
```

目录结构：

```
src/chemdb/
├── cli.py                 # chemdb (sources|build|ingest) & chemdb (crystal|ingest-cif)
├── formula.py / units.py  # 零依赖严格化学式解析器（4dp & 6dp）与单位换算
├── clean.py / consensus.py# 宏观性质长表清洗与跨源对数共识
├── sources/               # 宏观性质数据源（obelix, liion, generic CSV）
└── crystal/               # v0.2.0 三维晶体与分数占据无序结构五阶段管线
    ├── parser.py / symmetry.py / validate.py
    ├── schema.py / io_parquet.py / io_csr.py
    ├── calibration.py / hull.py / dedup.py / consensus.py
    ├── trajectories.py / splits.py / pipeline.py / report.py
    └── sources/           # 7 个开放源连接器 + 4 个本地受限源适配器
```

技术栈：Python ≥ 3.10 · NumPy · SciPy · spglib · PyArrow · PyTorch · pymatgen · pandas · pytest · ruff

---

## 设计原则

| 原则 | 体现 |
|---|---|
| 不静默丢数据 | 每一条上游记录要么进入主表，要么进入 `rejects.csv` / `structure_rejects.csv` 并附精确原因 |
| 宁可拒绝，不要猜 | 化学式、晶格正定性、过满占据（$>1.005$）、近核碰撞（$<0.70\;\text{\AA}$）直接硬拦截 |
| 来源可追溯 | 每条记录保留 `source`、`source_record_id`、`upstream_commit_or_version`、`sha256`、`doi` |
| 冲突要暴露 | 共识表保留能量/体积极值跨度与 `conflict_flag`，绝不用简单均值掩盖磁性态或泛函分歧 |
| 尊重许可证 | `LicenseRedistributionError` 在导出层硬拦截任何 `redistributable=False` 记录外泄 |
| 可复现 | 上游文件固定版本与 `SHA-256`；校准参数、多晶型键与防泄漏切分全链路确定性可重放 |

---

## 开发

```bash
python -m pip install -e ".[crystal,dev]"
pytest -m "not network"     # 运行全部 144 项离线单元测试
pytest -m network           # 校验上游在线连通性与 sha256
ruff check src tests        # 代码风格与静态检查
```

---

## 文档

| 文档 | 内容 |
|---|---|
| [docs/crystal-sources.md](docs/crystal-sources.md) | 千万级无机晶体与实验无序结构（Tier 1–3）数据源全景及许可证审计 |
| [docs/crystal-structure-schema.md](docs/crystal-structure-schema.md) | 晶体结构层规范：47 列统一占据表（Parquet）与 18 张量零拷贝 CSR v4 归档 |
| [docs/crystal-cleaning-pipeline.md](docs/crystal-cleaning-pipeline.md) | 五阶段晶体硬校验、`MP2020` Huber 校准、两阶段 3D VCA 去重与零泄漏切分 |
| [docs/releases/v0.2.0/report.md](docs/releases/v0.2.0/report.md) | `ChemDB-Crystal-Open-Master-v0.2.0` 147.5 万真实晶体全量构建质控报告 |
| [docs/schema.md](docs/schema.md) | 化合物宏观性质长表输出文件与字段定义 |
| [docs/cleaning-rules.md](docs/cleaning-rules.md) | 性质测量硬规则、软标记、共识与冲突 |
| [docs/adding-a-source.md](docs/adding-a-source.md) | 用 JSON 映射清洗自有 CSV；注册新数据源 |

---

## Roadmap

- ✅ 统一性质长表规范、严格化学式和删失数值解析、单位换算
- ✅ OBELiX、Liverpool Ionics 接入；跨来源共识与冲突检测；`chemdb ingest` 自有 CSV 清洗
- ✅ 晶体与无序结构层规范设计（[crystal-sources.md](docs/crystal-sources.md) · [crystal-structure-schema.md](docs/crystal-structure-schema.md) · [crystal-cleaning-pipeline.md](docs/crystal-cleaning-pipeline.md)）
- ✅ `v0.2.0` 晶体与无序结构主库工具链及预清洗开放主库双轨发布（Epic [#1](https://github.com/Phenol1145/ChemDB/issues/1) · [Release v0.2.0](https://github.com/Phenol1145/ChemDB/releases/tag/v0.2.0)）：`chemdb crystal` / `chemdb ingest-cif` 全管线 + `145` 万规范化原胞 / `128.5` 万唯一 3D 多晶型开放主库（`structures.parquet` & `export_csr_v4.pt`）
- 🚧 `v0.3.0` Tier-3 弛豫与分子动力学轨迹（`MPtrj` / `Alex-traj` / `OMat24`）预构建能量-力-应力流式分片包（对接下游通用势函数训练）
- 🚧 Laskowski 2023（EES）SI、DDSE / DigBat、Na⁺ / Mg²⁺ 多价离子电导率与活化能扩展

已知限制：`formula_key` 按 4 位小数（晶体层 `formula_key_6dp` 按 6 位小数）量化原子分数；跨泛函（如 `OptB88vdW` / `PBEsol` 相对 `MP2020 PBE+U`）线性化学势校准可消除参考态零点偏移，但层状范德华或强关联体系的本征交换关联非线性残差（`~35–50 meV/atom`）按规范保留在 `structure_consensus.parquet` 的 `conflict_flag` 中供下游按 `functional` 过滤或条件化建模。

---

## License

代码采用 [MIT](LICENSE) 许可。数据遵循各上游许可证（开放主库仅含 `CC-BY-4.0` / `CC0-1.0` / `Academic-Open` 可重分发源），使用数据时请遵守对应许可并引用原始文献。
