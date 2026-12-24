# 晶体结构层与统计无序占据表规范（Crystal Structure Schema）

本文档定义 ChemDB 在 `data/processed/structures/` 目录下生成的晶体结构层标准输出规范。该规范在同一套无损代数表征下统一表达**理想整数占据有序晶体**（DFT 与有序实验相）与**统计无序晶体**（替代固溶体、反位混合及结构空位非化学计量比晶相），并提供面向千万级晶体生成/基础模型（如 `Crystal-Gen`）的零拷贝连续内存 CSR 张量归档格式。

---

## 0. 符号对照表（Notation Reference Table）

| 符号 | 维度 / 定义域 | 物理与几何含义 |
|---|---|---|
| $N$ | $\mathbb{Z}_{\ge 1}$ | 规范化原胞（Primitive Cell）内经共位合并后的独立晶位总数（`num_sites_prim`） |
| $L$ | $\mathbb{R}^{3 \times 3},\;\det L > 0$ | 原胞晶格基矢行矩阵，$L = [\mathbf{a}_1^\top; \mathbf{a}_2^\top; \mathbf{a}_3^\top]$（单位 $\text{\AA}$） |
| $G = L L^\top$ | $\text{SPD}(3) \subset \mathbb{R}^{3 \times 3}$ | 旋转与刚体手性无关的对称正定晶格 Gram 度规矩阵（单位 $\text{\AA}^2$） |
| `gram_6` | $\mathbb{R}^6$ | Gram 矩阵独立六分量向量 $(G_{11}, G_{22}, G_{33}, G_{23}, G_{13}, G_{12})$（Voigt 顺序，$\text{\AA}^2$） |
| $V = \sqrt{\det G}$ | $\mathbb{R}_{> 0}$ | 原胞体积（`volume_A3`，单位 $\text{\AA}^3$） |
| $F$ | $[0, 1)^{N \times 3} \cong (\mathbb{T}^3)^N$ | 三维环面 $\mathbb{T}^3$ 上的规范化原胞分数坐标矩阵（`frac_coords`） |
| $\mathbf{p}_i$ | $\Delta^{118} \subset [0, 1]^{119}$ | 第 $i$ 个晶位的化学占据单纯形向量 $\mathbf{p}_i = (p_{i,0}, p_{i,1}, \dots, p_{i,118})$，满足 $\sum_{z=0}^{118} p_{i,z} = 1$；其中 $z=0$ 表示结构空位 $\square$，$z \in \{1,\dots,118\}$ 为元素原子序数 |
| $o_i$ | $(0, 1]$ | 第 $i$ 个晶位的实物原子总占据率：$o_i = 1 - p_{i,0} = \sum_{z=1}^{118} p_{i,z}$ |
| $S^{\text{conf}}_i$ | $\mathbb{R}_{\ge 0}$（单位 $k_{\text{B}}$） | 第 $i$ 个晶位的理想亚晶格构型混合熵：$S^{\text{conf}}_i = -\sum_{z=0}^{118} p_{i,z} \ln p_{i,z}$（约定 $0 \ln 0 = 0$） |
| $\mathcal{G},\; \pi_g$ | 空间群与晶位置换 $\pi_g \in S_N$ | 空间群对称操作 $g \in \mathcal{G}$ 诱导原胞晶位置换 $\pi_g$；无序占据必须满足轨道对称不变性 $\mathbf{p}_{\pi_g(i)} = \mathbf{p}_i$ |
| $e_{\text{form}}^{\text{cal}}$ | $\mathbb{R}$（$\text{eV/atom}$） | 对齐至 `Materials Project MP2020` 参考系后的校准生成焓 |
| $e_{\text{hull}}$ | $\mathbb{R}$（$\text{eV/atom}$） | 相对 `MP2020` 统一闭合凸包（118 单质端点显式归零）的距凸包热力学能量 |

---

## 1. 输出目录与四类核心产物

晶体结构层输出至 `data/processed/structures/`，与性质测量层（`measurements.csv`，见 [schema.md](schema.md)）通过 `formula_key`、`structure_ref` 及 `record_id` 双向关联：

```
data/processed/structures/
├── structures.parquet           # 逐源清洗、对称规范化与化学势校准后的晶体主表（Tier 1 & Tier 2）
├── structure_consensus.parquet  # 按 3D 多晶型 structure_key 聚合的跨库共识与冲突审计表
├── structure_rejects.csv        # 所有被硬规则拒绝的原始记录及精确 reject_code（不静默丢数据）
├── export_csr_v4.pt             # （可选）零拷贝连续内存 PyTorch CSR 归档，直供 Crystal-Gen 训练加载器
├── trajectories/                # （可选）Tier 3 非平衡轨迹分区 Parquet，按 parent_structure_key 隔离
├── report.md                    # 结构层质控报告：各源接收率、拒绝码分布、校准残差、跨库冲突统计
└── build_info.json              # 构建版本、各源固定 URL / commit / sha256、许可证审计清单
```

---

## 2. `structures.parquet` 字段定义

每一行对应**某一上游数据源中的一条经清洗与对称规范化后的三维周期晶体原胞记录**（Apache Parquet 列式存储，Zstandard 压缩）。

### 2.1 溯源与热力学条件字段（Provenance & Conditions）

| 字段 | Arrow / Parquet 类型 | 含义与约束 |
|---|---|---|
| `record_id` | `string` | 稳定 16 位十六进制主键：`sha1(source \| source_record_id)[:16]` |
| `source` | `string` | 注册数据源标识，如 `mp2020`、`alexandria`、`gnome`、`wbm`、`oqmd`、`aflow`、`jarvis_dft`、`mc3d`、`cod` |
| `source_record_id` | `string` | 上游内部唯一记录号，如 `mp-149`、`agm001234567`、`cod-9008566` |
| `upstream_commit_or_version` | `string` | 上游数据快照版本号、SVN revision 或 Git commit |
| `sha256` | `string` | 原始输入文件或分片归档的 SHA-256 摘要 |
| `doi` | `string` (nullable) | 规范化（小写、去 `https://doi.org/` 前缀）的原始文献 DOI |
| `license` | `string` | 上游许可证标识（如 `CC-BY-4.0`、`CC0-1.0`、`ODC-BY-1.0`、`OQMD-Terms`、`Proprietary`） |
| `redistributable` | `bool` | 是否允许在开放衍生数据集中二次打包重分发 |
| `method` | `string` | 结构测定/计算方法：`dft` \| `exp_xrd` \| `exp_neutron` \| `exp_ed` |
| `functional` | `string` | 交换关联泛函或实验标识：`PBE` \| `PBE+U` \| `PBEsol` \| `SCAN` \| `r2SCAN` \| `OptB88vdW` \| `TBmBJ` \| `exp` |
| `temperature_K` | `float32` (nullable) | 温度（K）：DFT 固定为 `0.0`；实验 CIF 取自 `_diffrn_ambient_temperature`（缺失则置 `null` 并打标） |
| `pressure_GPa` | `float32` (nullable) | 压强（GPa）：DFT 零压弛豫记 `0.0`；实验 CIF 由 `_diffrn_ambient_pressure`（kPa）换算 |

### 2.2 化学组成与无序分类键（Composition & Disorder Keys）

| 字段 | Arrow / Parquet 类型 | 含义与约束 |
|---|---|---|
| `formula_raw` | `string` | 上游原始化学式字符串（保留原貌以便溯源） |
| `formula` | `string` | 由原胞晶位实际占据分布 $\sum_{i=1}^N \mathbf{p}_i$ 导出的规范化可读化学式 |
| `formula_key` | `string` | 4 位小数原子分数身份键（与 `measurements.csv` 完全兼容，用于关联电导率等实验测量表） |
| `formula_key_6dp` | `string` | **6 位小数高精度原子分数身份键**：专为微量掺杂固溶体（如 $x = 0.0005$ 级施主/受主掺杂）与非化学计量比缺陷相设计，避免在 `formula_key`（4 位小数）下被误合并为未掺杂母相 |
| `chemsys` | `string` | 按字典序排列并以连字符拼接的元素体系（不含空位 $z=0$），如 `Ba-O-Sr-Ti` |
| `n_elements` | `uint8` | 实物化学元素种数 $|\{z \ge 1 : \sum_i p_{i,z} > 0\}|$ |
| `is_stoichiometric` | `bool` | 所有晶位占据分量是否均为精确整数（$\forall i, z,\; p_{i,z} \in \{0, 1\}$） |
| `has_substitutional_disorder` | `bool` | 是否存在至少一个晶位含 $\ge 2$ 种实物元素共同占据（$|\{z \ge 1 : p_{i,z} > 0\}| \ge 2$） |
| `has_vacancy_disorder` | `bool` | 是否存在至少一个晶位含部分结构空位（$0 < p_{i,0} < 1$，即 $o_i < 1$） |

### 2.3 规范化 3D 原胞与 `978` 对称表示（Standardized Primitive Cell & Symmetry）

所有入库晶体均经 `spglib` 对称标准化、原胞约化与 Reynolds 度规投影（详见 [crystal-cleaning-pipeline.md](crystal-cleaning-pipeline.md) 第 2 阶段），直接对齐 230 空间群与 `978` 维晶体对称层次字典：

| 字段 | Arrow / Parquet 类型 | 含义与约束 |
|---|---|---|
| `num_sites_prim` | `int32` | 规范化原胞内的独立晶位数 $N$ |
| `gram_6` | `fixed_size_list<float32>[6]` | 原胞 Gram 度规矩阵独立六分量 $[G_{11}, G_{22}, G_{33}, G_{23}, G_{13}, G_{12}]$（$\text{\AA}^2$），严格满足 $G \in \text{SPD}(3)$ |
| `volume_A3` | `float32` | 原胞体积 $V = \sqrt{\det G}$（$\text{\AA}^3$） |
| `min_dist_A` | `float32` | 周期边界条件下不同晶位间的最小欧氏距离 $d_{\min}$（$\text{\AA}$，硬规则保证 $\ge 0.70\;\text{\AA}$） |
| `sg_number` | `int16` | 国际晶体学表空间群编号（`1..230`） |
| `bravais` | `string` | 14 种三维 Bravais 晶格符号：`aP`, `mP`, `mS`, `oP`, `oS`, `oI`, `oF`, `tP`, `tI`, `hP`, `hR`, `cP`, `cI`, `cF` |
| `macro_pg` | `string` | 32 种晶体学宏观点群 Hermann–Mauguin 符号（`1` .. `m-3m`） |
| `wyckoff_signature` | `string` | 按字母序与轨道重数规范化的 Wyckoff 轨道签名（如钙钛矿 $Pm\bar{3}m$ 为 `1a_1b_3c`） |
| `frac_coords` | `list<fixed_size_list<float32>[3]>` | 长度 $N$ 的原胞分数坐标列表 $F \in [0, 1)^{N \times 3}$，已投影至对应 Wyckoff 对称子流形 |
| `orbit_ids` | `list<int32>` | 长度 $N$ 的对称等价轨道分组编号（`0 .. n_orbits-1`），同一轨道内晶位由空间群操作互变 |
| `site_pg_ids` | `list<int16>` | 长度 $N$ 的晶位局域点群（Site Symmetry / `978` Wyckoff 字典索引）编码 |
| `wyckoff_dims` | `list<uint8>` | 长度 $N$ 的每个晶位连续几何自由度维数（取值 `{0, 1, 2, 3}`，如特殊高对称点为 `0`，一般位置为 `3`） |
| `structure_key` | `string` | 第 4 阶段两级 3D 多晶型拓扑匹配分配的全局等价类 ID（`ck_<16-hex>`） |

### 2.4 统一有序 + 统计无序晶位占据表示（Unified Site-Occupancy Field）

为彻底消除“有序晶体用整数数组 `atomic_numbers: list[int]`、无序晶体另建一套不兼容 schema”的割裂设计，ChemDB 将每个晶位的化学身份统一表示为 `119` 维单纯形 $\Delta^{118}$（含 $z=0$ 结构空位 $\square$）上的**稀疏概率列表**：

| 字段 | Arrow / Parquet 类型 | 含义与数学不变量 |
|---|---|---|
| `site_species_occ` | `list<list<struct<z: uint8, occ: float32>>>` | 逻辑类型为 `list[list[tuple[int, float]]]`（外层长度 $N$，内层按 `z` 降序排列且仅存储 `occ > 0` 的非零项）：<br>• `z = 1..118`：IUPAC 元素原子序数；<br>• `z = 0`：**结构空位 $\square$**（仅当实物原子总占据 $o_i < 1$ 时显式写入 `(0, 1 - o_i)`）；<br>• **单纯形归一性**：$\forall i,\; \sum_{(z, p) \in \text{site}_i} p = 1.0$（浮点容差 $\le 10^{-6}$）；<br>• **轨道占据对称性**：同一 `orbit_ids` 轨道内的所有对称等价晶位具有完全相同的稀疏占据列表（$\mathbf{p}_{\pi_g(i)} = \mathbf{p}_i$） |
| `min_site_total_occupancy` | `float32` | 原胞内各晶位实物总占据率的下确界 $\min_{1 \le i \le N} o_i \in (0, 1]$；完全满占据（无空位）晶体恒为 `1.0` |
| `config_entropy_kB_per_site` | `float32` | 原胞位均理想构型熵 $\bar{S}^{\text{conf}} = \frac{1}{N}\sum_{i=1}^N S^{\text{conf}}_i$（单位 $k_{\text{B}}/\text{site}$）；完全有序晶体恒为 `0.0` |
| `structure_tier` | `string` | 数据层级枚举：`tier1_equilibrium` \| `tier1_high_hull_anchor` \| `tier2_exp_disordered` \| `tier3_trajectory` |
| `parent_structure_key` | `string` (nullable) | 仅 `tier3_trajectory` 必填，指向其平衡态母相的 `structure_key`；Tier 1/2 置 `null` |

#### `site_species_occ` 编码示例

* **有序晶体**（金红石 $\text{TiO}_2$，原胞 $N=6$：`2 Ti + 4 O`）：
  `[[(22, 1.0)], [(22, 1.0)], [(8, 1.0)], [(8, 1.0)], [(8, 1.0)], [(8, 1.0)]]`
* **替代无序固溶体**（钙钛矿 $\text{Ba}_{0.7}\text{Sr}_{0.3}\text{TiO}_3$，原胞 $N=5$）：
  A 位记为 `[(56, 0.7), (38, 0.3)]`，B 位 `[(22, 1.0)]`，三个 O 位各为 `[(8, 1.0)]`。
* **非化学计量比空位无序晶体**（岩盐型碳化钛 $\text{TiC}_{0.85}\square_{0.15}$，原胞 $N=2$）：
  Ti 位记为 `[(22, 1.0)]`，C 亚晶位显式包含空位分量 `[(6, 0.85), (0, 0.15)]`，此时 `min_site_total_occupancy = 0.85`。

### 2.5 校准热力学、电子性质与软标记（Thermodynamics, Properties & Flags）

| 字段 | Arrow / Parquet 类型 | 含义与约束 |
|---|---|---|
| `e_tot_raw_eV_per_atom` | `float32` (nullable) | 上游原始 DFT 总能量（按原胞实物原子总数 $\sum_i o_i$ 归一，$\text{eV/atom}$）；实验源为 `null` |
| `e_form_raw_eV_per_atom` | `float32` (nullable) | 上游原生口径报告的生成焓（$\text{eV/atom}$） |
| `e_form_mp2020_cal_eV_per_atom` | `float32` (nullable) | 经第 3 阶段元素化学势与 Hubbard-$U$ 校准对齐至 `MP2020` 基准后的生成焓（$\text{eV/atom}$） |
| `e_above_hull_mp2020_eV_per_atom` | `float32` (nullable) | 基于全局统一 `MP2020` 闭合凸包计算的 $e_{\text{hull}}$（$\text{eV/atom}$） |
| `band_gap_eV` | `float32` (nullable) | 电子带隙（$\text{eV}$；由 `functional` 列区分 PBE 还是 `r2SCAN`/`TBmBJ` 口径） |
| `mag_density` | `float32` (nullable) | 原胞体积归一化的总磁矩密度 $|\sum_i m_i| / V$（$\mu_{\text{B}}/\text{\AA}^3$） |
| `flags` | `string` | 分号分隔的软质量标记（如 `occupancy_renormalized;subgroup_symmetry_demoted`），无标记为空串 `""` |

---

## 3. `structure_consensus.parquet` 字段定义（跨库多晶型共识表）

同一三维多晶型（相同 `structure_key`）常同时收录于 `MP2020`、`Alexandria`、`GNoME`、`WBM`、`OQMD`、`AFLOW` 及 `COD`。遵循**冲突要暴露**原则，`structure_consensus.parquet` 按 `structure_key` 聚合全部上游证据，**完整保留能量与晶胞体积跨度**：

| 字段 | Arrow / Parquet 类型 | 含义与判定规则 |
|---|---|---|
| `structure_key` | `string` | 3D 多晶型拓扑等价类主键 |
| `chemsys` / `formula_key_6dp` | `string` | 元素体系与 6 位小数规范组成键 |
| `sg_number` / `wyckoff_signature` | `int16` / `string` | 代表构型的空间群编号与 Wyckoff 轨道签名 |
| `num_sites_prim` | `int32` | 规范化原胞晶位数 $N$ |
| `n_records` / `n_sources` / `n_dois` | `int32` | 聚合记录总数、独立数据源个数、去重后独立原始文献 DOI 个数 |
| `sources` | `list<string>` | 命中该晶相的数据源有序列表（如 `["alexandria", "cod", "mp2020", "oqmd"]`） |
| `source_record_ids` | `list<string>` | 全部上游记录指针列表（格式 `<source>:<source_record_id>`） |
| `dois` | `list<string>` | 组内全部非空文献 DOI 列表 |
| `e_form_min` / `e_form_max` / `e_form_median` | `float32` (nullable) | 组内各源**校准后**生成焓 $e_{\text{form}}^{\text{cal}}$ 的最小值、最大值与中位数（$\text{eV/atom}$） |
| `e_form_span_meV` | `float32` (nullable) | 跨库校准生成焓极差：`1000.0 * (e_form_max - e_form_min)`（$\text{meV/atom}$） |
| `e_above_hull_min` | `float32` (nullable) | 组内最小距凸包能量（$\text{eV/atom}$） |
| `volume_min_A3` / `volume_max_A3` | `float32` | 组内规范化原胞体积最小值与最大值（$\text{\AA}^3$） |
| `volume_span_pct` | `float32` | 原胞体积相对跨度：`100.0 * (volume_max_A3 - volume_min_A3) / volume_median_A3`（`%`） |
| `conflict_flag` | `bool` | **跨库显著冲突标记**：当 `e_form_span_meV > 50.0`（校准后仍相差 $> 50\;\text{meV/atom}$，常见于不同磁序基态 AFM vs FM 或 Jahn–Teller 畸变收敛分支差异）**或** `volume_span_pct > 6.0`（常见于层状范德华晶体 PBE vs OptB88vdW/实验热膨胀差异）时置 `True` |
| `canonical_representative_id` | `string` | 供单构型训练采样的推荐代表 `record_id`（确定性优先级：`mp2020` > `alexandria` > `gnome` > `mc3d` > `wbm` > `jarvis_dft` > `cod` > `oqmd` > `aflow`；同源内取 $e_{\text{form}}^{\text{cal}}$ 最低者） |

---

## 4. `structure_rejects.csv` 字段定义

所有未通过硬校验或同源精确去重的输入条目均写入 `structure_rejects.csv`，确保 `len(structures) + len(structure_rejects) == raw_ingested_records`：

| 字段 | 含义 |
|---|---|
| `source` | 上游数据源名称 |
| `source_record_id` | 上游记录 ID 或 CIF 文件相对路径 |
| `formula_raw` | 原始化学式或头部标识（解析失败时保留原始字节转义摘要） |
| `reject_code` | 确定性拒绝码枚举（完整定义见 [crystal-cleaning-pipeline.md](crystal-cleaning-pipeline.md) 第 1 阶段） |
| `detail` | 定量诊断详情（如 `"min_dist=0.412A between site 2 (O) and site 5 (Ti)"` 或 `"sum_occ=1.180 at site 0"`） |
| `sha256` | 原始记录/CIF 文件的 SHA-256 校验值 |

---

## 5. `export_csr_v4.pt` 零拷贝连续张量归档规范

在 `500 万 ~ 1,000 万` 晶体规模下，若 PyTorch `Dataset` 在内存中维护数百万个嵌套 Python `list` / `dict` 对象，不仅触发数十 GB 的 Python 引用计数内存膨胀，更会在多进程 `DataLoader` `fork` 时产生严重的写时复制（Copy-on-Write）缺页抖动。

`chemdb export-csr` 将 `structures.parquet` 编译为**纯扁平连续张量（Compressed Sparse Row, CSR v4）**归档文件 `export_csr_v4.pt`，支持 `torch.load(..., mmap=True, weights_only=True)` 零拷贝内存映射读取。

### 5.1 张量字典布局

设归档包含 $M$ 个晶体原胞，所有原胞的总晶位数为 $S_{\text{tot}} = \sum_{m=0}^{M-1} N_m$，所有晶位的非零占据项（含显式空位 $z=0$）总数为 $K_{\text{tot}}$：

| 张量键名 | `dtype` | 形状 (`shape`) | 索引层级与物理语义 |
|---|---|---|---|
| `format_version` | `int32` | `[1]` | 固定常量 `4`（CSR v4 规范标识） |
| `crystal_ptr` | `int64` | `[M + 1]` | **第一级 CSR 行指针**：第 $m$ 个晶体的晶位切片为 `s0, s1 = crystal_ptr[m], crystal_ptr[m+1]`，且 $N_m = s_1 - s_0$ |
| `gram_6` | `float32` | `[M, 6]` | 每个晶体的 SPD 原胞 Gram 度规向量 $(G_{11}, G_{22}, G_{33}, G_{23}, G_{13}, G_{12})$（$\text{\AA}^2$） |
| `sg_number` | `int16` | `[M]` | 空间群编号 `1..230` |
| `structure_tier_id` | `uint8` | `[M]` | 层级编码：`0=tier1_equilibrium`, `1=tier1_high_hull_anchor`, `2=tier2_exp_disordered`, `3=tier3_trajectory` |
| `e_form_cal` | `float32` | `[M]` | `MP2020` 校准生成焓（$\text{eV/atom}$，无 DFT 能量之实验相填 `NaN`） |
| `e_hull` | `float32` | `[M]` | 统一闭合凸包距离 $e_{\text{hull}}$（$\text{eV/atom}$，实验相无能量时填 `NaN`） |
| `band_gap_eV` | `float32` | `[M]` | 电子带隙（缺失填 `NaN`） |
| `temperature_K` | `float32` | `[M]` | 温度（K，DFT 为 `0.0`，未知实验温度填 `NaN`） |
| `structure_key_hash` | `int64` | `[M]` | `structure_key` 的有符号 64 位强哈希（用于 $O(1)$ 训练期多晶型分组采样与防泄漏断言） |
| `split_id` | `uint8` | `[M]` | 零泄漏基准切分标签：`0=train`, `1=val`, `2=id_test`, `3=ood_chemsys_test` |
| `frac_coords` | `float32` | `[S_tot, 3]` | 全部原胞拼接的环面分数坐标 $F \in [0, 1)^{S_{\text{tot}} \times 3}$ |
| `orbit_ids` | `int32` | `[S_tot]` | 每个晶体内部的局部对称等价轨道编号 `0 .. n_orbits(m)-1` |
| `site_pg_ids` | `int16` | `[S_tot]` | `978` 维 Wyckoff 局域点群字典索引 |
| `wyckoff_dims` | `uint8` | `[S_tot]` | 每个晶位的自由度维数 `{0, 1, 2, 3}` |
| `occ_ptr` | `int64` | `[S_tot + 1]` | **第二级嵌套 CSR 指针**：全局第 $s$ 个晶位的稀疏元素占据切片为 `k0, k1 = occ_ptr[s], occ_ptr[s+1]` |
| `occ_z` | `uint8` | `[K_tot]` | 非零占据项的化学身份（`0` = 空位 $\square$，`1..118` = 原子序数） |
| `occ_prob` | `float32` | `[K_tot]` | 对应占据概率 $p_{s, z} \in (0, 1]$，严格满足对任意 $s$ 有 $\sum_{k=k_0}^{k_1-1} \text{occ\_prob}[k] = 1.0$ |

### 5.2 $O(1)$ 零拷贝读取示例（`Crystal-Gen` Loader 侧）

```python
import torch

archive = torch.load("data/processed/structures/export_csr_v4.pt", mmap=True, weights_only=True)

def get_crystal_slice(m: int) -> dict[str, torch.Tensor]:
    s0 = int(archive["crystal_ptr"][m])
    s1 = int(archive["crystal_ptr"][m + 1])
    k0 = int(archive["occ_ptr"][s0])
    k1 = int(archive["occ_ptr"][s1])
    return {
        "gram_6": archive["gram_6"][m],                      # [6]
        "sg_number": archive["sg_number"][m],                # scalar
        "frac_coords": archive["frac_coords"][s0:s1],        # [N_m, 3]
        "orbit_ids": archive["orbit_ids"][s0:s1],            # [N_m]
        "site_pg_ids": archive["site_pg_ids"][s0:s1],        # [N_m]
        "wyckoff_dims": archive["wyckoff_dims"][s0:s1],      # [N_m]
        "local_occ_ptr": archive["occ_ptr"][s0 : s1 + 1] - k0,  # [N_m + 1]
        "occ_z": archive["occ_z"][k0:k1],                    # [K_m]
        "occ_prob": archive["occ_prob"][k0:k1],              # [K_m]
    }
```

对于完全有序的晶体子集（$k_1 - k_0 = s_1 - s_0$），`occ_z[k0:k1]` 直接退化为长度 $N_m$ 的原子序数向量，内存开销仅 `5 bytes/site`（`uint8 + float32`），同时无需任何分支判断即可无缝混训 COD 分数占据固溶体与空位无序晶相。
