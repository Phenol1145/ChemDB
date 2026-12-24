# 无机晶体与无序结构上游数据源全景及许可证审计（Crystal Sources）

本文档定义 ChemDB **晶体结构层（Crystal Structure Layer）** 的上游数据版图、三层构型分级（Tier 1–3）、DFT 计算设定差异与许可证审计边界，为千万级多源晶体清洗流水线（见 [crystal-cleaning-pipeline.md](crystal-cleaning-pipeline.md)）及 `1B–3B` 级晶体生成/基础模型（如 `Crystal-Gen`）提供可追溯、无许可证污染的数据底座。

---

## 0. 符号对照表（Notation Reference Table）

| 符号 / 字段 | 类型 / 单位 | 物理与工程含义 |
|---|---|---|
| $N$ (`num_sites_prim`) | $\mathbb{Z}_{\ge 1}$ | `spglib` 规范化原胞（Primitive Cell）内的合并后晶位总数 |
| $e_{\text{form}}^{\text{raw}}$ | $\text{eV/atom}$ | 上游数据源原始报告（或按其原生单质参考态计算）的生成焓 |
| $e_{\text{form}}^{\text{cal}}$ | $\text{eV/atom}$ | 经 `MP2020` 参考系元素化学势与 Hubbard-$U$ 校准后的统一生成焓 |
| $e_{\text{hull}}$ | $\text{eV/atom}$ | 相对统一 `MP2020` 闭合凸包（118 元素单质端点归零）的热力学距凸包能量 |
| $o_i$ | $(0, 1]$ | 第 $i$ 个晶位的实物原子总占据率（对应 CIF `_atom_site_occupancy` 合并值） |
| `structure_key` | `str` | 跨数据源 3D 多晶型拓扑等价类的确定性身份键 |
| `parent_structure_key` | `str` | Tier 3 非平衡微扰/弛豫轨迹帧所归属的平衡态母相 `structure_key` |

---

## 1. 核心治理准则在晶体结构层的落地

晶体结构层严格延续 ChemDB 的六项核心原则：

1. **不静默丢数据**：上游每一个 CIF / POSCAR / JSON 结构条目要么进入 `structures.parquet`，要么写入 `structure_rejects.csv` 并附精确 `reject_code`。
2. **宁可拒绝，不要猜**：元素符号未知、晶格矩阵非对称正定、占据率之和越界（$> 1.005$）、泛函或赝势口径不明且无法校准时，直接拒绝或显式隔离。
3. **来源可追溯**：每条结构记录完整保留 `source`、`source_record_id`、`doi`、`upstream_commit_or_version`、`sha256` 与 `license`。
4. **冲突要暴露**：同一晶相在多个 DFT 库或实验库重复出现时，归入 `structure_consensus.parquet`，保留生成焓与原胞体积的最小值、最大值、全跨度及全部上游 ID，**绝不静默取平均**。
5. **尊重许可证**：严格区分**开放重分发数据源**（`CC0` / `CC-BY-4.0` / `ODC-BY-1.0`）与**仅限本地构建数据源**（`redistributable=False`，仅提供本地解析器与 `chemdb ingest-cif` / API 适配器，严禁二次打包重分发）。
6. **可复现**：所有公开上游快照固定到具体版本归档或 SVN/Git 版本号，下载后强制校验 `sha256` 并写入 `build_info.json`。

---

## 2. 三层晶体数据版图（Three-Tier Corpus Taxonomy）

面向晶体生成模型与基础势函数预训练，上游晶体数据在物理态上存在本质差异：**`0 K` 平衡态极小值晶相**、**有限温实验统计无序晶相**与**局域势能面（PES）非平衡轨迹帧**不可混为一谈。ChemDB 将全量数据源划分为三个物理层级：

| 层级 | `structure_tier` 标签 | 物理本质 | 原始规模 | 清洗去重后有效规模 | 目标表 / 隔离策略 |
|---|---|---|---|---|---|
| **Tier 1a** | `tier1_equilibrium` | `0 K` DFT 独立平衡态与近稳态晶相（$N \le 60,\; e_{\text{hull}} \le 0.20\;\text{eV/atom}$） | `~1,030 万` | **`450 万 ~ 600 万` 独立晶相** | `structures.parquet` + `structure_consensus.parquet` |
| **Tier 1b** | `tier1_high_hull_anchor` | 带精确高能标签的 DFT 亚稳/失稳负样本锚点（$0.20 < e_{\text{hull}} \le 1.00\;\text{eV/atom}$） | 同上高能尾部 | 合并 Tier 1a 后达 **`900 万 ~ 1,100 万` 独立晶相** | `structures.parquet`（显式打标，生成采样默认过滤，能量/稳定性判别器可用） |
| **Tier 2** | `tier2_exp_disordered` | 实验 XRD / 中子衍射无机晶体（含有序相及 `_atom_site_occupancy < 1.0` 固溶体/空位无序相） | `~52 万`（公开 COD）+ 本地私有库 | **`12 万 ~ 15 万` 公开实验无机晶相**（数万条真实分数占据） | `structures.parquet`（保留实验 `temperature_K`、`pressure_GPa` 与稀疏占据向量） |
| **Tier 3** | `tier3_trajectory` | 围绕平衡态母相的弛豫步、微扰（Rattle）与 AIMD 非平衡构型流形 | **`1.25 亿+` DFT 帧** | 按 `parent_structure_key` 归组 | 独立分区表 `trajectories/`，**严禁混入 Tier 1 多晶型主表** |

---

### 2.1 Tier 1：`0 K` 独立平衡态与近稳态 DFT 晶体库

Tier 1 构成无机晶体生成模型的主干晶体学流形。各上游数据源规模、泛函口径与产出率如下：

| 数据源 (`source`) | 原始规模 | 计算泛函 / 设定 | 许可证 | 获取方式 | 清洗后预计有效产出（$N \le 60$） | 角色定位与校准要点 |
|---|---|---|---|---|---|---|
| `alexandria`（3D / 2D / 1D Full, Schmidt et al.） | `~4.7M` | PBE / PBEsol / SCAN（VASP） | `CC-BY-4.0` | Bz2 JSON 静态归档 / OPTIMADE API | `~2.8M – 3.5M` | 当前最大规模开放近稳态无机晶体库；需分离 PBE、PBEsol 与 SCAN 子集分别校准化学势 |
| `mp2020`（Materials Project `MP-all`） | `~155k` | GGA / GGA+$U$（`MP2020Compatibility`）+ `r2SCAN` | `CC-BY-4.0` | `mp-api` 版本化快照 / AWS Open Data | `~145k` | **全局热力学零点基准**：定义过渡金属氧化物/氟化物 $+U$ 修正与阴离子修正标准 |
| `gnome`（GNoME Public Stable Subset, Merchant et al., *Nature* 2023） | `381k` | PBE / PBE+$U$（VASP 5.4，MP 兼容设定） | `CC-BY-4.0` | 官方版本化 CSV/CIF 归档（固定 SHA-256） | 与 Alexandria 跨库去重后净增 `~180k – 250k` | 深度主动学习发现的多元近凸包新晶相，显著补充四元/五元金属间化合物与硫属化物 |
| `wbm`（Wang–Botti–Marques Elemental Substitution） | `257k` | PBE / PBE+$U$（MP 兼容流水线） | 开放学术许可（Matbench Discovery 基准） | Figshare / Matbench 版本化归档 | `~230k` | 按化学相似性逐级元素替换（Step 1–5）生成，保留替换步次溯源以供分布外（OOD）评测 |
| `oqmd`（OQMD v1.6） | `~1.2M` | PBE / PBE+$U$（原生 OQMD 赝势与 $U$ 值，无 MP2020 阴离子修正） | OQMD 学术/数据使用条款（仅限本地构建，`redistributable=False`） | SQLite/MySQL 官方导出包或 REST/OPTIMADE 本地拉取 | 平衡态 `~350k – 450k`；高能锚点 `~500k+` | 含大量结构原型元素装饰（Prototype Decoration）高能相，**必须经化学势校准并严格拆分 `e_hull > 0.20 eV/atom`** |
| `aflow`（AFLOW-ICSD & Prototype Encyclopedia） | `~3.5M` | PBE / PBE+$U$（AFLOW 标准 PAW 与截断能设定） | AFLOW 使用条款（仅限本地 API/构建适配器，`redistributable=False`） | AFLUX / OPTIMADE 分页快照（本地缓存校验） | 平衡态 `~500k – 800k`；高能锚点 `~1.5M+` | 二元/三元原型遍历覆盖极广，但大量装饰构型处于热力学高能失稳区，禁止不加区分混入 `0 K` 基态集 |
| `jarvis_dft`（NIST JARVIS-DFT 3D） | `~80k` | `OptB88vdW`（主）+ `TBmBJ`（带隙） | NIST Public Domain / `CC0-1.0` | Figshare / `jarvis-tools` 固定版本 JSON | `~75k` | 含范德华色散修正（层状晶体层间距更准）与高精度 `TBmBJ` 电子带隙；体积与能量须按 `OptB88vdW` 独立通道校准 |
| `mc3d`（Materials Cloud 3D Structure Database） | `~35k` | PBEsol / PBE（Quantum ESPRESSO，SSSP 赝势） | `CC-BY-4.0` | Materials Cloud Archive DOI 归档 | `~32k` | 实验已知无机晶体的高收敛平面波重弛豫基准，用于交叉检验 VASP PAW 与 QE SSSP 系统偏差 |

#### OQMD 与 AFLOW 的两大工程护栏

1. **泛函与化学势系统偏移（禁止裸能量直拼）**：
   `OQMD` 与 `AFLOW` 采用各自的 PAW 赝势选择、`ENCUT`、自旋极化初猜及过渡金属 Hubbard-$U$ 参数，且原生不含 `MP2020Compatibility` 的氧/氟/硫等多阴离子气体参考态修正与 GGA/GGA+$U$ 桥接项。直接把原始 `e_form_raw` 与 `MP2020` 拼接会导致同一晶相出现 `50–400 meV/atom` 的虚假凸包跳变。所有记录必须通过 [crystal-cleaning-pipeline.md](crystal-cleaning-pipeline.md) 第 3 阶段的锚点回归校准后方可合流计算统一 $e_{\text{hull}}$。
2. **原型装饰高能相隔离（防止污染基态生成分布）**：
   `OQMD` 与 `AFLOW` 通过在固定晶体学原型上系统替换元素生成了数百万候选相，其中相当比例热力学高度失稳（$e_{\text{hull}} > 0.20\;\text{eV/atom}$）。ChemDB 绝不将其混入无条件平衡态生成训练集：
   * $e_{\text{hull}} \le 0.20\;\text{eV/atom}$：标记为 `tier1_equilibrium`；
   * $0.20 < e_{\text{hull}} \le 1.00\;\text{eV/atom}$：标记为 `tier1_high_hull_anchor` 并附软标记 `high_hull_negative_anchor`，专供能量排序模型、凸包稳定性分类器或对比学习负样本使用；
   * $e_{\text{hull}} > 1.00\;\text{eV/atom}$（且无特殊高压标签）：标记隔离或按构建配置拒绝，防止极端排斥构型扭曲晶格度规先验。

---

### 2.2 Tier 2：实验衍射与统计无序（分数占据）晶体库

纯 DFT 数据库几乎全部局限于整数占据的有序超胞近似（$p_{i,z} \in \{0, 1\}$），而真实功能无机材料（固体电解质、钙钛矿固溶体、尖晶石、非化学计量比碳氮化物与高温超导氧化物）普遍依赖**亚晶格替代固溶**与**结构空位无序**。Tier 2 引入实验衍射精修 CIF 数据填补这一空白：

| 数据源 (`source`) | 原始规模 | 实验手段 | 许可证与重分发策略 | 无机清洗后有效规模 | 核心价值 |
|---|---|---|---|---|---|
| `cod`（Crystallography Open Database） | `~520k` CIF | 单晶/粉末 XRD、中子衍射、电子衍射 | **`CC0-1.0`（公有领域，允许开放重分发）** | **`~120k – 150k` 实验无机晶体** | 经 `C-H` 共价分子图滤除有机/金属有机分子晶体后，提供数万条真实分数占据（`_atom_site_occupancy < 1.0`）无机晶相及实验温压元数据 |
| `icsd_local`（FIZ Karlsruhe ICSD 本地适配器） | `~300k` CIF | 实验 XRD / 中子衍射为主 | **商业授权（`redistributable=False`，仅限本地 `chemdb ingest-cif`）** | 依用户本地授权子集而定 | 经典实验无机晶体参考库；ChemDB 仅提供本地离线 CIF 解析、清洗与对齐代码，绝不内置或分发任何 ICSD 数据 |
| `pcd_local`（Pearson's Crystal Data / Pauling File 本地适配器） | `~400k` CIF | 实验晶体学汇编 | **商业授权（`redistributable=False`，仅限本地 `chemdb ingest-cif`）** | 依用户本地授权子集而定 | 金属间化合物、合金固溶体与高温相图覆盖深厚；同样仅支持授权用户在本地私有工作区执行清洗入库 |

#### COD 实验无序晶相的三类典型物理覆盖

1. **同晶位替代固溶体（Substitutional Solid Solutions）**：如铁电钙钛矿 $\text{Ba}_{1-x}\text{Sr}_x\text{TiO}_3$、橄榄石 $(\text{Mg}_{1-x}\text{Fe}_x)_2\text{SiO}_4$，同一 Wyckoff 轨道上多种阳离子共享占据且 $\sum_{z \ge 1} p_{i,z} = 1$。
2. **反位混合与快离子导体亚晶格无序（Site-Mixing & Mobile-Ion Disorder）**：如尖晶石 $\text{MgAl}_2\text{O}_4$ 阳离子反位分布、石榴石型/硫银锗矿型锂快离子导体中迁移离子在多个间隙晶位上的统计部分占据（$\sum_{z \ge 1} p_{i,z} < 1$，伴随高构型熵 $S^{\text{conf}}_i$）。
3. **非化学计量比空位无序相（Vacancy-Disordered Non-Stoichiometric Phases）**：如过渡金属碳化物/氧化物 $\text{TiC}_{1-x}$、$\text{Fe}_{1-x}\text{O}$、氧空位钙钛矿 $\text{SrFeO}_{3-\delta}$，由显式空位分量 $p_{i,0} = 1 - \sum_{z \ge 1} p_{i,z} > 0$ 精确表征，并同步提取 CIF 中的 `_diffrn_ambient_temperature`（换算至 `temperature_K`）与 `_diffrn_ambient_pressure`（换算至 `pressure_GPa`，注意 CIF 标准单位 `kPa` 到 `GPa` 的 $10^{-6}$ 换算）。

---

### 2.3 Tier 3：非平衡微扰与弛豫轨迹构型流形

Tier 3 收录大规模 DFT 结构弛豫路径、随机微扰（Rattle）与第一性原理分子动力学（AIMD）采样帧，总规模超 **`1.25 亿` 帧**：

| 数据源 (`source`) | 帧规模 | 母相数量 | 计算设定 | 许可证 | 内容特征 |
|---|---|---|---|---|---|
| `omat24`（Meta Open Materials 2024） | `~118M` 帧 | `~few M` 母相 | PBE / PBE+$U$（VASP 5.4，兼容 MP2020 赝势体系） | `ODC-BY-1.0` | 包含 Rattled 微扰、AIMD 短轨迹及弛豫帧，带完整原子受力 $\mathbf{F} \in \mathbb{R}^{N \times 3}$ 与晶胞应力张量 $\boldsymbol{\sigma} \in \mathbb{R}^{3 \times 3}$ |
| `mptrj`（Materials Project Trajectory Dataset, CHGNet） | `1.58M` 帧 | `~146k` MP 母相 | GGA / GGA+$U$（MP 弛豫历史提取） | `CC-BY-4.0` | MP 晶体几何优化轨迹精选帧，含能量、原子力、应力与磁矩 |
| `alexandria_trj`（Alexandria Relaxation Trajectories） | `>10M` 帧 | `~few M` Alexandria 母相 | PBE / PBEsol | `CC-BY-4.0` | 高通量结构搜索从初猜构型收敛至局域极小值的完整离子步序列 |

> [!IMPORTANT]
> **防淹没边界（Anti-Flooding Boundary）**：
> Tier 3 的 `1.25 亿+` 帧本质上是围绕数百万个平衡态母相极小值的**局域势能面（PES）微扰采样**，平均每个母相对应 `20 ~ 100+` 个高度相关的几何帧。
> 1. Tier 3 数据**必须严格隔离在 `data/processed/structures/trajectories/` 分区表**，并通过外键 `parent_structure_key` 关联到 Tier 1 的平衡态母相；
> 2. **严禁将 Tier 3 轨迹帧直接倒入 `structures.parquet` 的平衡态视图或 `structure_consensus.parquet`**，否则会导致多晶型频率分布被轨迹帧以 `>20:1` 淹没、凸包构建混入非平衡高应力构型，并在训练/测试集之间造成灾难性的母相几何泄漏。

---

## 3. 许可证与重分发审计矩阵（License & Redistribution Audit）

ChemDB 在数据源注册表（`Source.redistributable`）中强制执行代码与数据的许可证分离审计：

| 数据源 | 许可证标识 (`license`) | 允许公开二次打包分发 (`redistributable`) | ChemDB 构建与分发策略 | 必需署名 / 引用要求 |
|---|---|---|---|---|
| `cod` | `CC0-1.0` | ✅ 是 | 支持自动拉取 SVN/归档固定版本，可随开放衍生基准集分发 | 学术规范引用 Gražulis et al. (COD) |
| `jarvis_dft` | `CC0-1.0` / `NIST-PD` | ✅ 是 | 支持固定版本快照自动构建与衍生表分发 | 学术规范引用 Choudhary et al. (JARVIS) |
| `mp2020` | `CC-BY-4.0` | ✅ 是 | 固定 `mp-api` 版本快照 + `sha256`；衍生数据保留 `MP` ID 与 `CC-BY-4.0` 声明 | 保留 Materials Project 署名及原始文献 DOI |
| `alexandria` | `CC-BY-4.0` | ✅ 是 | 固定 Bz2 归档 `sha256`；衍生表保留 `alexandria` 记录 ID 与署名 | 引用 Schmidt et al. 及 CC-BY-4.0 许可链接 |
| `gnome` | `CC-BY-4.0` | ✅ 是 | 固定官方发布归档 `sha256`；保留 `gnome` ID 与署名 | 引用 Merchant et al., *Nature* 2023 |
| `mc3d` | `CC-BY-4.0` | ✅ 是 | 固定 Materials Cloud Archive 记录版本号与 `sha256` | 引用 Materials Cloud MC3D 归档 DOI |
| `mptrj` / `alexandria_trj` | `CC-BY-4.0` | ✅ 是 | 写入独立 `trajectories/` 分区并保留上游归属 | 引用 Deng et al. (CHGNet) / Schmidt et al. |
| `omat24` | `ODC-BY-1.0` | ✅ 是（须遵守 ODC-BY 署名） | 固定 HuggingFace / AWS 官方分片 `sha256`，独立存放于 `trajectories/` | 保留 Meta OMat24 `ODC-BY-1.0` 归属声明（Barroso-Luque et al.） |
| `wbm` | `Academic-Open (Matbench)` | ⚠️ 视下游用途（学术开放） | 固定 Figshare 快照 `sha256`，保留 `wbm-step-*` ID | 引用 Wang, Botti & Marques, *npj Comput. Mater.* 2021 |
| `oqmd` | `OQMD-Terms` | ❌ 否（`redistributable=False`） | **仅本地构建**：用户在本机从官方源下载/查询并执行 `chemdb build --include-local`，公开产物包默认剔除 | 引用 Kirklin et al. / Saal et al. (OQMD) |
| `aflow` | `AFLOW-Terms` | ❌ 否（`redistributable=False`） | **仅本地构建**：通过官方 AFLUX/OPTIMADE 本地缓存构建，不随 ChemDB 公开衍生包重分发 | 引用 Curtarolo et al. (AFLOW) |
| `icsd_local` / `pcd_local` | `Proprietary` | ❌ 否（`redistributable=False`） | **纯本地私有导入**：仅通过 `chemdb ingest-cif --local-private` 在授权用户本地运行，禁止上传远端 | 遵守 FIZ Karlsruhe / ASM / MPDS 用户机构授权协议 |

> [!WARNING]
> 执行 `chemdb export --public-release` 导出开放训练集（如 `export_csr_v4.pt` 公开版）时，导出器会自动断言所有入选行的 `redistributable == True`，若检测到任何 `redistributable == False` 的记录混入，将直接中止导出并报错 `license_redistribution_violation`。
