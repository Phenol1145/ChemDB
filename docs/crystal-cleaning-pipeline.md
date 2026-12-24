# 跨库晶体清洗、泛函化学势校准与 3D 拓扑去重规程（Crystal Cleaning Pipeline）

本文档规定 ChemDB 将千万级多源异构晶体数据（`MP2020`、`Alexandria`、`GNoME`、`WBM`、`OQMD`、`AFLOW`、`JARVIS-DFT`、`MC3D` 及实验无序库 `COD`）转化为自洽、无泄漏训练语料的五阶段确定性流水线。

---

## 0. 符号对照表（Notation Reference Table）

| 符号 | 维度 / 类型 | 物理与数学含义 |
|---|---|---|
| $L_{\text{conv}},\; L_{\text{prim}}$ | $\mathbb{R}^{3 \times 3}$ | `spglib` 规范惯用胞（Conventional Cell）与原胞（Primitive Cell）晶格基矢矩阵，$L_{\text{prim}} = P^\top L_{\text{conv}}$ |
| $P$ | $\mathbb{Q}^{3 \times 3},\;\det P \in (0, 1]$ | 14 种 Bravais 晶格对应的确定性中心化约化矩阵（Centring Transformation） |
| $G = L_{\text{prim}} L_{\text{prim}}^\top$ | $\text{SPD}(3)$ | 原胞对称正定 Gram 度规矩阵（$\text{\AA}^2$），原胞体积 $V = \sqrt{\det G}$ |
| $d_{\min}$ | $\mathbb{R}_{> 0}$（$\text{\AA}$） | 周期边界条件下合并后不同晶位间的最小欧氏距离 $\min_{i \neq j, \mathbf{n} \in \mathbb{Z}^3} \|(\mathbf{f}_i - \mathbf{f}_j + \mathbf{n}) L_{\text{prim}}\|_2$ |
| $\mathbf{p}_i \in \Delta^{118}$ | $[0, 1]^{119}$ | 第 $i$ 个晶位在空位（$z=0$）与 118 种元素（$z=1\dots 118$）上的占据概率向量 |
| $o_i = \sum_{z=1}^{118} p_{i,z}$ | $(0, 1]$ | 第 $i$ 个晶位的实物原子总占据率；结构空位占据率为 $p_{i,0} = 1 - o_i$ |
| $\rho = (\sum_{i=1}^N o_i) / V$ | $\mathbb{R}_{> 0}$（$\text{\AA}^{-3}$） | 原胞实效实物原子数密度 |
| $\mathcal{G},\; (R_g, \mathbf{t}_g)$ | 空间群及其算子 | 空间群 $\mathcal{G}$ 中的整数旋转矩阵 $R_g \in \text{GL}(3, \mathbb{Z})$ 与分数平移 $\mathbf{t}_g \in [0, 1)^3$ |
| $\hat{\mu}_Z^{(s)}$ | $\mathbb{R}$（$\text{eV/atom}$） | 数据源 $s$ 对第 $Z$ 号元素拟合的有效参考态化学势 |
| $\hat{\delta}_{U,m}^{(s)}$ | $\mathbb{R}$（$\text{eV/atom}$） | 数据源 $s$ 相对 `MP2020Compatibility` 在第 $m$ 类过渡金属 $+U$ 局域环境上的能量桥接修正量 |
| $c_Z(x)$ | $[0, 1]$ | 晶体 $x$ 中第 $Z$ 号元素的实物原子摩尔分数，$\sum_{Z=1}^{118} c_Z(x) = 1$ |

---

## 1. Stage 1 — 硬校验与精确拒绝码（Hard Validation & Reject Codes）

遵循**不静默丢数据**与**宁可拒绝，不要猜**原则，所有原始输入记录按以下固定优先级顺序执行硬校验。命中任一规则立即写入 `structure_rejects.csv`（记录首个触发的确定性 `reject_code` 及定量 `detail`）：

| `reject_code` | 定量触发条件 | 物理与工程依据 |
|---|---|---|
| `unverified_license` | 数据源未声明明确许可证，且构建命令未显式传入 `--allow-local-unlicensed` | 阻断许可证不明的网页爬取或未审计文件静默混入仓库产物 |
| `unparseable_structure` | CIF / POSCAR / JSON 语法损坏、晶格参数缺失、晶位列表为空，或含 IUPAC `1..118` 以外的未知元素符号（如未解析的伪原子 `D`/`X`/`Dummy` 无法唯一映射时） | 严禁对损坏标签或未知元素符号做启发式字符串猜测 |
| `non_spd_lattice` | Gram 矩阵非对称正定、行列式 $\det G \le 1.0\;\text{\AA}^6$（即 $V \le 1.0\;\text{\AA}^3$），或 Niggli 约化后度规条件数 $\kappa(G) > 10^4$（晶格基矢近似共线/共面退化） | 消除零体积崩溃晶胞与导致周期最近邻搜索发散的病态剪切晶格 |
| `occupancy_overfull` | 共位合并后任一晶位的实物元素占据率总和 $\sum_{z=1}^{118} p_{i,z} > 1.005$，或任一分量 $p_{i,z} < -10^{-4}$，或全胞总占据 $\sum_i o_i \le 0$ | CIF 录入错误常将对称多重度重复乘入 `_atom_site_occupancy`；超出 `0.5%` 浮点舍入容差时直接拒绝，**绝不静默截断到 `1.0`** |
| `interatomic_collision` | 共位无序站点合并后，不同晶位间周期边界最小距离 $d_{\min} < 0.70\;\text{\AA}$（$\text{H}_2$ 共价键长约 $0.74\;\text{\AA}$，无机晶体低于 $0.70\;\text{\AA}$ 必为未标记分裂位或坐标损坏） | 防止原子重叠产生非物理无穷大库仑排斥与 GNN 消息爆炸 |
| `density_out_of_bounds` | 实效原子数密度 $\rho = (\sum_{i=1}^N o_i) / V \notin [0.005, 0.35]\;\text{\AA}^{-3}$ | 下界剔除未剥离超大真空层的伪三维盒子；上界（金刚石约 $0.176\;\text{\AA}^{-3}$）剔除单位错写（如 `nm` 误标为 `Å`）导致的超高密坍缩胞 |
| `dft_unconverged_or_outlier` | 仅针对 `method == "dft"`：上游标记电子步/离子步未收敛，能量/受力/应力含 `NaN`/`Inf`，或原始/校准生成焓 $|e_{\text{form}}| > 25.0\;\text{eV/atom}$ | 隔离赝势核重叠崩溃、自洽场振荡发散或单位换算错误的脏 DFT 点 |
| `organic_molecular_crystal` | 仅针对 `cod` 等混合晶体库的无机提取模式：基于共价半径图（Cordero 半径 $\times 1.25$）同时检测到 `C-H` 共价键且连通分子簇拓扑维数为 `0D`（离散有机/金属有机分子晶体） | 将 COD 中约 `37 万` 有机分子晶体与 `12 万 ~ 15 万` 无机扩展骨架/离子/金属晶体精确解耦（纯无机含氢化物如 $\text{LiBH}_4$、$\text{MgH}_2$、氢氧化物因不含 `C-H` 键而完整保留） |
| `exact_upstream_duplicate` | 同一 `source` 内 `(source_record_id)` 重复，或 `(formula_key_6dp, sg_number, sha1(canonical_coords))` 完全一致且能量差 $< 10^{-4}\;\text{eV/atom}$ | 同源精确复本去重，`detail` 字段记录被保留的主记录 `record_id` |

### 伴随软标记（Soft Flags → `structures.parquet:flags`）

通过硬规则但存在需下游知晓的边界情形时，写入分号分隔的软标记：

* `occupancy_renormalized`：某晶位实物占据和落在 $(1.000, 1.005]$ 浮点舍入带内，已线性重归一至 `1.0`；
* `split_site_merged`：实验 CIF 中间距 $\le 10^{-4}\;\text{\AA}$ 的共位替代原子已合并为单一混合占据晶位；
* `subgroup_symmetry_demoted`：原始 CIF 声明的空间群与部分占据分布冲突，已自动降阶至保持占据轨道不变性的最大晶体学子群；
* `high_hull_negative_anchor`：$0.20 < e_{\text{hull}} \le 1.00\;\text{eV/atom}$ 的高能负案例锚点；
* `hull_exceeds_1eV`：$e_{\text{hull}} > 1.00\;\text{eV/atom}$（默认不进入 `export_csr_v4.pt`）；
* `large_prim_cell_gt60`：规范化原胞晶位数 $N > 60$（完整保留在 Parquet 主表，供长程超胞评测；`N <= 60` 主训练集导出时按需过滤）；
* `ambient_temperature_missing` / `missing_doi`：实验 CIF 未记录衍射温度或缺失文献 DOI。

---

## 2. Stage 2 — 对称性规范化与统计无序轨道一致性

原始 CIF 与各 DFT 库的晶胞取向、原点选择及惯用胞/原胞约定各不相同。Stage 2 将有序与无序晶体统一映射到唯一规范原胞与 `978` Wyckoff 对称子流形：

### 2.1 共位无序站点合并与显式空位补全
对输入结构在周期边界度规下计算成对晶位距离。凡满足 $d_{\text{PBC}}(i, j) \le 10^{-4}\;\text{\AA}$ 的分裂记录（CIF 中同一晶位写为多行 `Ba2+ 0.7` 与 `Sr2+ 0.3` 的标准做法），合并为单个几何晶位，将其同元素占据率累加得到 $\{p_{i,z}\}_{z=1}^{118}$：
1. 若 $o_i = \sum_{z=1}^{118} p_{i,z} \in (1.000, 1.005]$，按 $p_{i,z} \leftarrow p_{i,z} / o_i$ 归一并标记 `occupancy_renormalized`，置 $p_{i,0} = 0$；
2. 若 $o_i \le 1.000$，计算残余结构空位概率 $p_{i,0} = 1 - o_i$（当 $p_{i,0} < 10^{-6}$ 时抹零以消除浮点噪声）。

### 2.2 占据感知的 `spglib` 标准化与原胞投影
`spglib` 原生仅接受整数原子种类标签。为严防对称检测把“几何对称但化学占据不同”的亚晶格误判为同一轨道：
1. 将每个晶位的占据向量 $\mathbf{p}_i$ 按 `1e-3` 精度量化后哈希为**虚拟化学种类整数 ID（Virtual Species Type）**；
2. 调用 `spglib.get_symmetry_dataset(..., symprec=1e-2, angle_tolerance=5.0)` 获取国际表标准设定下的空间群编号 `sg_number`（`1..230`）、惯用标准胞 $L_{\text{conv}}$ 及规范中心化变换 $P$；
3. 由 $L_{\text{prim}} = P^\top L_{\text{conv}}$ 导出唯一标准原胞基矢，并对 Gram 矩阵执行空间群点群 $\mathcal{G}_0$ 的 **Reynolds 算子度规投影**：
   $$\bar{G} = \frac{1}{|\mathcal{G}_0|} \sum_{g \in \mathcal{G}_0} R_g^\top G R_g \in \text{SPD}(3)$$
   同时在三维环面 $\mathbb{T}^3$ 上（处理跨 $0/1$ 周期边界缠绕后）将分数坐标正交投影至对应 Wyckoff 位置的精确线性对称子空间，彻底消除 `1e-2` 对称容差残留的几何微扰噪声。

### 2.3 空间群轨道占据不变性验证与子群降阶
对导出的原胞空间群操作集 $\mathcal{G}$，由分数坐标映射确定每个操作 $g \in \mathcal{G}$ 诱导的晶位置换 $\pi_g \in S_N$，逐轨道检验**统计占据对称不变性**：
$$\max_{g \in \mathcal{G}} \max_{1 \le i \le N} \|\mathbf{p}_{\pi_g(i)} - \mathbf{p}_i\|_\infty \le 10^{-3}$$
* 若严格成立，直接输出该空间群与对应 `orbit_ids`、`site_pg_ids`、`wyckoff_dims`；
* 若原始实验 CIF 头部声明了高对称母相空间群（如无序态 $Pm\bar{3}m$），但原子坐标表中给出了局部有序化的不等占据率（违反母群轨道对称性），流水线自动筛选满足 $\|\mathbf{p}_{\pi_g(i)} - \mathbf{p}_i\|_\infty \le 10^{-3}$ 的对称操作子集 $\mathcal{H} = \{g \in \mathcal{G} : \mathbf{p} \circ \pi_g = \mathbf{p}\}$，由 `spglib` 重新标准化到该精确对称子群，并附加软标记 `subgroup_symmetry_demoted`。

---

## 3. Stage 3 — 跨数据库 DFT 化学势与 Hubbard-$U$ 统一校准

不同 DFT 数据源在赝势版本（VASP PAW `PBE.52` vs `PBE.54` vs QE `SSSP`）、平面波截断能、气体分子/阴离子参考修正及 GGA/GGA+$U$ 混合策略上的差异，主要体现为**与组成呈线性的元素有效化学势偏移**以及**特定过渡金属配位环境下的 Hubbard-$U$ 能量台阶**。

### 3.1 以 `MP2020` 为热力学零点的锚点回归模型

以 `Materials Project MP2020` 为全局参考系（$s_0 = \text{mp2020}$）。对每一个待校准 DFT 数据源（或同一源内的不同泛函通道，如 `alexandria_pbe`、`alexandria_pbesol`、`alexandria_scan`、`oqmd_pbe`、`aflow_pbe`、`jarvis_optb88vdw`）记为通道 $s$：

1. **构建跨库同构锚点集 $\mathcal{A}_s$**：通过 Stage 4 的纯几何拓扑匹配（不依赖能量），提取同时存在于通道 $s$ 与 `MP2020`、且磁矩密度差异 $\le 0.02\;\mu_{\text{B}}/\text{\AA}^3$ 的完全有序同构晶相锚点对 $(x^{(s)}, x^{(s_0)}) \in \mathcal{A}_s$；
2. **拟合化学势与 $+U$ 桥接参数**：定义 `MP2020Compatibility` 涵盖的 8 类过渡金属氧化物/氟化物 $+U$ 指示特征 $\mathbb{I}_m(x) \in \{0, 1\}$（$m \in \mathcal{M}_U = \{\text{Co, Cr, Fe, Mn, Mo, Ni, V, W}\} \times \{\text{O/F 配位}\}$）。在锚点集 $\mathcal{A}_s$ 上最小化 Huber 鲁棒回归损失（抑制少数收敛到不同自旋激发态的离群点）：
   $$\min_{\{\hat{\mu}_Z^{(s)}\},\; \{\hat{\delta}_{U,m}^{(s)}\}} \sum_{(x^{(s)}, x^{(s_0)}) \in \mathcal{A}_s} \mathcal{L}_{\text{Huber},\;\eta}\!\left(e_{\text{tot}}^{\text{raw},(s)}(x) - \sum_{Z=1}^{118} c_Z(x)\,\hat{\mu}_Z^{(s)} + \sum_{m \in \mathcal{M}_U} \mathbb{I}_m(x)\, c_m(x)\,\hat{\delta}_{U,m}^{(s)} - e_{\text{form}}^{(s_0)}(x)\right) + \lambda \sum_{Z=1}^{118} \left(\hat{\mu}_Z^{(s)} - e_{\text{elem}}^{\text{raw},(s)}(Z)\right)^2$$
   其中 $\eta = 0.03\;\text{eV/atom}$ 为 Huber 线性/二次切换阈值，$\lambda = 10^{-4}$ 为弱先验正则项（保证稀有惰性气体等低样本元素平滑退化回该源自身的基态单质能量 $e_{\text{elem}}^{\text{raw},(s)}(Z)$）。
3. **计算校准生成焓**：对通道 $s$ 的任意晶体 $x$，校准生成焓为
   $$e_{\text{form}}^{\text{cal},(s)}(x) = e_{\text{tot}}^{\text{raw},(s)}(x) - \sum_{Z=1}^{118} c_Z(x)\,\hat{\mu}_Z^{(s)} + \sum_{m \in \mathcal{M}_U} \mathbb{I}_m(x)\, c_m(x)\,\hat{\delta}_{U,m}^{(s)}$$

### 3.2 118 元素显式闭合单纯形凸包构建（Closed-Simplex Convex Hull）

将所有数据源校准后的 $e_{\text{form}}^{\text{cal}}$ 汇入全局热力学相图求算 $e_{\text{hull}}$ 时，必须严防某个子化学体系因缺失单质端点记录而导致凸包在单纯形边界“开口外推”：

* **强制注入单质零点终端顶点**：对全部 $Z \in \{1, \dots, 118\}$，在凸包求解器中显式注入生成焓严格为 $e_{\text{form}}(Z) = 0.0\;\text{eV/atom}$ 的纯元素终端锚点顶点；
* 若某数据源计算了某元素的亚稳单质同素异形体且校准后出现微弱负值（$e_{\text{form}}^{\text{cal}}(Z_{\text{polymorph}}) = -\epsilon < 0$），则将该元素的所有化合物参考基线同步平移 $+\epsilon$，严格保证任意纯元素基态满足 $\min_{\text{polymorph}} e_{\text{form}}^{\text{cal}}(Z) \equiv 0$；
* 对任一组成向量 $\mathbf{c}(x) \in \Delta^{|\mathcal{E}|-1}$，通过闭合单纯形线性规划（或 `pymatgen.analysis.phase_diagram.PhaseDiagram`）精确求解凸包下包络面：
  $$e_{\text{hull}}(x) = e_{\text{form}}^{\text{cal}}(x) - \min_{\mathbf{w} \ge \mathbf{0},\; \sum_k w_k \mathbf{c}_k = \mathbf{c}(x),\; \sum_k w_k = 1} \sum_k w_k\, e_{\text{form}}^{\text{cal}}(x_k)$$

校准质量门禁：要求各主流 PBE/PBE+$U$ 数据源（`Alexandria`、`GNoME`、`WBM`、`OQMD`、`AFLOW`）与 `MP2020` 在留出验证锚点上的校准后平均绝对误差（MAE）$\le 15\;\text{meV/atom}$，否则在 `report.md` 触发质控告警。

---

## 4. Stage 4 — 两阶段可扩展 3D 多晶型拓扑去重（`500 万` 规模线性分桶）

在 $M \approx 5 \times 10^6 \sim 10^7$ 规模下，全量两两调用三维结构匹配器需执行 $\binom{M}{2} > 10^{13}$ 次比对，计算上完全不可行。ChemDB 采用 **“$O(M)$ 对称-组成精确预分桶 + 桶内无序感知三维几何匹配”** 的两阶段架构：

### 4.1 Stage 4a — 确定性对称-组成哈希分桶（$O(M)$ Pre-Bucketing）

每一条经 Stage 2 标准化的原胞记录直接生成四元粗分桶键：
$$\texttt{bucket\_key} = \big(\texttt{chemsys},\; \texttt{formula\_key\_6dp},\; \texttt{sg\_number},\; \texttt{wyckoff\_multiplicity\_tuple}\big)$$
其中 `wyckoff_multiplicity_tuple` 为原胞内各对称轨道长度的升序整数元组（例如 `(1, 1, 3)`）。

* **跨容差边界保护（Dual-Symprec Union）**：极少数处于 `symprec = 1e-2` 临界微畸变边界的同一晶相可能在一个源中被判为正交群、在另一源中被判为四方超群。为此，Stage 4a 额外在宽容度 `symprec = 5e-2` 下计算一次主超群编号 `sg_number_coarse`，以并查集（Union-Find）将同一 `(chemsys, formula_key_6dp)` 下共享 `sg_number` 或 `sg_number_coarse` 的桶连通合并；
* **降维效果**：将 $10^{13}$ 量级的全局对数压缩至约 $3.5 \times 10^6$ 个相互独立的微桶，绝大多数桶大小仅为 $1 \sim 30$，天然支持多核无锁并行（Embarrassingly Parallel）。

### 4.2 Stage 4b — 扩展 VCA 占据距离的 `StructureMatcher` 拓扑等价判定

在每个独立微桶内部，运行三维周期晶格与坐标仿射匹配：
1. **几何匹配准则**：采用 `pymatgen.analysis.structure_matcher.StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)`，允许不同泛函（如 PBE 膨胀 vs PBEsol/实验收缩）引起的各向同性体积缩放及微小的内部坐标弛豫差异；
2. **统计无序占据 $L_1$ 匹配扩展（VCA Occupancy Metric）**：对于含分数占据或空位无序的晶体，几何晶位双射 $\sigma: \{1,\dots,N\} \to \{1,\dots,N\}$ 成立的同时，每一对匹配晶位必须额外满足 `119` 维化学-空位单纯形上的 $L_1$ 距离约束：
   $$\max_{1 \le i \le N} \|\mathbf{p}_i - \mathbf{p}'_{\sigma(i)}\|_1 = \max_{1 \le i \le N} \sum_{z=0}^{118} \big|p_{i,z} - p'_{\sigma(i),z}\big| \le 0.05$$
   该阈值允许实验衍射精修对同一固溶体组成存在 $\pm 2.5\%$ 以内的占据率测定误差，同时严格区分不同掺杂浓度梯度（如 $\text{Ba}_{0.7}\text{Sr}_{0.3}\text{TiO}_3$ 与 $\text{Ba}_{0.5}\text{Sr}_{0.5}\text{TiO}_3$ 绝不会被误合并）。
3. **生成 `structure_key` 与 `structure_consensus.parquet`**：
   桶内匹配图的每个连通分量代表一个独立三维多晶型，以其确定性代表构型（按第 3 节源优先级选取）的规范指纹计算 `structure_key = "ck_" + sha1(...)[:16]`，回填至 `structures.parquet`，并按等价类汇总输出 `structure_consensus.parquet`（当组内校准能量极差 $> 50\;\text{meV/atom}$ 或体积相对极差 $> 6\%$ 时自动置 `conflict_flag = True`）。

---

## 5. Stage 5 — 零泄漏基准切分规程（Zero-Leakage `S.U.N.` Splits）

### 5.1 为什么跨库拼接后的随机行切分会导致严重数据泄漏？

在多源融合语料中，同一个晶体多晶型往往同时出现在 `MP2020`、`Alexandria`、`OQMD`、`WBM` 与 `COD` 中（仅晶格常数相差 $0.5\% \sim 1.5\%$）。若对合并后的行做随机切分（Random Row Split）：
* 同一晶相的 `Alexandria` 记录落入 `train`，而其 `MP2020` 或 `WBM` 复本落入 `val` / `test`；
* 生成模型只需“记忆并轻微扰动训练集晶相”，在测试集评测 **S.U.N.（Stability, Uniqueness, Novelty）** 时就会错误地将训练集已见多晶型判定为“相对测试集参考库的新颖发现（Novel）”或虚高性质预测精度；
* 若进一步混入 Tier 3 弛豫轨迹（`OMat24` / `MPtrj`），同一母相的中间弛豫帧与终点极小值跨集分布更会造成近 `100%` 的几何记忆泄漏。

### 5.2 ChemDB 双轨强制防泄漏切分协议

ChemDB 在导出 `structures.parquet` 与 `export_csr_v4.pt`（`split_id` 字段）时，强制实施以下两级原子分组切分：

1. **多晶型等价类分组切分（`split_by_structure_key` — 分布内泛化基准 `train / val / id_test`）**：
   * 以 Stage 4 产出的三维多晶型键 **`structure_key` 为最小不可分割原子单元**；
   * 共享同一 `structure_key` 的所有 Tier 1 / Tier 2 上游记录，**以及** Tier 3 `trajectories/` 中所有满足 `parent_structure_key == structure_key` 的非平衡轨迹帧，必须 `100%` 绑定进入同一个切分子集；
   * 采用确定性哈希分桶 `uint64(sha256(structure_key)) % 1000`（默认 `train: 90%`, `val: 5%`, `id_test: 5%`），保证在新增上游数据源重新构建时，已有晶相的训练/测试归属保持稳定不变。
2. **留出化学体系切分（`split_by_chemsys` — 跨化学体系分布外基准 `ood_chemsys_test`）**：
   * 预先抽取一组完整的多元元素组合 `chemsys`（例如分层抽样留出 `2%` 的三元、四元及五元 `chemsys`）记为 $\mathcal{C}_{\text{OOD}}$；
   * 凡满足 `chemsys` $\in \mathcal{C}_{\text{OOD}}$ 的一切晶体（不论来自哪一数据源、处于哪一能量层级）整组划入 `ood_chemsys_test`（`split_id = 3`），从训练集中彻底移除该元素组合下的所有已知相，用于严苛检验晶体生成模型在新化学体系相图空间的真实从头发现（*ab initio* discovery）能力。
