# 数据规范（Schema）

ChemDB 采用**长表**（long format）：每一行是一次“化合物 × 性质 × 条件”的测量。

## 输出文件

| 文件 | 内容 |
|---|---|
| `measurements.csv` | 通过清洗的逐条测量记录（含质量标记 `flags`） |
| `rejects.csv` | 被硬规则拒绝的记录及原因 `reason` / `detail` |
| `consensus.csv` | 按 `formula_key × property × 温度桶` 聚合后的共识值 |
| `report.md` | 质控报告：接收率、拒绝原因、标记统计、冲突 Top 列表 |
| `build_info.json` | 版本、构建时间、每个源文件的 URL 与 sha256、许可证与引用 |

## `measurements.csv` 字段

| 字段 | 含义 |
|---|---|
| `record_id` | 稳定 12 位十六进制 ID：`sha1(source\|source_record_id\|property)` |
| `source` / `source_record_id` | 来源数据集与其内部行号 |
| `formula_raw` | 来源中的原始化学式 |
| `formula` | 规范化可读化学式（整数组成按最大公约数约简） |
| `formula_key` | 基于原子分数的尺度无关身份键（`Li7.0Bi1.0O6.0` ≡ `Li7BiO6`） |
| `chemsys` | 按字母排序的元素体系，如 `Cl-Li-Zr` |
| `n_elements` | 元素种数 |
| `mobile_ion` | 传导离子（来源给定或按 Li→Na→K→Mg… 推断） |
| `property` / `value` / `unit` | 性质名、换算到规范单位后的数值、规范单位 |
| `log10_value` | 对数尺度性质（电导率）的 log10 值 |
| `censor` | 来源中的不等号限定：`<`、`>`、`~` 或空 |
| `temperature_K` / `is_room_temperature` | 测量温度（K）；是否落在 288.15–308.15 K |
| `material_family` | 来源给出的结构/化学家族标签 |
| `phase_state` | `crystalline` / `amorphous` / `unknown` |
| `space_group` / `space_group_number` | 去空格的 Hermann–Mauguin 符号与 1–230 编号 |
| `structure_ref` | 结构文件指针（如 `obelix:<ID>`） |
| `external_ids` | 交叉引用，如 `icsd:155950;liion:12;laskowski:3` |
| `doi` | 规范化（小写、去前缀）的原始文献 DOI |
| `flags` | 分号分隔的质量标记，见 [cleaning-rules.md](cleaning-rules.md) |
| `notes` | 来源备注 |

## 支持的性质

| `property` | 规范单位 | 对数尺度 | 合理范围 |
|---|---|---|---|
| `ionic_conductivity` | S/cm | 是 | 1e-20 – 10 |
| `ionic_conductivity_total` | S/cm | 是 | 1e-20 – 10 |
| `ionic_conductivity_bulk` | S/cm | 是 | 1e-20 – 10 |
| `activation_energy` | eV | 否 | 0 – 3 |

新增性质：在 `src/chemdb/schema.py` 的 `PROPERTIES` 中登记，并在 `clean._convert` 中添加单位换算。

## `consensus.csv` 字段

| 字段 | 含义 |
|---|---|
| `temperature_bucket` | 室温测量统一归入 `RT`，其余按 1 K 取整（如 `473K`） |
| `phase_state` | `amorphous` 单独成组，不与同组成的晶态/未知物相合并（如 75Li₂S·25P₂S₅ 玻璃与晶态 Li₃PS₄） |
| `value_median` / `log10_median` | 中位数（对数性质在 log10 空间取中位数） |
| `log10_min` / `log10_max` / `log10_spread` | 未删失值的范围与跨度 |
| `n_measurements` / `n_sources` / `sources` | 测量条数、来源数据集数、来源列表 |
| `n_dois` | 不同原始文献数，比 `n_sources` 更能反映独立证据的数量 |
| `censored_only` | 组内只有 `<1e-10` 这类删失值 |
| `conflict` | 跨度大于阈值（默认 1 个数量级） |
| `dois` / `record_ids` | 组内全部文献与记录 ID，便于回溯 |
