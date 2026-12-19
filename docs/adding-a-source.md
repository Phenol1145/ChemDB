# 新增数据源（Adding a Source）

## 方式一：一次性清洗自己的 CSV（无需写代码）

写一个 JSON 映射文件，字段见 `chemdb.sources.generic.CsvMapping`：

```json
{
  "formula_col": "composition",
  "value_col": "Ea",
  "property": "activation_energy",
  "unit_col": "Ea unit",
  "temperature_col": null,
  "id_col": "sample",
  "doi_col": "ref",
  "mobile_ion": "Li"
}
```

```bash
chemdb ingest my_table.csv --mapping my_mapping.json --name mylab --out-dir data/processed/mylab
```

`unit` 可写常量（如 `"mS/cm"`），也可用 `unit_col` 逐行指定；`temperature_unit` 可为 `K` / `C` / `F`。

## 方式二：注册为内置数据源

1. 新建 `src/chemdb/sources/<name>.py`，实现 `load(raw_dir) -> DataFrame`，输出列必须等于 `chemdb.schema.STAGED_COLUMNS`。
2. 定义 `SOURCE = Source(...)`：
   * `files` 中的 URL **固定到具体 commit 或版本号**，并填写 `sha256`（`shasum -a 256 <file>`）；
   * 如实填写 `license`；没有明确开放许可证时设 `redistributable=False`。
3. 在 `src/chemdb/sources/__init__.py` 的 `REGISTRY` 中登记。
4. 在 `tests/fixtures/<name>/` 放少量样例（优先用合成数据），在 `tests/test_clean.py` 中补充断言。
5. 运行 `pytest -m "not network"` 和 `pytest -m network`。

### 候选数据源

| 数据源 | 状态 | 说明 |
|---|---|---|
| OBELiX | ✅ 已接入 | CC BY 4.0 |
| Liverpool Ionics Dataset | ✅ 已接入 | 未声明许可证，只在本地构建 |
| Laskowski et al. 2023（EES） | 🚧 计划中 | 数据来自 SI 的 PDF 表格，需要做解析质检 |
| DDSE / DigBat | 🚧 计划中 | 需确认导出接口与许可证 |
| PEDatamine（聚合物电解质） | 🚧 计划中 | 需扩展聚合物/盐浓度字段 |
