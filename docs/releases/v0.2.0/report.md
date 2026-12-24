# ChemDB v0.2.0 Crystal & Disordered Structure Quality-Control Report

## 1. Row Conservation & Per-Source Summary

- **Raw ingested records**: `1,475,425`
- **Accepted standardized structures**: `1,449,952`
- **Rejected records (`structure_rejects.csv`)**: `25,473`
- **Conservation check (`accepted + rejected == raw`)**: `True`
- **Unique 3D polymorph groups (`structure_consensus.parquet`)**: `1,284,726`
- **Cross-source thermodynamic/volumetric conflicts flagged**: `41,627`
- **Substitutional disordered records**: `243`
- **Vacancy-disordered records**: `116`

| Source | Raw | Accepted | Rejected | Acceptance Rate |
|---|---:|---:|---:|---:|
| `alexandria` | 400,000 | 378,205 | 21,795 | 94.55% |
| `cod` | 555 | 391 | 164 | 70.45% |
| `gnome` | 554,054 | 553,960 | 94 | 99.98% |
| `jarvis_dft` | 75,993 | 75,011 | 982 | 98.71% |
| `mc3d` | 33,142 | 33,107 | 35 | 99.89% |
| `mp2020` | 154,718 | 152,998 | 1,720 | 98.89% |
| `wbm` | 256,963 | 256,280 | 683 | 99.73% |

## 2. Stage-1 Deterministic Reject Code Breakdown

| Reject Code | Count |
|---|---:|
| `exact_upstream_duplicate` | 23,283 |
| `density_out_of_bounds` | 1,868 |
| `non_spd_lattice` | 140 |
| `interatomic_collision` | 79 |
| `organic_molecular_crystal` | 54 |
| `unparseable_structure` | 45 |
| `occupancy_overfull` | 4 |

## 3. Stage-3 `MP2020` Thermodynamic Calibration Diagnostics

| Channel | Mode | Anchors | Val Anchors | Full MAE (meV/at) | Val MAE (meV/at) | Gate (`<= 15 meV`) |
|---|---|---:|---:|---:|---:|---|
| `alexandria::PBE` | `e_form_shift` | 4,281 | 428 | 15.01 | 17.06 | WARN |
| `alexandria::PBEsol` | `e_form_shift` | 10,299 | 1,030 | 35.70 | 35.19 | WARN |
| `gnome::PBE+U` | `e_form_shift` | 2 | 0 | 0.00 | N/A | PASS |
| `jarvis_dft::OptB88vdW` | `e_form_shift` | 52,361 | 5,236 | 49.40 | 51.54 | WARN |
| `mc3d::PBEsol` | `e_tot_ref` | 27,629 | 2,763 | 49.45 | 49.41 | WARN |
| `mp2020` | `reference` | 0 | 0 | 0.00 | 0.00 | PASS |
| `wbm::PBE+U` | `e_form_shift` | 10,822 | 1,082 | 10.12 | 10.45 | PASS |

> **QC Warning**: Channel `alexandria::PBE` anchor MAE exceeded `15.0 meV/atom` (full=15.01, val=17.06).
> **QC Warning**: Channel `alexandria::PBEsol` anchor MAE exceeded `15.0 meV/atom` (full=35.70, val=35.19).
> **QC Warning**: Channel `jarvis_dft::OptB88vdW` anchor MAE exceeded `15.0 meV/atom` (full=49.40, val=51.54).
> **QC Warning**: Channel `mc3d::PBEsol` anchor MAE exceeded `15.0 meV/atom` (full=49.45, val=49.41).

## 4. Structure Tiers & Zero-Leakage S.U.N. Splits

| Tier | Count |
|---|---:|
| `tier1_equilibrium` | 1,021,036 |
| `tier1_high_hull_anchor` | 428,525 |
| `tier2_exp_disordered` | 391 |

| Split ID | Split Name | Records |
|---:|---|---:|
| `0` | `train` | 1,280,439 |
| `1` | `val` | 71,738 |
| `2` | `id_test` | 70,963 |
| `3` | `ood_chemsys_test` | 26,812 |

## 5. Zero-Copy `export_csr_v4.pt` Compilation Summary

- **Exported crystals (`M`)**: `1,341,543`
- **Total primitive sites (`S_tot`)**: `21,173,723`
- **Total non-zero occupancy entries (`K_tot`)**: `21,175,464`
