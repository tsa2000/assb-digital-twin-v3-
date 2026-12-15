# ASSB Chemo-Mechanical Digital Twin — 2D FNO + Butler–Volmer DeepONet (v3.2)

Physics-grounded neural operator surrogate for coupled electro-chemo-mechanical degradation in all-solid-state battery (ASSB) composite cathodes (`NMC811 / Li6PS5Cl`), built on the finite-element formulation of **Taghikhani et al., *J. Mech. Phys. Solids* 198 (2025) 106060**.

- **Live App:** [digitalassb.streamlit.app](https://digitalassb.streamlit.app)
- **Solver Stack:** `Gmsh` conformal mesh + `FEniCSx` two-way coupled `AT-1` phase-field fracture + Eq. (37) dissipation correction + coupled `Butler–Volmer` electrochemistry (`Eqs. 38–40`)
- **Surrogate & UQ Stack:** `JAX/Flax` 2D Fourier Neural Operator (`1.81M` params) + `POD (12 modes) + Matérn-5/2 GPR` baseline + linear-output `ScalarDeepONet` (`50.3K` params) + **Split Conformalized MC Dropout (95% coverage)**
- **Deployment:** Pure-NumPy CPU inference (`~7.5 MB` total for FNO + DeepONet, sub-second inference, zero JAX/Flax runtime overhead on Streamlit Cloud)

## 1. Upgrade Summary (`v1` → `v3.2`)

| Component | `v1` (Initial Prototype) | `v3.2` (Current Production) |
|---|---|---|
| FEM Solver & Mesh | `scikit-fem` unstructured (~25K DOF) | `Gmsh` conformal 5-particle + separator mesh + `FEniCSx` (`Patch Test` error **`0.0132%`**) |
| Phase-Field Fracture | `AT-2` (no nucleation threshold) + `tanh` ROM | Two-way coupled `AT-1` + history field $H$ + Eq. (37) dissipation factor $15/(8\sqrt{2})$ + exact 3D plane-strain $\sigma_{zz}=\nu(\sigma_{xx}+\sigma_{yy})$ |
| Electrochemistry | Galvanostatic (`0.55 V` start offset: `~3.00 V`) | Coupled `Butler–Volmer` (`Eqs. 38–40`, exact $i_{\text{surf}} = F\bar{j}_s$, 400-step Backward Euler): **`3.583 V`** start, **`4.200 V`** cutoff |
| Spatial Surrogate | `1D FNO` (`vm R²=0.944`, `ξ R²=0.965`, `σ_xx R²=0.935`) | Geometry-aware **`2D FNO`** (`vm R²=0.997`, `ξ R²=0.999`, `σ_xx R²=0.996`) benchmarked against `POD+GPR` |
| Uncertainty Quantification | Uncalibrated `Raw MC Dropout` | **Split Conformalized MC Dropout** (`93.5%–96.7%` verified 95% test coverage) |
| Streamlit App | Linear `V–cap` placeholder, unrendered status badge, `std` scaling bug | Nonlinear `DeepONet` `V–cap` curve, Conformal Safety Banner, **Conformal Safe Operating Optimizer**, live `2D FNO` vs `POD+GPR` |

## 2. Physical Verification (`v3.2`)

### Conformal Mesh Patch Test (Exact Finite-Disk Analytical Solution: `+6.1249 MPa`)

| Mesh Level | Cells | FEniCSx Peak Stress (MPa) | Relative Error |
|---|---:|---:|---:|
| Coarse | 549 | `+6.1728` | `0.7824%` |
| Medium | 2,000 | `+6.1313` | `0.1044%` |
| Fine | 7,705 | `+6.1257` | **`0.0132%`** |

### Coupled Butler–Volmer Cell Capacities (`4.200 V` Cutoff)

| C-rate | `P = 0 MPa` | `P = 40 MPa` | Start Voltage (`0.10C`) | Cutoff Voltage |
|---|---:|---:|---:|---:|
| `0.02C` | `198.50 mAh/g` | `198.51 mAh/g` | — | `4.200 V` |
| `0.10C` | `142.79 mAh/g` | `142.60 mAh/g` | **`3.583 V`** | `4.200 V` |
| `0.50C` | `34.59 mAh/g` | `34.61 mAh/g` | — | `4.200 V` |

## 3. Surrogate & Uncertainty Benchmarks (`v3.2`)

### Spatial Fields (`80×64` Grid, `N_test = 36`, Including Exterior `45 MPa` Extrapolation)

| Split | Model | `von Mises` (`Rel-L2` / Peak MAE / $R^2$) | `Damage ξ` (`Rel-L2` / Peak MAE / $R^2$) | `σ_xx` (`Rel-L2` / Peak MAE / $R^2$) |
|---|---|---|---|---|
| **All Test (`N=36`)** | `POD (12) + Matérn GPR` (`10.8 s`) | `4.10%` / `3.33 MPa` / `0.9951` | `4.04%` / `0.0116` / `0.9982` | `3.37%` / `3.60 MPa` / `0.9969` |
| **All Test (`N=36`)** | **`JAX 2D FNO`** (`54.1 s`, `0.82 ms` inf) | **`3.12%`** / **`1.74 MPa`** / **`0.9972`** | **`3.46%`** / **`0.0042`** / **`0.9987`** | `3.90%` / **`1.43 MPa`** / `0.9958` |
| **Exterior (`45 MPa`)** | `POD (12) + Matérn GPR` | `5.55%` / `6.82 MPa` / `0.9893` | `5.73%` / `0.0281` / `0.9963` | `3.53%` / `6.64 MPa` / `0.9911` |
| **Exterior (`45 MPa`)** | **`JAX 2D FNO`** | **`3.36%`** / **`2.30 MPa`** / **`0.9961`** | **`4.17%`** / **`0.0065`** / **`0.9980`** | `3.67%` / **`1.84 MPa`** / `0.9903` |

<img src="figures/v3_2_hq_fields_45MPa.png" width="100%" />

### Split Conformalized MC Dropout Calibration (Target = `95%` Coverage)

| Model / Output | Test Accuracy | Raw MC `95%` Cov. | Conformal `95%` Cov. | Calibrated `q95` |
|---|---:|---:|---:|---:|
| `2D FNO` — `von Mises (MPa)` | `3.12%` Rel-L2 | `94.1%` | **`94.3%`** | `1.99` |
| `2D FNO` — `Damage ξ (-)` | `3.46%` Rel-L2 | `98.4%` | **`93.5%`** | `1.26` |
| `2D FNO` — `σ_xx (MPa)` | `3.90%` Rel-L2 | `97.3%` | **`93.6%`** | `1.43` |
| `ScalarDeepONet` — `V_cell` (`N=540`) | **`3.37 mV`** MAE ($R^2=0.9991$) | `99.4%` | **`95.4%`** | `0.99` |
| `ScalarDeepONet` — `Capacity` (`N=540`) | **`0.52 mAh/g`** MAE ($R^2=0.9998$) | `100.0%` | **`96.7%`** | `0.46` |

<img src="figures/v3_bv_and_uq.png" width="100%" />

## 4. Extended Investigations (`v3.3`)

### 4.1 Stack Pressure Mechanics (`0 → 45 MPa`, `τ = 1.0`): Tensile Suppression vs. Deviatoric Shear
Comparing two strain-energy decompositions in `FEniCSx AT-1` explains why external stack pressure exhibits a non-monotonic trade-off under shear-active fracture models:
- **Mode-I Tensile-Gated ($I_1^+ + H(I_1)J_2$)**: Damaged area (`ξ > 0.5`) drops monotonically from **`8.95%`** (`0 MPa`) to **`7.21%`** (`45 MPa`) — a **`-19.4%`** reduction — while effective interfacial conductance `g_iface` improves monotonically from **`0.543`** to **`0.633`**.
- **Amor Split ($I_1^+ + J_2$)**: Damaged area dips from **`9.98%`** (`0 MPa`) to an optimal minimum of **`9.92%`** across **`5–15 MPa`** (peak `g_iface = 0.466` at `10 MPa`), then rises to **`10.47%`** (`g_iface = 0.450`) at `45 MPa` as compressive shear drives deviatoric cracking.

<img src="figures/v3_pressure_tradeoff.png" width="100%" />

### 4.2 Zero-Shot Microstructure Stress Test (`25` Geometries) & OOD UQ Detection
To test the data-scaling boundary of fixed-grid Fourier operators on unseen particle layouts, we generated `25` randomized 4–6 particle microstructures (`20` train / `2` val / `3` unseen test, `150` coupled `FEniCSx` solves) and trained a `3.22M`-parameter `MultiGeoFNO2d`:
- **Result (Honest Negative Finding)**: With only `20` training geometries, `MultiGeoFNO2d` severely overfit (`Rel-L2 = 105.2%` on `vm`, `106.8%` on `xi`, `98.8%` on `sxx`; $R^2 < 0$, worse than `POD+GPR` at `62.4%–84.7%`). That experimental bundle is **deliberately excluded** from the production Streamlit app.
- **Conformal UQ Verification under OOD Failure**: While uncalibrated `Raw MC Dropout` was severely overconfident on unseen geometries (`29.6%` coverage on `vm`, `29.2%` on `xi`, `75.4%` on `sxx`), **Split Conformal Calibration** automatically inflated `q95` (`20.36`, `29.54`, `3.65`) and restored true coverage to **`98.7%`**, **`97.0%`**, and **`94.7%`**, confirming that the UQ layer reliably flags out-of-distribution structural failure.

## 5. Documented Scope & `v4` Roadmap

| Current Scope (`v3.2`) | Physical / Modeling Boundary | Planned Upgrade (`v4` & HPC) |
|---|---|---|
| Lumped Butler–Volmer ODE (`Eqs. 38–40`) | No spatial Li gradient $c(\mathbf{x}, t)$ or crack-blocked ionic conduction; under-predicts capacity at `0.50C` (`34.6` vs. `~125 mAh/g` in Fig. 7) and pressure–capacity coupling (Fig. 10) | **`v4` (Colab-feasible):** Full 4-field `FEniCSx` coupling ($\mathbf{u}, \xi, c, \Phi_{\text{el}}$, `Eqs. 19–26`) + 4-channel `2D FNO` (`vm, xi, sxx, c_Li`) |
| Fixed electrolyte (`LPSC`) & $\mathcal{G}_{c,\text{iface}} = 1.0\,\text{J/m}^2$ | Evaluates operating parameters `(P, C-rate, τ)` only | **`v4` (Colab-feasible):** Material-design surrogate spanning `LPSC` vs. `LLZO` (`Fig. 11`) and interfacial toughness $\mathcal{G}_{c,\text{iface}} \in [0.2, 2.0]\,\text{J/m}^2$ (`Fig. 12`) |
| 2D 5-particle cathode ($\ell_{\text{num}} = 1.0\,\mu\text{m}$), single charge | Simplified geometry vs. 3.5M-DOF SEM mesh ($\ell_0 = 0.1\,\mu\text{m}$); single half-cycle; `20` random geometries insufficient for zero-shot fracture (§4.2) | **HPC Roadmap:** Multi-cycle charge/discharge (`Fig. 13`), porous 3D SEM microstructures (`Fig. 14`), and `1,000+` geometry `GNO` / `Geo-FNO` |

## 6. Repository Structure & Running Locally

```text
assb-digital-twin-v3-/
├── app.py                        # Streamlit Digital Twin v3.2 (pure-NumPy CPU engine)
├── requirements.txt              # Lightweight CPU dependencies (no JAX/Flax required)
├── README.md
└── models/
    ├── fno2d_bundle_v3.pkl       # Required (7.33 MB) — 2D FNO weights + Conformal q95
    ├── don_bv_bundle_v3.pkl      # Required (0.20 MB) — Butler-Volmer ScalarDeepONet + q95
    └── pod_gpr_bundle_v3.pkl     # Optional (5.24 MB) — Live POD+GPR comparison tab
└── figures/                      # High-resolution 300-DPI validation figures
    ├── v3_2_hq_fields_45MPa.png
    ├── v3_bv_and_uq.png
    └── v3_pressure_tradeoff.png
```

Run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 7. Citation

If referencing the underlying coupled electro-chemo-mechanical formulation, please cite:

> Taghikhani, K., Huber, W., Weddle, P.J., Asle Zaeem, M., Berger, J.R., Kee, R.J.
> "Modeling coupled electro-chemo-mechanical phenomena within all-solid-state battery composite cathodes."
> *Journal of the Mechanics and Physics of Solids*, 198 (2025), 106060.

This repository is an independent SciML surrogate-modeling study and is not affiliated with the original authors.
