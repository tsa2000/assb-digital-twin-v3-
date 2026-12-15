"""
ASSB Chemo-Mechanical Digital Twin (v3.2)
-----------------------------------------
Pure-NumPy CPU deployment of the JAX/Flax 2D Fourier Neural Operator (FNO2d)
and Butler-Volmer ScalarDeepONet surrogates with Split Conformalized MC Dropout
uncertainty quantification, grounded in:
    Taghikhani et al., J. Mech. Phys. Solids 198 (2025) 106060.

Expected model bundles in ./models/ (or ./):
    - fno2d_bundle_v3.pkl   (required, ~7.3 MB)
    - don_bv_bundle_v3.pkl  (required, ~0.2 MB)
    - pod_gpr_bundle_v3.pkl (optional, ~5.2 MB; enables live 2D FNO vs POD+GPR tab)
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ASSB Digital Twin v3.2",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    .main-title {
        font-size: 27px; font-weight: 700;
        color: #58a6ff; text-align: center; margin-bottom: 2px;
    }
    .sub-title {
        font-size: 12.5px; color: #8b949e;
        text-align: center; margin-bottom: 10px;
    }
    .badge-row { text-align: center; margin-bottom: 10px; }
    .r2-badge {
        background: #0d2818; border: 1px solid #2ea043;
        border-radius: 6px; padding: 3px 9px;
        font-size: 11px; color: #3fb950; display: inline-block; margin: 2px 3px;
        font-family: monospace;
    }
    .info-badge {
        background: #0c2340; border: 1px solid #388bfd;
        border-radius: 6px; padding: 3px 9px;
        font-size: 11px; color: #79c0ff; display: inline-block; margin: 2px 3px;
        font-family: monospace;
    }
    .extrap-badge {
        background: #2d1b00; border: 1px solid #d29922;
        border-radius: 6px; padding: 4px 10px;
        font-size: 11.5px; color: #e3b341; display: inline-block; margin-top: 4px;
    }
    .metric-card {
        background: #161b22; border: 1px solid #30363d;
        border-top: 3px solid #58a6ff;
        border-radius: 10px; padding: 12px 10px; text-align: center;
    }
    .metric-value { font-size: 22px; font-weight: 700; color: #f0f6fc; }
    .metric-label { font-size: 11.5px; color: #8b949e; margin-top: 3px; }
    .metric-unc   { font-size: 11px; color: #e3b341; margin-top: 3px; font-family: monospace; }
    .status-banner {
        border-radius: 10px; padding: 10px 16px; margin-bottom: 12px;
        display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 8px;
    }
    .status-safe { background: rgba(46,160,67,0.14); border: 1px solid #2ea043; color: #3fb950; }
    .status-warn { background: rgba(210,153,34,0.14); border: 1px solid #d29922; color: #e3b341; }
    .status-crit { background: rgba(248,81,73,0.14); border: 1px solid #f85149; color: #ff7b72; }
    .section-title {
        font-size: 16px; font-weight: 600;
        color: #58a6ff; margin: 14px 0 6px 0;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ── Physical Geometry (Taghikhani et al. 2025, 5-particle cathode + separator) ─
L_REF_UM = 40.0  # 40 um composite cathode length; separator spans [-10, 0] um
PARTICLES = [
    {"cx": 0.28, "cy": 0.28, "R": 0.15},
    {"cx": 0.72, "cy": 0.20, "R": 0.20},
    {"cx": 0.80, "cy": 0.70, "R": 0.17},
    {"cx": 0.28, "cy": 0.75, "R": 0.18},
    {"cx": 0.55, "cy": 0.48, "R": 0.10},
]

# Verified v3.3 Stage 1 Stack Pressure Trade-off data (0-45 MPa, FEniCSx AT-1)
V33_PRESSURE_SWEEP = {
    "P_MPa": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45],
    "amor_crack_pct": [9.98, 9.92, 9.92, 9.92, 9.99, 10.04, 10.12, 10.27, 10.38, 10.47],
    "mode1_crack_pct": [8.95, 8.71, 8.43, 8.27, 8.11, 7.97, 7.89, 7.66, 7.40, 7.21],
    "amor_g_iface": [0.464, 0.465, 0.466, 0.465, 0.463, 0.461, 0.459, 0.455, 0.452, 0.450],
    "mode1_g_iface": [0.543, 0.555, 0.568, 0.577, 0.586, 0.594, 0.600, 0.611, 0.623, 0.633],
}


# Explicit dark-starting colorscales (avoids Plotly 7.x Inferno/Magma zero-value tint artifact)
DAMAGE_SCALE = [
    [0.00, "#0b0d17"],
    [0.20, "#3b0f70"],
    [0.45, "#8c2981"],
    [0.70, "#de4968"],
    [0.88, "#fe9f6d"],
    [1.00, "#fcfdbf"],
]
UQ_SCALE = [
    [0.00, "#0b0d17"],
    [0.25, "#2c115f"],
    [0.50, "#721f81"],
    [0.75, "#f1605d"],
    [1.00, "#fcfdbf"],
]

# ── Pure-NumPy Surrogate Forward Passes (Exact Parity with JAX/Flax v3.2) ──────
def gelu_approx(x: np.ndarray) -> np.ndarray:
    """Flax default nn.gelu (tanh approximation)."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))


def fno2d_forward_np(
    params_root: Dict,
    x_param_norm: np.ndarray,
    static_geo: np.ndarray,
    cfg: Dict,
    training: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Exact NumPy forward pass for FNO2d (matches Flax v3.2 bit-for-bit up to fp32).
    x_param_norm: (B, 2) normalized [P_MPa, tau]
    static_geo:   (Nx, Ny, 4) [gx_n, gy_n, in_nmc, sdf]
    Returns:      (B, Nx, Ny, 3) normalized predictions
    """
    p = params_root["params"] if "params" in params_root else params_root
    B = x_param_norm.shape[0]
    Nx, Ny, _ = static_geo.shape
    pad = int(cfg["pad"])
    mx, my = int(cfg["modes_x"]), int(cfg["modes_y"])
    n_layers = int(cfg["n_layers"])
    drop_rate = float(cfg.get("dropout_rate", 0.05))

    p_bcast = np.broadcast_to(x_param_norm[:, None, None, :], (B, Nx, Ny, x_param_norm.shape[-1]))
    g_bcast = np.broadcast_to(static_geo[None, :, :, :], (B, Nx, Ny, static_geo.shape[-1]))
    x = np.concatenate([p_bcast, g_bcast], axis=-1).astype(np.float32)

    # Lifting layer
    x = x @ p["Dense_0"]["kernel"] + p["Dense_0"]["bias"]
    if pad > 0:
        x = np.pad(x, ((0, 0), (0, pad), (0, pad), (0, 0)), mode="constant")
    Nxp, Nyp = x.shape[1], x.shape[2]

    # Residual Spectral Convolution blocks
    for i in range(n_layers):
        blk = p[f"FNO2dBlock_{i}"]
        sc = blk["SpectralConv2d_0"]
        dn = blk["Dense_0"]

        x_ft = np.fft.rfft2(x, axes=(1, 2))
        out_ft = np.zeros((B, Nxp, Nyp // 2 + 1, x.shape[-1]), dtype=np.complex64)
        W1 = sc["W1_re"] + 1j * sc["W1_im"]
        W2 = sc["W2_re"] + 1j * sc["W2_im"]

        # BLAS-accelerated complex matmul (4-6x faster than 4D einsum on CPU)
        x1 = np.transpose(x_ft[:, :mx, :my, :], (1, 2, 0, 3))
        x2 = np.transpose(x_ft[:, -mx:, :my, :], (1, 2, 0, 3))
        w1_t = np.transpose(W1, (2, 3, 0, 1))
        w2_t = np.transpose(W2, (2, 3, 0, 1))
        out_ft[:, :mx, :my, :] = np.transpose(x1 @ w1_t, (2, 0, 1, 3))
        out_ft[:, -mx:, :my, :] = np.transpose(x2 @ w2_t, (2, 0, 1, 3))
        spec = np.fft.irfft2(out_ft, s=(Nxp, Nyp), axes=(1, 2)).astype(np.float32)

        lin = x @ dn["kernel"] + dn["bias"]
        h = gelu_approx(spec + lin)
        if training and drop_rate > 0.0:
            assert rng is not None
            keep = 1.0 - drop_rate
            mask = (rng.random(h.shape, dtype=np.float32) < keep).astype(np.float32) / keep
            h = h * mask
        x = x + h

    # Unpad & projection head
    x = x[:, :Nx, :Ny, :]
    x = gelu_approx(x @ p["Dense_1"]["kernel"] + p["Dense_1"]["bias"])
    out = x @ p["Dense_2"]["kernel"] + p["Dense_2"]["bias"]
    return out.astype(np.float32)


def don_forward_np(
    params_root: Dict,
    x_in_norm: np.ndarray,
    cfg: Dict,
    training: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Exact NumPy forward pass for linear-output ScalarDeepONet (4x128 GELU).
    x_in_norm: (B, 3) normalized [P_MPa, C_rate, tau]
    Returns:   (B, 2) normalized [V_cell, capacity]
    """
    p = params_root["params"] if "params" in params_root else params_root
    n_layers = int(cfg["n_layers"])
    drop_rate = float(cfg.get("dropout_rate", 0.15))

    x = x_in_norm.astype(np.float32)
    for i in range(n_layers):
        dn = p[f"Dense_{i}"]
        x = gelu_approx(x @ dn["kernel"] + dn["bias"])
        if training and drop_rate > 0.0:
            assert rng is not None
            keep = 1.0 - drop_rate
            mask = (rng.random(x.shape, dtype=np.float32) < keep).astype(np.float32) / keep
            x = x * mask
    out_dn = p[f"Dense_{n_layers}"]
    return (x @ out_dn["kernel"] + out_dn["bias"]).astype(np.float32)


# ── Model Loading ──────────────────────────────────────────────────────────────
def _resolve_bundle(filename: str) -> Optional[Path]:
    candidates = [
        Path("models") / filename,
        Path(filename),
        Path(__file__).resolve().parent / "models" / filename,
        Path(__file__).resolve().parent / filename,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


@st.cache_resource(show_spinner="Loading v3.2 surrogate bundles...")
def load_bundles() -> Tuple[Dict, Dict, Optional[Dict]]:
    fno_path = _resolve_bundle("fno2d_bundle_v3.pkl")
    don_path = _resolve_bundle("don_bv_bundle_v3.pkl")
    if fno_path is None or don_path is None:
        missing = [
            f for f, p in [("fno2d_bundle_v3.pkl", fno_path), ("don_bv_bundle_v3.pkl", don_path)] if p is None
        ]
        raise FileNotFoundError(
            f"Missing required model bundle(s): {', '.join(missing)}. "
            "Place them inside `models/` next to `app.py`."
        )

    with open(fno_path, "rb") as f:
        fno_b = pickle.load(f)
    with open(don_path, "rb") as f:
        don_b = pickle.load(f)

    pod_b = None
    pod_path = _resolve_bundle("pod_gpr_bundle_v3.pkl")
    if pod_path is not None:
        try:
            with open(pod_path, "rb") as f:
                pod_b = pickle.load(f)
        except Exception:
            pod_b = None  # Gracefully continue if scikit-learn is absent or incompatible

    return fno_b, don_b, pod_b


# ── High-Level Inference & Conformal UQ Helpers ────────────────────────────────
def predict_fields_fno(
    fno_b: Dict,
    P_mpa: float,
    tau: float,
    n_mc: int = 30,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Runs vectorized MC Dropout on 2D FNO and computes Split Conformal 95% intervals.
    Returns arrays of shape (Nx, Ny) in physical units: vm (MPa), xi (-), sxx (MPa).
    """
    in_min = np.asarray(fno_b["in_min"], dtype=np.float32)
    in_max = np.asarray(fno_b["in_max"], dtype=np.float32)
    y_min = np.asarray(fno_b["y_min"], dtype=np.float32)
    y_max = np.asarray(fno_b["y_max"], dtype=np.float32)
    q95 = np.asarray(fno_b["conformal_uq"]["q95"], dtype=np.float32)
    eps = np.asarray(fno_b["conformal_uq"]["eps"], dtype=np.float32)

    x_raw = np.array([[P_mpa, tau]], dtype=np.float32)
    x_norm = (x_raw - in_min) / np.maximum(in_max - in_min, 1e-12)

    # Deterministic point prediction + vectorized MC Dropout ensemble
    t0 = time.perf_counter()
    if n_mc <= 1:
        pred_n = fno2d_forward_np(fno_b["params"], x_norm, fno_b["static_geo"], fno_b["config"], training=False)
        pred_phys = pred_n[0] * (y_max - y_min) + y_min
        pred_phys[..., 1] = np.clip(pred_phys[..., 1], 0.0, 1.0)
        mean_phys = pred_phys
        std_phys = np.zeros_like(pred_phys)
    else:
        rng = np.random.default_rng(seed)
        x_rep = np.repeat(x_norm, n_mc, axis=0)
        mc_n = fno2d_forward_np(
            fno_b["params"], x_rep, fno_b["static_geo"], fno_b["config"], training=True, rng=rng
        )
        mc_phys = mc_n * (y_max - y_min) + y_min
        mc_phys[..., 1] = np.clip(mc_phys[..., 1], 0.0, 1.0)
        mean_phys = mc_phys.mean(axis=0)
        std_phys = mc_phys.std(axis=0)

    # Split Conformal 95% half-width: q95 * (mc_std + eps)
    conf95 = q95 * (std_phys + eps)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "vm_mean": mean_phys[..., 0],
        "vm_std": std_phys[..., 0],
        "vm_conf95": conf95[..., 0],
        "xi_mean": mean_phys[..., 1],
        "xi_std": std_phys[..., 1],
        "xi_conf95": conf95[..., 1],
        "sxx_mean": mean_phys[..., 2],
        "sxx_std": std_phys[..., 2],
        "sxx_conf95": conf95[..., 2],
        "elapsed_ms": elapsed_ms,
    }


def predict_fields_pod_gpr(pod_b: Dict, P_mpa: float, tau: float) -> Dict[str, np.ndarray]:
    """Evaluates POD (12 modes) + Matern-5/2 GPR baseline at (P_mpa, tau)."""
    in_min = np.asarray(pod_b["in_min"], dtype=np.float32)
    in_max = np.asarray(pod_b["in_max"], dtype=np.float32)
    NX, NY = int(pod_b["NX"]), int(pod_b["NY"])
    x_norm = ((np.array([[P_mpa, tau]], dtype=np.float32) - in_min) / np.maximum(in_max - in_min, 1e-12))

    out = {}
    for key_name, short in [("vm_MPa", "vm_mean"), ("xi", "xi_mean"), ("sig_xx_MPa", "sxx_mean")]:
        m = pod_b["models"][key_name]
        coeffs = np.array([gpr.predict(x_norm)[0] for gpr in m["gprs"]], dtype=np.float32)
        field = (m["mean"] + coeffs[None, :] @ m["Vt"]).reshape(NX, NY)
        if key_name == "xi":
            field = np.clip(field, 0.0, 1.0)
        out[short] = field
    return out


def predict_scalars_don_batch(
    don_b: Dict,
    P_arr: np.ndarray,
    C_arr: np.ndarray,
    tau_arr: np.ndarray,
    n_mc: int = 50,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    """
    Vectorized batch inference for Butler-Volmer ScalarDeepONet with Split Conformal 95% UQ.
    P_arr, C_arr, tau_arr: 1D arrays of equal length M.
    """
    norm = don_b["normalization"]
    in_min = np.asarray(norm["in_min"], dtype=np.float32)
    in_max = np.asarray(norm["in_max"], dtype=np.float32)
    s_min = np.asarray(norm["scal_min"], dtype=np.float32)
    s_max = np.asarray(norm["scal_max"], dtype=np.float32)
    q95 = np.asarray(don_b["conformal_uq"]["q95"], dtype=np.float32)
    eps = np.asarray(don_b["conformal_uq"]["eps"], dtype=np.float32)

    X_raw = np.stack([P_arr, C_arr, tau_arr], axis=-1).astype(np.float32)
    X_norm = (X_raw - in_min) / np.maximum(in_max - in_min, 1e-12)
    M = X_norm.shape[0]

    rng = np.random.default_rng(seed)
    X_rep = np.repeat(X_norm, max(1, n_mc), axis=0)
    mc_n = don_forward_np(don_b["params"], X_rep, don_b["config"], training=(n_mc > 1), rng=rng)
    mc_n = mc_n.reshape(M, max(1, n_mc), 2)
    mc_phys = mc_n * (s_max - s_min) + s_min
    mc_phys[..., 1] = np.maximum(0.0, mc_phys[..., 1])

    mean_p = mc_phys.mean(axis=1)
    std_p = mc_phys.std(axis=1) if n_mc > 1 else np.zeros_like(mean_p)
    conf95 = q95 * (std_p + eps)

    return {
        "V_mean": mean_p[:, 0],
        "V_std": std_p[:, 0],
        "V_conf95": conf95[:, 0],
        "cap_mean": mean_p[:, 1],
        "cap_std": std_p[:, 1],
        "cap_conf95": conf95[:, 1],
    }


def predict_fields_batch_fast(fno_b: Dict, P_arr: np.ndarray, tau_arr: np.ndarray, n_mc: int = 12) -> Dict[str, np.ndarray]:
    """Fast vectorized batch sweep for optimizer & evolution curves (returns peak & crack metrics)."""
    in_min = np.asarray(fno_b["in_min"], dtype=np.float32)
    in_max = np.asarray(fno_b["in_max"], dtype=np.float32)
    y_min = np.asarray(fno_b["y_min"], dtype=np.float32)
    y_max = np.asarray(fno_b["y_max"], dtype=np.float32)
    q95 = np.asarray(fno_b["conformal_uq"]["q95"], dtype=np.float32)
    eps = np.asarray(fno_b["conformal_uq"]["eps"], dtype=np.float32)

    X_raw = np.stack([P_arr, tau_arr], axis=-1).astype(np.float32)
    X_norm = (X_raw - in_min) / np.maximum(in_max - in_min, 1e-12)
    M = X_norm.shape[0]
    Nx, Ny, _ = fno_b["static_geo"].shape

    rng = np.random.default_rng(77)
    # Process in chunks to keep RAM modest on Streamlit Cloud
    vm_max, xi_max, xi_ucb95, crack_pct = np.zeros(M), np.zeros(M), np.zeros(M), np.zeros(M)
    chunk = 8
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        xc = X_norm[s:e]
        mc_list = []
        for _ in range(n_mc):
            out_n = fno2d_forward_np(fno_b["params"], xc, fno_b["static_geo"], fno_b["config"], training=True, rng=rng)
            out_p = out_n * (y_max - y_min) + y_min
            out_p[..., 1] = np.clip(out_p[..., 1], 0.0, 1.0)
            mc_list.append(out_p)
        mc_arr = np.stack(mc_list, axis=0)  # (n_mc, c, Nx, Ny, 3)
        mean_c = mc_arr.mean(axis=0)
        std_c = mc_arr.std(axis=0)
        conf_xi = q95[1] * (std_c[..., 1] + eps[1])

        vm_max[s:e] = mean_c[..., 0].max(axis=(1, 2))
        xi_max[s:e] = mean_c[..., 1].max(axis=(1, 2))
        xi_ucb95[s:e] = np.clip(mean_c[..., 1] + conf_xi, 0.0, 1.0).max(axis=(1, 2))
        crack_pct[s:e] = (mean_c[..., 1] > 0.5).mean(axis=(1, 2)) * 100.0

    return {
        "vm_max": vm_max,
        "xi_max": xi_max,
        "xi_ucb95": xi_ucb95,
        "crack_pct": crack_pct,
    }


# ── Plotly Visualization Helpers ───────────────────────────────────────────────
def make_field_heatmap(
    field_2d: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    title: str,
    unit: str,
    colorscale=DAMAGE_SCALE,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_overlay: bool = True,
    height: int = 275,
) -> go.Figure:
    x_um = gx * L_REF_UM
    y_um = gy * L_REF_UM
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=x_um,
            y=y_um,
            z=field_2d.T,  # (Ny, Nx)
            colorscale=colorscale,
            zmin=vmin,
            zmax=vmax,
            colorbar=dict(title=dict(text=unit, font=dict(size=10)), thickness=11, len=0.88),
            hovertemplate="x=%{x:.1f} μm<br>y=%{y:.1f} μm<br>val=%{z:.3f} " + unit + "<extra></extra>",
        )
    )
    if show_overlay:
        # Separator / cathode boundary at x = 0 um
        fig.add_shape(
            type="line",
            x0=0.0,
            y0=float(y_um.min()),
            x1=0.0,
            y1=float(y_um.max()),
            line=dict(color="rgba(255,255,255,0.75)", width=1.2, dash="dot"),
        )
        # NMC811 active particles
        for part in PARTICLES:
            cx, cy, r = part["cx"] * L_REF_UM, part["cy"] * L_REF_UM, part["R"] * L_REF_UM
            fig.add_shape(
                type="circle",
                x0=cx - r,
                y0=cy - r,
                x1=cx + r,
                y1=cy + r,
                line=dict(color="rgba(255,255,255,0.8)", width=1.1, dash="dash"),
            )

    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#e6edf3"), x=0.5),
        xaxis=dict(title="x (μm)", showgrid=False, constrain="domain", range=[float(x_um.min()), float(x_um.max())]),
        yaxis=dict(
            title="y (μm)",
            showgrid=False,
            scaleanchor="x",
            scaleratio=1,
            range=[float(y_um.min()), float(y_um.max())],
        ),
        margin=dict(l=40, r=10, t=34, b=36),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,0.9)",
        font=dict(color="#c9d1d9", size=10),
    )
    return fig


def make_nonlinear_vcap_figure(don_b: Dict, P_mpa: float, C_rate: float, tau_curr: float, n_mc: int) -> go.Figure:
    """Evaluates the true nonlinear Butler-Volmer V(cap) curve across tau in [0, tau_curr]."""
    tau_end = max(0.05, float(tau_curr))
    tau_grid = np.linspace(0.0, tau_end, 32, dtype=np.float32)
    P_grid = np.full_like(tau_grid, P_mpa)
    C_grid = np.full_like(tau_grid, C_rate)

    sc = predict_scalars_don_batch(don_b, P_grid, C_grid, tau_grid, n_mc=max(30, n_mc))
    cap = sc["cap_mean"]
    V = sc["V_mean"]
    V_hi = V + sc["V_conf95"]
    V_lo = V - sc["V_conf95"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cap, y=V_hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cap,
            y=V_lo,
            fill="tonexty",
            mode="lines",
            line=dict(width=0),
            fillcolor="rgba(227,179,65,0.22)",
            name="95% Conformal UQ",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cap,
            y=V,
            mode="lines",
            line=dict(color="#58a6ff", width=2.5),
            name=f"Butler-Volmer ({C_rate:.2f}C)",
            hovertemplate="Cap=%{x:.1f} mAh/g<br>V=%{y:.3f} V<extra></extra>",
        )
    )
    # Highlight current operating state
    fig.add_trace(
        go.Scatter(
            x=[cap[-1]],
            y=[V[-1]],
            mode="markers",
            marker=dict(size=9, color="#ff7b72", line=dict(width=1.5, color="#ffffff")),
            name=f"Current (τ={tau_curr:.2f})",
        )
    )
    fig.add_hline(y=4.20, line_dash="dash", line_color="#f85149", line_width=1.2, annotation_text="4.20 V cutoff")
    fig.update_layout(
        title=dict(text="Nonlinear Butler-Volmer V–Capacity Curve", font=dict(size=13, color="#e6edf3"), x=0.5),
        xaxis_title="Specific Capacity (mAh/g)",
        yaxis_title="Cell Voltage V_cell (V)",
        yaxis=dict(range=[3.48, 4.28]),
        legend=dict(font=dict(size=10), x=0.98, y=0.04, xanchor="right", yanchor="bottom", bgcolor="rgba(13,17,23,0.75)"),
        margin=dict(l=46, r=12, t=38, b=38),
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,17,23,0.9)",
        font=dict(color="#c9d1d9", size=10),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════
def main():
    try:
        fno_b, don_b, pod_b = load_bundles()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    gx = np.asarray(fno_b["gx"], dtype=np.float32)
    gy = np.asarray(fno_b["gy"], dtype=np.float32)

    # ── Header ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="main-title">⚡ ASSB Chemo-Mechanical Digital Twin (v3.2)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">'
        "Gmsh + FEniCSx Coupled AT-1 Phase-Field &amp; Butler-Volmer · "
        "2D FNO + ScalarDeepONet · Split Conformalized MC Dropout UQ · "
        "Taghikhani et al., <i>J. Mech. Phys. Solids</i> 198 (2025) 106060"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="badge-row">'
        '<span class="r2-badge">2D FNO: vm R²=0.997 (3.12%)</span>'
        '<span class="r2-badge">2D FNO: ξ R²=0.999 (3.46%)</span>'
        '<span class="r2-badge">2D FNO: σ_xx R²=0.996 (3.90%)</span>'
        '<span class="r2-badge">BV DeepONet: V MAE=3.4 mV</span>'
        '<span class="r2-badge">BV DeepONet: cap R²=0.9998</span>'
        '<span class="info-badge">Split Conformal 95% UQ</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Sidebar Controls ───────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Operating Conditions")
        P_mpa = st.slider("Stack Pressure P (MPa)", 0.0, 45.0, 20.0, 0.5)
        if P_mpa > float(fno_b["in_max"][0]):
            st.markdown(
                '<div class="extrap-badge">⚠️ Exterior Extrapolation (&gt;41.8 MPa) — '
                "2D FNO validated to 3.36% Rel-L2 at 45 MPa</div>",
                unsafe_allow_html=True,
            )
        C_rate = st.slider("Charging C-rate", 0.02, 0.50, 0.10, 0.01, format="%.2f")
        tau = st.slider("Delithiation State τ (SOC)", 0.00, 1.00, 0.80, 0.02)

        st.markdown("---")
        st.markdown("### 🎛️ UQ & Display")
        n_mc = st.slider("MC Dropout samples (N_mc)", 10, 80, 20, 10)
        show_overlay = st.checkbox("Overlay NMC811 particles & separator", value=True)
        show_uq_maps = st.checkbox("Show 2D Conformal 95% Uncertainty Maps", value=False)
        st.caption(
            "Pure-NumPy CPU engine (zero JAX/Flax runtime overhead). "
            f"POD+GPR baseline: {'Loaded' if pod_b is not None else 'Not found (optional)'}."
        )

    # ── Live Forward Evaluation ────────────────────────────────────────────────
    f_res = predict_fields_fno(fno_b, P_mpa, tau, n_mc=n_mc)
    s_res = predict_scalars_don_batch(
        don_b,
        np.array([P_mpa], dtype=np.float32),
        np.array([C_rate], dtype=np.float32),
        np.array([tau], dtype=np.float32),
        n_mc=max(40, n_mc),
    )

    V_mean, V_conf = float(s_res["V_mean"][0]), float(s_res["V_conf95"][0])
    cap_mean, cap_conf = float(s_res["cap_mean"][0]), float(s_res["cap_conf95"][0])
    xi_max_idx = np.unravel_index(int(np.argmax(f_res["xi_mean"])), f_res["xi_mean"].shape)
    vm_max_idx = np.unravel_index(int(np.argmax(f_res["vm_mean"])), f_res["vm_mean"].shape)

    xi_max = float(f_res["xi_mean"][xi_max_idx])
    xi_max_conf = float(f_res["xi_conf95"][xi_max_idx])
    xi_ucb95 = float(np.clip(f_res["xi_mean"] + f_res["xi_conf95"], 0.0, 1.0).max())

    vm_max = float(f_res["vm_mean"][vm_max_idx])
    vm_max_conf = float(f_res["vm_conf95"][vm_max_idx])
    crack_pct = float((f_res["xi_mean"] > 0.5).mean() * 100.0)

    # ── Traffic-Light Conformal Safety Banner (v1 Bug #3 Fixed!) ──────────────
    if xi_ucb95 < 0.30:
        cls, badge, msg = "status-safe", "🟢 SAFE REGIME", "No significant interfacial fracture predicted (95% conformal bound < 0.30)."
    elif xi_ucb95 < 0.65:
        cls, badge, msg = "status-warn", "🟡 CAUTION — CRACK INITIATION", "Damage nucleation detected at NMC–LPSC interfaces; monitor SOC."
    else:
        cls, badge, msg = "status-crit", "🔴 HIGH FRACTURE RISK", "Extensive interfacial debonding (95% UCB ≥ 0.65); reduce τ or optimize P."

    st.markdown(
        f'<div class="status-banner {cls}">'
        f"<div><strong>{badge}</strong> &nbsp;—&nbsp; {msg}</div>"
        f'<div style="font-family:monospace;font-size:12px;">'
        f"95% UCB ξ_max = {xi_ucb95:.3f} | Crack Area (ξ&gt;0.5) = {crack_pct:.2f}% | "
        f"CPU Inference = {f_res['elapsed_ms']:.1f} ms (N_mc={n_mc})"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    # ── KPI Cards ──────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    cards = [
        (k1, f"{V_mean:.3f} V", "Terminal Voltage (V_cell)", f"±{V_conf*1000:.1f} mV (95% Conf.)"),
        (k2, f"{cap_mean:.1f} mAh/g", "Specific Capacity", f"±{cap_conf:.2f} mAh/g (95% Conf.)"),
        (k3, f"{xi_max:.3f}", "Peak Phase-Field Damage ξ_max", f"±{xi_max_conf:.3f} (95% Conf.)"),
        (k4, f"{vm_max:.1f} MPa", "Peak von Mises Stress", f"±{vm_max_conf:.1f} MPa (95% Conf.)"),
    ]
    for col, val, lbl, unc in cards:
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{val}</div>'
                f'<div class="metric-label">{lbl}</div>'
                f'<div class="metric-unc">{unc}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── 2D Spatial Field Maps ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">📊 Coupled 2D Spatial Fields (80×64 Grid · Separator + Composite Cathode)</div>', unsafe_allow_html=True)
    h1, h2, h3 = st.columns(3)
    with h1:
        st.plotly_chart(
            make_field_heatmap(f_res["xi_mean"], gx, gy, "Phase-Field Damage ξ (-)", "ξ", DAMAGE_SCALE, 0.0, 1.0, show_overlay),
            use_container_width=True,
        )
    with h2:
        st.plotly_chart(
            make_field_heatmap(f_res["vm_mean"], gx, gy, "von Mises Stress (MPa)", "MPa", "Turbo", 0.0, None, show_overlay),
            use_container_width=True,
        )
    with h3:
        s_abs = max(20.0, float(np.max(np.abs(f_res["sxx_mean"]))))
        st.plotly_chart(
            make_field_heatmap(f_res["sxx_mean"], gx, gy, "Axial Stress σ_xx (MPa)", "MPa", "RdBu_r", -s_abs, s_abs, show_overlay),
            use_container_width=True,
        )

    if show_uq_maps:
        st.markdown('<div class="section-title">🎯 Split Conformal 95% Half-Width Uncertainty Maps</div>', unsafe_allow_html=True)
        u1, u2, u3 = st.columns(3)
        with u1:
            st.plotly_chart(
                make_field_heatmap(f_res["xi_conf95"], gx, gy, "ξ — 95% Conformal ±Δ", "Δξ", UQ_SCALE, 0.0, None, show_overlay, height=245),
                use_container_width=True,
            )
        with u2:
            st.plotly_chart(
                make_field_heatmap(f_res["vm_conf95"], gx, gy, "vm — 95% Conformal ±Δ (MPa)", "MPa", UQ_SCALE, 0.0, None, show_overlay, height=245),
                use_container_width=True,
            )
        with u3:
            st.plotly_chart(
                make_field_heatmap(f_res["sxx_conf95"], gx, gy, "σ_xx — 95% Conformal ±Δ (MPa)", "MPa", UQ_SCALE, 0.0, None, show_overlay, height=245),
                use_container_width=True,
            )

    # ── Electrochemical Response + Damage Histogram ────────────────────────────
    st.markdown('<div class="section-title">📈 Nonlinear Butler-Volmer Electrochemistry &amp; Damage Distribution</div>', unsafe_allow_html=True)
    vc1, vc2 = st.columns(2)
    with vc1:
        st.plotly_chart(make_nonlinear_vcap_figure(don_b, P_mpa, C_rate, tau, n_mc), use_container_width=True)
    with vc2:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Histogram(x=f_res["xi_mean"].ravel(), nbinsx=40, marker_color="#58a6ff", opacity=0.85, name="ξ distribution")
        )
        fig_hist.add_vline(x=0.3, line_dash="dash", line_color="#2ea043", annotation_text="Safe (0.3)")
        fig_hist.add_vline(x=0.5, line_dash="dash", line_color="#f85149", annotation_text="Crack (0.5)")
        fig_hist.update_layout(
            title=dict(text="Spatial Damage ξ Distribution (5,120 Grid Nodes)", font=dict(size=13, color="#e6edf3"), x=0.5),
            xaxis_title="Phase-Field Damage ξ (-)",
            yaxis_title="Grid Node Count",
            margin=dict(l=46, r=12, t=40, b=38),
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,17,23,0.9)",
            font=dict(color="#c9d1d9", size=10),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Numerical Summary & CSV Export ─────────────────────────────────────────
    with st.expander("📋 Numerical Summary & CSV Export", expanded=False):
        tbl_rows = [
            {
                "Quantity": "Damage ξ (-)",
                "Domain Mean": f"{f_res['xi_mean'].mean():.4f}",
                "Domain Max": f"{xi_max:.4f}",
                "Raw MC σ (mean)": f"±{f_res['xi_std'].mean():.4f}",
                "Conformal 95% ±Δ": f"±{xi_max_conf:.4f}",
            },
            {
                "Quantity": "von Mises (MPa)",
                "Domain Mean": f"{f_res['vm_mean'].mean():.2f}",
                "Domain Max": f"{vm_max:.2f}",
                "Raw MC σ (mean)": f"±{f_res['vm_std'].mean():.2f}",
                "Conformal 95% ±Δ": f"±{vm_max_conf:.2f}",
            },
            {
                "Quantity": "σ_xx (MPa)",
                "Domain Mean": f"{f_res['sxx_mean'].mean():.2f}",
                "Domain Max": f"{f_res['sxx_mean'].max():.2f}",
                "Raw MC σ (mean)": f"±{f_res['sxx_std'].mean():.2f}",
                "Conformal 95% ±Δ": f"±{f_res['sxx_conf95'].mean():.2f} (mean)",
            },
            {
                "Quantity": "V_cell (V)",
                "Domain Mean": f"{V_mean:.4f}",
                "Domain Max": "4.2000 (cutoff)",
                "Raw MC σ (mean)": f"±{float(s_res['V_std'][0])*1000:.2f} mV",
                "Conformal 95% ±Δ": f"±{V_conf*1000:.2f} mV",
            },
            {
                "Quantity": "Capacity (mAh/g)",
                "Domain Mean": f"{cap_mean:.2f}",
                "Domain Max": "198.5 (0.02C)",
                "Raw MC σ (mean)": f"±{float(s_res['cap_std'][0]):.2f}",
                "Conformal 95% ±Δ": f"±{cap_conf:.2f}",
            },
        ]
        st.dataframe(tbl_rows, use_container_width=True, hide_index=True)

        csv_data = (
            "P_MPa,C_rate,tau,V_cell_V,V_conf95_V,cap_mAhg,cap_conf95_mAhg,"
            "xi_max,xi_ucb95,vm_max_MPa,vm_conf95_MPa,crack_area_pct\n"
            f"{P_mpa:.2f},{C_rate:.3f},{tau:.3f},{V_mean:.5f},{V_conf:.5f},"
            f"{cap_mean:.3f},{cap_conf:.3f},{xi_max:.5f},{xi_ucb95:.5f},"
            f"{vm_max:.3f},{vm_max_conf:.3f},{crack_pct:.3f}\n"
        )
        st.download_button("⬇ Download Operating Point Summary (CSV)", csv_data, "assb_v3_2_results.csv", "text/csv")

    # ══════════════════════════════════════════════════════════════════════════
    # DEEP-DIVE ANALYTICS TABS
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    tab_opt, tab_evo, tab_cmp, tab_phys = st.tabs(
        [
            "🎯 Conformal Safe Operating Optimizer",
            "📈 τ Evolution & C-rate Sweep",
            "⚖️ 2D FNO vs. POD+GPR Benchmark",
            "🔬 Physics, Pressure Trade-off & OOD UQ",
        ]
    )

    # ── TAB 1: Conformal Safe Operating Optimizer ─────────────────────────────
    with tab_opt:
        st.markdown(
            "Find the **maximum safe delithiation state $\\tau_{\\text{safe}}$ and deliverable capacity** "
            "at the selected C-rate such that the **95% Split Conformal Upper Bound** on peak damage "
            "or crack area stays within your structural safety budget."
        )
        oc1, oc2, oc3 = st.columns(3)
        with oc1:
            max_crack_budget = st.slider("Max Allowed Crack Area (ξ > 0.5, %)", 0.5, 10.0, 5.0, 0.5)
        with oc2:
            max_xi_ucb = st.slider("Max Allowed 95% Conformal UCB of ξ_max", 0.30, 1.00, 0.90, 0.05)
        with oc3:
            opt_crate = st.slider("Target C-rate for Optimization", 0.02, 0.50, C_rate, 0.01, key="opt_cr")

        if st.button("🚀 Run Conformal Safe Envelope Sweep", type="primary"):
            with st.spinner("Evaluating 2D FNO + DeepONet across (P, τ) grid..."):
                P_grid = np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float32)
                tau_grid = np.linspace(0.10, 1.00, 9, dtype=np.float32)
                PP, TT = np.meshgrid(P_grid, tau_grid, indexing="ij")
                P_flat, T_flat = PP.ravel(), TT.ravel()

                fld_sw = predict_fields_batch_fast(fno_b, P_flat, T_flat, n_mc=6)
                scl_sw = predict_scalars_don_batch(don_b, P_flat, np.full_like(P_flat, opt_crate), T_flat, n_mc=30)

                safe_mask = (fld_sw["crack_pct"] <= max_crack_budget) & (fld_sw["xi_ucb95"] <= max_xi_ucb)
                cap_mat = scl_sw["cap_mean"].reshape(len(P_grid), len(tau_grid))
                crack_mat = fld_sw["crack_pct"].reshape(len(P_grid), len(tau_grid))
                safe_mat = safe_mask.reshape(len(P_grid), len(tau_grid))

            if np.any(safe_mask):
                best_i = int(np.argmax(np.where(safe_mask, scl_sw["cap_mean"], -1.0)))
                st.success(
                    f"**Optimal Safe Operating Point ({opt_crate:.2f}C):** "
                    f"P = **{P_flat[best_i]:.0f} MPa**, τ = **{T_flat[best_i]:.2f}** → "
                    f"Capacity = **{scl_sw['cap_mean'][best_i]:.1f} ± {scl_sw['cap_conf95'][best_i]:.2f} mAh/g**, "
                    f"V_cell = **{scl_sw['V_mean'][best_i]:.3f} V**, "
                    f"Crack Area = **{fld_sw['crack_pct'][best_i]:.2f}%**, "
                    f"95% UCB ξ_max = **{fld_sw['xi_ucb95'][best_i]:.3f}**."
                )
            else:
                st.warning("No operating point satisfies both strict thresholds simultaneously. Relax the crack or ξ_max budget.")

            fig_env = make_subplots(
                1, 2, subplot_titles=["Safe Capacity Map (mAh/g)", "Crack Area % (ξ > 0.5)"]
            )
            masked_cap = np.where(safe_mat, cap_mat, np.nan)
            fig_env.add_trace(
                go.Heatmap(x=tau_grid, y=P_grid, z=masked_cap, colorscale="Viridis", colorbar=dict(x=0.45, thickness=10)),
                row=1,
                col=1,
            )
            fig_env.add_trace(
                go.Heatmap(x=tau_grid, y=P_grid, z=crack_mat, colorscale=DAMAGE_SCALE, colorbar=dict(x=1.0, thickness=10)),
                row=1,
                col=2,
            )
            fig_env.update_xaxes(title_text="Delithiation τ (SOC)")
            fig_env.update_yaxes(title_text="Stack Pressure P (MPa)", row=1, col=1)
            fig_env.update_layout(
                height=320,
                margin=dict(l=46, r=16, t=40, b=38),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,0.9)",
                font=dict(color="#c9d1d9", size=10),
            )
            st.plotly_chart(fig_env, use_container_width=True)

    # ── TAB 2: τ Evolution & C-rate Sweep ──────────────────────────────────────
    with tab_evo:
        st.markdown(f"Evolution across $\\tau \\in [0.05, 1.0]$ at **P = {P_mpa:.1f} MPa** and multi-rate Butler–Volmer curves.")
        if st.button("▶ Run τ & Multi-C-Rate Sweep", key="evo_btn"):
            with st.spinner("Running vectorized 2D FNO + Butler-Volmer sweeps..."):
                tau_v = np.linspace(0.05, 1.0, 14, dtype=np.float32)
                P_v = np.full_like(tau_v, P_mpa)
                fld_e = predict_fields_batch_fast(fno_b, P_v, tau_v, n_mc=12)

                fig_evo = make_subplots(
                    2,
                    2,
                    subplot_titles=[
                        "Peak Damage ξ_max & 95% UCB vs τ",
                        "Crack Area % (ξ > 0.5) vs τ",
                        "Butler-Volmer Capacity vs τ (0.02C / 0.10C / 0.50C)",
                        "Butler-Volmer V_cell vs τ (0.02C / 0.10C / 0.50C)",
                    ],
                )
                fig_evo.add_trace(
                    go.Scatter(x=tau_v, y=fld_e["xi_ucb95"], mode="lines", line=dict(color="#e3b341", dash="dot"), name="ξ_max 95% UCB"),
                    row=1,
                    col=1,
                )
                fig_evo.add_trace(
                    go.Scatter(x=tau_v, y=fld_e["xi_max"], mode="lines+markers", line=dict(color="#f85149", width=2), name="ξ_max mean"),
                    row=1,
                    col=1,
                )
                fig_evo.add_trace(
                    go.Scatter(x=tau_v, y=fld_e["crack_pct"], mode="lines+markers", line=dict(color="#bc8cff", width=2), name="Crack %", showlegend=False),
                    row=1,
                    col=2,
                )
                for cr, col_c in [(0.02, "#3fb950"), (0.10, "#58a6ff"), (0.50, "#f85149")]:
                    sc_c = predict_scalars_don_batch(don_b, P_v, np.full_like(tau_v, cr), tau_v, n_mc=30)
                    fig_evo.add_trace(
                        go.Scatter(x=tau_v, y=sc_c["cap_mean"], mode="lines+markers", line=dict(color=col_c, width=2), name=f"{cr:.2f}C"),
                        row=2,
                        col=1,
                    )
                    fig_evo.add_trace(
                        go.Scatter(x=tau_v, y=sc_c["V_mean"], mode="lines+markers", line=dict(color=col_c, width=2), name=f"{cr:.2f}C", showlegend=False),
                        row=2,
                        col=2,
                    )
                fig_evo.update_xaxes(title_text="τ (SOC)")
                fig_evo.update_layout(
                    height=500,
                    margin=dict(l=46, r=14, t=42, b=36),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(13,17,23,0.9)",
                    font=dict(color="#c9d1d9", size=10),
                )
                st.plotly_chart(fig_evo, use_container_width=True)

    # ── TAB 3: 2D FNO vs POD+GPR Benchmark ────────────────────────────────────
    with tab_cmp:
        st.markdown("#### Verified `v3.2` Held-Out Benchmark (`N_test = 36`, Interior + 45 MPa Exterior Extrapolation)")
        bench_rows = [
            {"Split": "All Test (N=36)", "Model": "POD (12) + Matérn GPR", "vm Rel-L2 / Peak MAE": "4.10% / 3.33 MPa", "ξ Rel-L2 / Peak MAE": "4.04% / 0.0116", "σ_xx Rel-L2 / Peak MAE": "3.37% / 3.60 MPa"},
            {"Split": "All Test (N=36)", "Model": "JAX 2D FNO (1.81M)", "vm Rel-L2 / Peak MAE": "3.12% / 1.74 MPa", "ξ Rel-L2 / Peak MAE": "3.46% / 0.0042", "σ_xx Rel-L2 / Peak MAE": "3.90% / 1.43 MPa"},
            {"Split": "Exterior 45 MPa", "Model": "POD (12) + Matérn GPR", "vm Rel-L2 / Peak MAE": "5.55% / 6.82 MPa", "ξ Rel-L2 / Peak MAE": "5.73% / 0.0281", "σ_xx Rel-L2 / Peak MAE": "3.53% / 6.64 MPa"},
            {"Split": "Exterior 45 MPa", "Model": "JAX 2D FNO (1.81M)", "vm Rel-L2 / Peak MAE": "3.36% / 2.30 MPa", "ξ Rel-L2 / Peak MAE": "4.17% / 0.0065", "σ_xx Rel-L2 / Peak MAE": "3.67% / 1.84 MPa"},
        ]
        st.dataframe(bench_rows, use_container_width=True, hide_index=True)

        if pod_b is not None:
            st.markdown(f"#### Live Field Discrepancy at Current State (P = {P_mpa:.1f} MPa, τ = {tau:.2f})")
            p_res = predict_fields_pod_gpr(pod_b, P_mpa, tau)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.plotly_chart(
                    make_field_heatmap(f_res["xi_mean"], gx, gy, "2D FNO: ξ", "ξ", DAMAGE_SCALE, 0.0, 1.0, show_overlay, height=250),
                    use_container_width=True,
                )
            with c2:
                st.plotly_chart(
                    make_field_heatmap(p_res["xi_mean"], gx, gy, "POD+GPR: ξ", "ξ", DAMAGE_SCALE, 0.0, 1.0, show_overlay, height=250),
                    use_container_width=True,
                )
            with c3:
                diff_xi = np.abs(f_res["xi_mean"] - p_res["xi_mean"])
                st.plotly_chart(
                    make_field_heatmap(diff_xi, gx, gy, "|2D FNO − POD+GPR| (ξ)", "|Δξ|", UQ_SCALE, 0.0, None, show_overlay, height=250),
                    use_container_width=True,
                )
        else:
            st.info("Place optional `pod_gpr_bundle_v3.pkl` in `models/` (with `scikit-learn` installed) to enable live side-by-side POD+GPR maps.")

    # ── TAB 4: Physics, Pressure Trade-off & OOD UQ ────────────────────────────
    with tab_phys:
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("#### Stack Pressure Trade-off (`v3.3` FEniCSx AT-1, τ = 1.0)")
            fig_pr = make_subplots(1, 2, subplot_titles=["Crack Area % (ξ > 0.5)", "Effective Interface g_iface"])
            P_sw = V33_PRESSURE_SWEEP["P_MPa"]
            fig_pr.add_trace(
                go.Scatter(x=P_sw, y=V33_PRESSURE_SWEEP["amor_crack_pct"], mode="lines+markers", line=dict(color="#f85149", width=2), name="Amor (I₁⁺ + J₂)"),
                row=1,
                col=1,
            )
            fig_pr.add_trace(
                go.Scatter(x=P_sw, y=V33_PRESSURE_SWEEP["mode1_crack_pct"], mode="lines+markers", line=dict(color="#58a6ff", width=2, dash="dash"), name="Mode-I (I₁⁺ + H(I₁)J₂)"),
                row=1,
                col=1,
            )
            fig_pr.add_trace(
                go.Scatter(x=P_sw, y=V33_PRESSURE_SWEEP["amor_g_iface"], mode="lines+markers", line=dict(color="#f85149", width=2), showlegend=False),
                row=1,
                col=2,
            )
            fig_pr.add_trace(
                go.Scatter(x=P_sw, y=V33_PRESSURE_SWEEP["mode1_g_iface"], mode="lines+markers", line=dict(color="#58a6ff", width=2, dash="dash"), showlegend=False),
                row=1,
                col=2,
            )
            fig_pr.update_xaxes(title_text="P (MPa)")
            fig_pr.update_layout(
                height=330,
                margin=dict(l=40, r=10, t=42, b=76),
                legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="center", x=0.5, font=dict(size=10)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,0.9)",
                font=dict(color="#c9d1d9", size=10),
            )
            st.plotly_chart(fig_pr, use_container_width=True)
            st.caption(
                "Mode-I tensile-gated fracture drops crack area monotonically from 8.95% → 7.21% (-19.4%), "
                "whereas Amor (I₁⁺ + J₂) exhibits a 5–15 MPa optimal window (9.92%) before deviatoric shear increases damage to 10.47% at 45 MPa."
            )

        with p2:
            st.markdown("#### Verification & Honest Limitations (`v3.2` + `v3.3`)")
            st.markdown(
                """
- **Conformal Mesh Patch Test**: 3-level mesh refinement (`549 → 2,000 → 7,705` cells) converged to **`+6.1257 MPa`** vs. exact finite-disk analytical solution **`+6.1249 MPa`** (**`0.0132%`** error).
- **Exact Plane-Strain & AT-1 Correction**: Full 3D $\\sigma_{zz} = \\nu(\\sigma_{xx}+\\sigma_{yy})$ in von Mises & hydrostatic stress; Eq. (37) dissipation correction $15/(8\\sqrt{2})$; Butler–Volmer (`Eqs. 38–40`) with `3.583 V` start and exact `4.200 V` cutoff.
- **Zero-Shot Microstructure Stress Test (`v3.3`, 25 random geometries)**: Training a 3.22M-param 2D FNO on only 20 random geometries overfit heavily (`Rel-L2 = 98.8%–106.8%`, $R^2 < 0$), so that model is **intentionally excluded** from this app. Crucially, while Raw MC Dropout collapsed to **`29.2%–29.6%`** coverage on unseen geometries, **Split Conformal UQ** automatically inflated `q95` and restored true coverage to **`94.7%–98.7%`**, demonstrating reliable out-of-distribution failure detection.
                """
            )

    # ── Footer ─────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        '<div style="text-align:center;font-size:11px;color:#6e7681;">'
        "ASSB Chemo-Mechanical Digital Twin v3.2 · Gmsh + FEniCSx + 2D FNO + Butler-Volmer DeepONet + Split Conformal UQ · "
        '<a href="https://github.com/tsa2000/assb-digital-twin-v3-" style="color:#58a6ff;">GitHub Repository</a>'
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
