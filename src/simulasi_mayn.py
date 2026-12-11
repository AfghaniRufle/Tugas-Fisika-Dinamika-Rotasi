"""
Simulasi Bandul Fisis - Pembuktian Teorema Sumbu Sejajar
Tata letak lega, anti-lag, window perhitungan terpisah (Show Calculation), + export GNUplot.
"""

import math
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

# ============================================================
# 1. PARAMETER FISIKA & KONFIGURASI AWAL
# ============================================================

L = 0.600
m_rod = 0.1840
r_rod = 0.006
ri, ro, h = 0.006, 0.016, 0.010
g = 9.80916

DEFAULT_CFG = dict(m1=0.0294, m2=0.0290, x1=0.490, x2=0.580)


def compute_body(m1, m2, x1, x2):
    """Hitung massa total M, posisi pusat massa x_cm, dan momen inersia I_cm."""
    M = m_rod + m1 + m2
    x_cm = (m_rod * (0.5 * L) + m1 * x1 + m2 * x2) / M

    I_rod = (m_rod / 12.0) * (L**2 + 3.0 * r_rod**2)

    def I_washer(m):
        return (m / 12.0) * (3.0 * (ro**2 + ri**2) + h**2)

    I_cm = (
        I_rod + m_rod * (0.5 * L - x_cm) ** 2
        + I_washer(m1) + m1 * (x1 - x_cm) ** 2
        + I_washer(m2) + m2 * (x2 - x_cm) ** 2
    )
    return M, x_cm, I_cm


m1, m2, x1, x2 = DEFAULT_CFG["m1"], DEFAULT_CFG["m2"], DEFAULT_CFG["x1"], DEFAULT_CFG["x2"]
M, x_cm, I_cm = compute_body(m1, m2, x1, x2)

# ============================================================
# 2. DATA REFERENSI EKSPERIMEN (TANPA FIT)
# ============================================================

x_exp = np.array([
    .010, .080, .100, .120, .140, .150, .160, .170, .180,
    .190, .200, .210, .230, .250, .460, .480, .500, .510,
    .520, .530, .540, .550, .560, .570, .590
])

T_exp = np.array([
    1.338, 1.265, 1.248, 1.235, 1.223, 1.218, 1.220, 1.214,
    1.216, 1.215, 1.224, 1.226, 1.272, 1.309, 1.324, 1.257,
    1.234, 1.236, 1.221, 1.221, 1.215, 1.218, 1.219, 1.224,
    1.231
])

# ============================================================
# 3. MODEL FISIKA & INTEGRATOR RK4
# ============================================================


def agm(a, b):
    """Arithmetic-Geometric Mean untuk koreksi periode sudut besar."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    for _ in range(25):
        a, b = 0.5 * (a + b), np.sqrt(a * b)
    return a


def amp_factor(theta0_rad):
    """Faktor koreksi T(theta0) / T0 = 1 / AGM(1, cos(theta0/2))."""
    return float(1.0 / agm(1.0, math.cos(0.5 * theta0_rad)))


def period_arrays(xp):
    """Hitung d, I_p, dan T sudut kecil untuk posisi poros xp."""
    xp_arr = np.asarray(xp, dtype=float)
    d = np.abs(x_cm - xp_arr)
    Ip = I_cm + M * (d**2)
    valid = d > 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(
            valid,
            2.0 * np.pi * np.sqrt(Ip / (M * g * np.where(valid, d, 1.0))),
            np.nan,
        )
    return d, Ip, T


def rk4_step(phi, w, k, dt):
    """Satu langkah RK4 untuk persamaan bandul d^2(phi)/dt^2 = -k * sin(phi)."""
    k1p = w
    k1w = -k * math.sin(phi)

    p2 = phi + 0.5 * dt * k1p
    w2 = w + 0.5 * dt * k1w
    k2p = w2
    k2w = -k * math.sin(p2)

    p3 = phi + 0.5 * dt * k2p
    w3 = w + 0.5 * dt * k2w
    k3p = w3
    k3w = -k * math.sin(p3)

    p4 = phi + dt * k3p
    w4 = w + dt * k3w
    k4p = w4
    k4w = -k * math.sin(p4)

    phi_next = phi + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
    w_next = w + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
    return phi_next, w_next


# ============================================================
# 4. STATE SIMULASI & WINDOW PERHITUNGAN TERPISAH
# ============================================================

DT = 0.004
MAX_FRAME_DT = 0.08

theta = math.radians(8.0)
omega = 0.0
sim_clock = 0.0
acc = 0.0
last_wall = time.perf_counter()

running = True
is_resetting = False
last_cross = None
T_meas = None
T_shown = None

cur_xp = 0.170
cur_k = 0.0
Tamp_now = np.nan

calc_fig = None
calc_lines = []

try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()
OUT_DIR = BASE / "output_gnuplot"

# ============================================================
# 5. TEMA & TATA LETAK DASHBOARD UTAMA
# ============================================================

BG, PANEL, PANEL2 = "#0b1220", "#131c31", "#1b2740"
GRID, TXT, MUTED = "#283552", "#e8eef8", "#8fa0be"
C_BLUE, C_ORANGE, C_PINK = "#38bdf8", "#fb923c", "#f472b6"
C_GREEN, C_YELLOW, C_PURPLE, C_RED = "#4ade80", "#facc15", "#a78bfa", "#f87171"
ROD_COL = "#cbd5e1"

plt.rcParams.update({
    "font.size": 9,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TXT,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.alpha": 0.5,
    "grid.linewidth": 0.6,
    "text.color": TXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.facecolor": PANEL2,
    "legend.edgecolor": GRID,
    "legend.labelcolor": TXT,
})

fig = plt.figure(figsize=(15.5, 9.2), facecolor=BG)
try:
    fig.canvas.manager.set_window_title("Simulasi Bandul Fisis")
except Exception:
    pass

fig.text(
    0.03, 0.978,
    "Simulasi Bandul Fisis  ·  Pembuktian Teorema Sumbu Sejajar",
    fontsize=14.5, fontweight="bold", va="top", color=TXT,
)


# --- Baris Atas: 4 Kartu KPI ---
def make_kpi(x, width, title, accent):
    ax_k = fig.add_axes([x, 0.875, width, 0.078], facecolor=PANEL)
    ax_k.set_xticks([])
    ax_k.set_yticks([])
    ax_k.grid(False)
    for sp in ax_k.spines.values():
        sp.set_visible(True)
        sp.set_color(accent)
        sp.set_linewidth(1.2)
    ax_k.text(0.04, 0.85, title, color=MUTED, fontsize=8, va="top", transform=ax_k.transAxes)
    t_val = ax_k.text(0.04, 0.47, "-", color=accent, fontsize=14.5, fontweight="bold",
                      va="center", transform=ax_k.transAxes)
    t_sub = ax_k.text(0.04, 0.08, "", color=MUTED, fontsize=7.5, va="bottom",
                      transform=ax_k.transAxes)
    return t_val, t_sub


kpi_T0 = make_kpi(0.030, 0.225, "PERIODE TEORI  T0", C_BLUE)
kpi_Ts = make_kpi(0.270, 0.225, "PERIODE SIMULASI (RK4)", C_PINK)
kpi_Ip = make_kpi(0.510, 0.225, "MOMEN INERSIA  Ip", C_GREEN)
kpi_d = make_kpi(0.750, 0.220, "JARAK POROS–CM  d", C_YELLOW)

# --- Kolom Kiri: Animasi Bandul (Visualisasi Polos Tanpa Nilai x dan y) ---
ax_sim = fig.add_axes([0.030, 0.340, 0.265, 0.505], facecolor=PANEL)
ax_sim.set_aspect("equal")
ax_sim.set_xlim(-0.44, 0.44)
ax_sim.set_ylim(-0.68, 0.10)
ax_sim.set_xticks([])
ax_sim.set_yticks([])
ax_sim.grid(False)
ax_sim.set_title("Animasi Bandul", fontweight="bold", pad=8)

ax_sim.fill_between([-0.18, 0.18], 0.0, 0.025, facecolor=PANEL2, edgecolor=MUTED,
                    hatch="////", zorder=1)
ax_sim.plot([0, 0], [0, -0.66], color=MUTED, lw=1, ls=":", zorder=1)

rod_line, = ax_sim.plot([], [], lw=7, color=ROD_COL, solid_capstyle="butt", zorder=2)
nut1_patch = Circle((0, 0), ro, fc=C_BLUE, ec="#0c4a6e", lw=1.2, zorder=3)
nut2_patch = Circle((0, 0), ro, fc=C_ORANGE, ec="#7c2d12", lw=1.2, zorder=3)
hole1_patch = Circle((0, 0), ri, fc=ROD_COL, ec="none", zorder=4)
hole2_patch = Circle((0, 0), ri, fc=ROD_COL, ec="none", zorder=4)
for patch in (nut1_patch, nut2_patch, hole1_patch, hole2_patch):
    ax_sim.add_patch(patch)

cm_line, = ax_sim.plot([], [], "--", color=C_GREEN, lw=1.1, zorder=2)
cm_dot, = ax_sim.plot([], [], "o", color=C_GREEN, ms=8, zorder=5)
pivot_dot, = ax_sim.plot([], [], "o", color=C_RED, ms=9, zorder=6, mec="white", mew=1.2)
ax_sim.legend([rod_line, pivot_dot, cm_dot], ["Batang", "Poros", "Pusat massa"],
              loc="lower right", framealpha=0.9, fontsize=8)

# --- Area Kanan (Lebar): Grafik T vs x_p (Atas) & Grafik I_p vs d^2 (Bawah) ---
ax_T = fig.add_axes([0.345, 0.625, 0.625, 0.220])
X_GRID = np.linspace(0.01, 0.59, 300)

line_T0, = ax_T.plot([], [], color=C_BLUE, lw=2.2, label="Teori sudut kecil")
line_Tamp, = ax_T.plot([], [], color=C_PURPLE, lw=1.5, ls=":", label="Teori amplitudo")
ax_T.scatter(x_exp, T_exp, color=C_ORANGE, s=24, zorder=3, label="Data eksperimen",
             edgecolor=BG, linewidth=0.5)
vline_cm = ax_T.axvline(x_cm, color=C_GREEN, lw=1.1, ls="--", alpha=0.85, label="Posisi x_cm")
dot_T, = ax_T.plot([], [], "o", color=C_RED, ms=8, zorder=4, mec="white", mew=1.1)
ax_T.set_title("Periode terhadap posisi poros", fontweight="bold")
ax_T.set_xlabel("Posisi poros x_p (m)")
ax_T.set_ylabel("Periode T (s)")
ax_T.set_xlim(0.0, 0.60)
ax_T.legend(fontsize=8, loc="upper right", ncol=2)

ax_Ip = fig.add_axes([0.345, 0.340, 0.625, 0.215])
D2_GRID = np.linspace(0.0, 0.13, 40)

line_Ip, = ax_Ip.plot([], [], color=C_BLUE, lw=2.2, label="Teori: Ip = Icm + M d^2")
ax_Ip.scatter(np.abs(x_cm - x_exp) ** 2,
              T_exp**2 * M * g * np.abs(x_cm - x_exp) / (4.0 * np.pi**2),
              color=C_ORANGE, s=24, zorder=3, label="Data (Ip dari T)",
              edgecolor=BG, linewidth=0.5)
hline_icm = ax_Ip.axhline(I_cm, color=C_GREEN, lw=1.1, ls=":", label="I_cm")
drop_Ip, = ax_Ip.plot([], [], color=C_RED, lw=1.1, ls="--", alpha=0.8)
dot_Ip, = ax_Ip.plot([], [], "o", color=C_RED, ms=8, zorder=4, mec="white", mew=1.1)
ax_Ip.set_title("Teorema Sumbu Sejajar: Ip = Icm + M d^2", fontweight="bold")
ax_Ip.set_xlabel("d^2 (m^2)")
ax_Ip.set_ylabel("Ip (kg m^2)")
ax_Ip.set_xlim(0.0, 0.13)
ax_Ip.legend(fontsize=8, loc="upper left", ncol=2)

# --- Bagian Bawah Kiri: Slider Input ---
fig.text(0.030, 0.275, "INPUT PARAMETER", color=MUTED, fontsize=8.5, fontweight="bold")


def make_slider(rect, label, vmin, vmax, vinit, step, fmt, color):
    a_s = fig.add_axes(rect, facecolor=PANEL)
    a_s.grid(False)
    s = Slider(a_s, label, vmin, vmax, valinit=vinit, valstep=step, valfmt=fmt, color=color)
    s.track.set_facecolor(PANEL2)
    s.label.set_color(TXT)
    s.label.set_fontsize(8.3)
    s.valtext.set_color(TXT)
    s.valtext.set_fontsize(8.3)
    return s


Y_R1, Y_R2, Y_R3 = 0.215, 0.145, 0.075
s_xp = make_slider([0.145, Y_R1, 0.185, 0.030], "Posisi poros xp (m)", 0.01, 0.59, 0.170, 0.001, "%.3f", C_RED)
s_th = make_slider([0.485, Y_R1, 0.155, 0.030], "Sudut awal (deg)", 2.0, 25.0, 8.0, 1.0, "%.0f", C_PINK)
s_x1 = make_slider([0.145, Y_R2, 0.185, 0.030], "Posisi washer 1 x1 (m)", 0.02, 0.58, DEFAULT_CFG["x1"], 0.005, "%.3f", C_BLUE)
s_x2 = make_slider([0.485, Y_R2, 0.155, 0.030], "Posisi washer 2 x2 (m)", 0.02, 0.58, DEFAULT_CFG["x2"], 0.005, "%.3f", C_ORANGE)
s_m1 = make_slider([0.145, Y_R3, 0.185, 0.030], "Massa washer 1 m1 (kg)", 0.0, 0.08, DEFAULT_CFG["m1"], 0.0001, "%.4f", C_BLUE)
s_m2 = make_slider([0.485, Y_R3, 0.155, 0.030], "Massa washer 2 m2 (kg)", 0.0, 0.08, DEFAULT_CFG["m2"], 0.0001, "%.4f", C_ORANGE)

ALL_SLIDERS = (s_xp, s_th, s_x1, s_x2, s_m1, s_m2)

# --- Bagian Bawah Kanan: Tombol Kontrol & Show Calculation ---
def make_btn(x, y, width, label, hover_col):
    a_b = fig.add_axes([x, y, width, 0.055])
    a_b.grid(False)
    btn = Button(a_b, label, color=PANEL2, hovercolor=hover_col)
    btn.label.set_color(TXT)
    btn.label.set_fontsize(8.5)
    return btn


btn_pause = make_btn(0.680, 0.145, 0.135, "Pause", C_BLUE)
btn_default = make_btn(0.830, 0.145, 0.140, "Default", C_PURPLE)
btn_reset = make_btn(0.680, 0.075, 0.135, "Reset Gerak", C_YELLOW)
btn_export = make_btn(0.830, 0.075, 0.140, "Export .txt", C_GREEN)
btn_calc = make_btn(0.680, 0.015, 0.290, "Show Calculation", C_BLUE)

status_text = fig.text(0.680, 0.215, "Siap", fontsize=8, color=C_GREEN, va="bottom")

# ============================================================
# 6. WINDOW PERHITUNGAN TERPISAH (SHOW CALCULATION)
# ============================================================


def build_calc_lines(xp, d, Ip, T0, fac, amp):
    ok = (d > 1e-6) and np.isfinite(T0)
    k_gyr = math.sqrt(I_cm / M) if M > 0 else 0.0
    T_min = 2.0 * math.pi * math.sqrt(2.0 * k_gyr / g) if k_gyr > 0 else np.nan
    Md2 = M * d * d

    out = [
        ("1. MASSA TOTAL & PUSAT MASSA", C_YELLOW),
        (f"   M  = m_rod + m1 + m2 = {m_rod:.4f} + {m1:.4f} + {m2:.4f} = {M:.4f} kg", TXT),
        (f"   x_cm = (m_rod*(L/2) + m1*x1 + m2*x2) / M = {x_cm:.5f} m", C_YELLOW),
        ("", TXT),
        ("2. MOMEN INERSIA PUSAT MASSA (I_cm)", C_GREEN),
        (f"   I_cm = sum(I_i + m_i * d_i^2) = {I_cm:.6f} kg.m^2", C_GREEN),
        (f"   k_gyr = sqrt(I_cm / M) = {k_gyr:.5f} m", TXT),
        ("", TXT),
        ("3. TEOREMA SUMBU SEJAJAR (I_p)", C_BLUE),
        (f"   d = |x_cm - x_p| = |{x_cm:.4f} - {xp:.3f}| = {d:.5f} m", TXT),
        (f"   I_p = I_cm + M*d^2 = {I_cm:.6f} + {Md2:.6f} = {Ip:.6f} kg.m^2", C_GREEN),
    ]

    if ok:
        l_eq = Ip / (M * d)
        T_amp = T0 * fac
        out += [
            ("", TXT),
            ("4. PERIODE OSILASI & KORELASI AMPLITUDO", C_PURPLE),
            (f"   T0 = 2*pi*sqrt(I_p / (M*g*d)) = {T0:.5f} s", C_BLUE),
            (f"   l_eq = I_p / (M*d) = {l_eq:.5f} m   |   T_min = {T_min:.5f} s", TXT),
            (f"   T({amp:.0f} deg) = T0 / AGM(1, cos(theta0/2)) = {T_amp:.5f} s", C_PURPLE),
        ]
    else:
        out += [
            ("", TXT),
            ("4. PERIODE OSILASI", C_RED),
            ("   Poros berada sangat dekat/tepat di x_cm -> torsi pemulih ~ 0", C_RED),
            (f"   T_min = {T_min:.5f} s   |   g = {g:.5f} m/s^2", TXT),
        ]

    return out


def refresh_calc_window(xp, d, Ip, T0, fac, amp, force_draw=False):
    global calc_fig, calc_lines
    if calc_fig is None or not plt.fignum_exists(calc_fig.number):
        calc_fig = None
        calc_lines = []
        return

    rows = build_calc_lines(xp, d, Ip, T0, fac, amp)
    for lbl, (txt, col) in zip(calc_lines, rows):
        lbl.set_text(txt)
        lbl.set_color(col)

    if force_draw:
        calc_fig.canvas.draw_idle()


def on_calc_closed(_event):
    global calc_fig, calc_lines
    calc_fig = None
    calc_lines = []


def show_calculation(_=None):
    global calc_fig, calc_lines
    if calc_fig is not None and plt.fignum_exists(calc_fig.number):
        calc_fig.canvas.manager.window.raise_() if hasattr(calc_fig.canvas.manager, "window") else None
        refresh_current_calc(force_draw=True)
        return

    calc_fig = plt.figure(figsize=(8.6, 6.2), facecolor=BG)
    try:
        calc_fig.canvas.manager.set_window_title("Rincian Perhitungan Bandul Fisis")
    except Exception:
        pass

    ax_c = calc_fig.add_axes([0.04, 0.04, 0.92, 0.92], facecolor=PANEL)
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    ax_c.grid(False)
    for sp in ax_c.spines.values():
        sp.set_color(GRID)

    calc_fig.canvas.mpl_connect("close_event", on_calc_closed)

    n_rows = 15
    calc_lines = [
        ax_c.text(0.03, 0.94 - i * 0.060, "", fontsize=9.2, family="monospace",
                  va="center", transform=ax_c.transAxes)
        for i in range(n_rows)
    ]

    refresh_current_calc(force_draw=True)
    calc_fig.show()


def refresh_current_calc(force_draw=False):
    xp = float(s_xp.val)
    amp = float(s_th.val)
    d, Ip, T0 = (float(v) for v in period_arrays(xp))
    fac = amp_factor(math.radians(amp))
    refresh_calc_window(xp, d, Ip, T0, fac, amp, force_draw=force_draw)


# ============================================================
# 7. PEMBARUAN STATE & GRAFIK (OPTIMIZED)
# ============================================================


def sync_body_from_sliders():
    global m1, m2, x1, x2, M, x_cm, I_cm
    m1 = float(s_m1.val)
    m2 = float(s_m2.val)
    x1 = float(s_x1.val)
    x2 = float(s_x2.val)
    M, x_cm, I_cm = compute_body(m1, m2, x1, x2)


def reset_motion():
    global theta, omega, sim_clock, acc, last_wall, last_cross, T_meas, T_shown
    theta = math.radians(float(s_th.val))
    omega = 0.0
    sim_clock = 0.0
    acc = 0.0
    last_wall = time.perf_counter()
    last_cross = None
    T_meas = None
    T_shown = None
    kpi_Ts[0].set_text("mengukur...")
    kpi_Ts[1].set_text("menunggu 2 lintasan nol")


def refresh_static():
    global cur_xp, cur_k, Tamp_now
    xp = float(s_xp.val)
    amp = float(s_th.val)
    cur_xp = xp

    d, Ip, T0 = (float(v) for v in period_arrays(xp))
    cur_k = (M * g * d / Ip) if (d > 1e-6 and Ip > 0) else 0.0
    fac = amp_factor(math.radians(amp))
    Tamp_now = T0 * fac if np.isfinite(T0) else np.nan

    # Update kurva T vs x_p dan batas sumbu Y agar bagian atas tidak terpotong
    _, _, T_curve = period_arrays(X_GRID)
    T_amp_curve = T_curve * fac
    line_T0.set_data(X_GRID, T_curve)
    line_Tamp.set_data(X_GRID, T_amp_curve)
    vline_cm.set_xdata([x_cm, x_cm])

    all_T_vals = [T_curve, T_amp_curve, T_exp]
    if np.isfinite(T0):
        all_T_vals.append(np.array([T0, Tamp_now]))
    stacked_T = np.concatenate([np.asarray(arr, dtype=float).ravel() for arr in all_T_vals])
    finite_T = stacked_T[np.isfinite(stacked_T)]
    if finite_T.size > 0:
        t_min = float(np.min(finite_T))
        t_max = float(np.max(finite_T))
        p98 = float(np.percentile(finite_T, 98))
        top_ref = min(t_max, max(p98 * 1.15, t_min * 1.6))
        if np.isfinite(T0) and T0 <= top_ref:
            top_ref = max(top_ref, T0 * 1.12)
        ax_T.set_ylim(0.95 * t_min, max(top_ref * 1.08, 1.15 * t_min))

    if np.isfinite(T0):
        dot_T.set_data([xp], [T0])
    else:
        dot_T.set_data([], [])

    # Update kurva I_p vs d^2
    line_Ip.set_data(D2_GRID, I_cm + M * D2_GRID)
    hline_icm.set_ydata([I_cm, I_cm])
    ax_Ip.set_ylim(0.0, max(1e-6, (I_cm + M * 0.13) * 1.08))
    dot_Ip.set_data([d * d], [Ip])
    drop_Ip.set_data([d * d, d * d], [0.0, Ip])

    # Update KPI
    kpi_T0[0].set_text(f"{T0:.4f} s" if np.isfinite(T0) else "INF")
    kpi_T0[1].set_text(f"T({amp:.0f} deg) = {Tamp_now:.4f} s" if np.isfinite(T0) else "poros tepat di CM")
    kpi_Ip[0].set_text(f"{Ip:.5f} kg.m^2")
    kpi_Ip[1].set_text(f"Icm {I_cm:.5f} + Md^2 {M * d * d:.5f}")
    kpi_d[0].set_text(f"{d:.4f} m")
    kpi_d[1].set_text(f"x_cm = {x_cm:.4f} m | x_p = {xp:.3f} m")

    refresh_calc_window(xp, d, Ip, T0, fac, amp, force_draw=True)


def refresh_pose():
    st, ct = math.sin(theta), math.cos(theta)

    def to_xy(s):
        return s * st, -s * ct

    xa, ya = to_xy(-cur_xp)
    xb, yb = to_xy(L - cur_xp)
    rod_line.set_data([xa, xb], [ya, yb])

    c1 = to_xy(x1 - cur_xp)
    c2 = to_xy(x2 - cur_xp)
    nut1_patch.center = c1
    hole1_patch.center = c1
    nut2_patch.center = c2
    hole2_patch.center = c2

    xc, yc = to_xy(x_cm - cur_xp)
    cm_dot.set_data([xc], [yc])
    cm_line.set_data([0.0, xc], [0.0, yc])
    pivot_dot.set_data([0.0], [0.0])


# ============================================================
# 8. EXPORT DATA & SCRIPT GNUPLOT
# ============================================================

GNUPLOT_SCRIPT = r"""# Jalankan: gnuplot plot.gp
set datafile missing "NaN"
set grid
set terminal pngcairo size 1000,650 enhanced font "Arial,12"

# 1. Periode vs posisi poros
set output "grafik_periode.png"
set title "Periode terhadap posisi poros"
set xlabel "x_p (m)"
set ylabel "T (s)"
set yrange [@YLO@:@YHI@]
set arrow 1 from @XCM@, graph 0 to @XCM@, graph 1 nohead dt 2 lc rgb "#2e8b57"
plot "periode_teori.txt" using 1:4 with lines lw 2 lc rgb "#1f77b4" title "Teori sudut kecil", \
     "" using 1:5 with lines lw 2 dt 3 lc rgb "#9467bd" title "Teori amplitudo @TH@ deg", \
     "data_eksperimen.txt" using 1:2 with points pt 7 ps 1.2 lc rgb "#ff7f0e" title "Data eksperimen"
unset arrow
set yrange [*:*]

# 2. Teorema sumbu sejajar
set output "grafik_sumbu_sejajar.png"
set title "Teorema Sumbu Sejajar: Ip = Icm + M d^2"
set xlabel "d^2 (m^2)"
set ylabel "Ip (kg m^2)"
plot "sumbu_sejajar.txt" using 2:3 with lines lw 2 lc rgb "#1f77b4" title "Teori: Ip = Icm + M d^2", \
     "data_eksperimen.txt" using 4:5 with points pt 7 ps 1.2 lc rgb "#ff7f0e" title "Data eksperimen"
"""


def export_gnuplot(_=None):
    OUT_DIR.mkdir(exist_ok=True)
    xp = float(s_xp.val)
    th0 = float(s_th.val)
    d, Ip, T0 = (float(v) for v in period_arrays(xp))
    fac = amp_factor(math.radians(th0))

    with open(OUT_DIR / "parameter.txt", "w", encoding="utf-8") as f:
        f.write("# Parameter Bandul Fisis (SI)\n")
        for k, v in [
            ("L", L), ("m_rod", m_rod), ("m1", m1), ("m2", m2),
            ("x1", x1), ("x2", x2), ("g", g), ("M_total", M),
            ("x_cm", x_cm), ("I_cm", I_cm), ("x_p", xp), ("d", d),
            ("I_p", Ip), ("T0_teori", T0), ("theta0_deg", th0),
            ("T_amplitudo", T0 * fac if np.isfinite(T0) else float("nan")),
            ("T_simulasi", T_meas if T_meas is not None else float("nan")),
        ]:
            f.write(f"# {k:<15s} = {v:.10g}\n")

    xs = np.linspace(0.01, 0.59, 291)
    dd, Ipp, TT = period_arrays(xs)
    np.savetxt(
        OUT_DIR / "periode_teori.txt",
        np.column_stack([xs, dd, Ipp, TT, TT * fac]),
        fmt="%.8g",
        comments="# ",
        header="x_p[m]  d[m]  I_p[kg m^2]  T_teori[s]  T_amplitudo[s]",
    )

    d_e = np.abs(x_cm - x_exp)
    d2_e = d_e**2
    Ip_e = T_exp**2 * M * g * d_e / (4.0 * np.pi**2)
    np.savetxt(
        OUT_DIR / "data_eksperimen.txt",
        np.column_stack([x_exp, T_exp, d_e, d2_e, Ip_e]),
        fmt="%.8g",
        comments="# ",
        header="x_p[m]  T_exp[s]  d[m]  d^2[m^2]  I_p_exp[kg m^2]",
    )

    dg = np.linspace(0.0, 0.36, 181)
    np.savetxt(
        OUT_DIR / "sumbu_sejajar.txt",
        np.column_stack([dg, dg**2, I_cm + M * dg**2, np.full_like(dg, I_cm), M * dg**2]),
        fmt="%.8g",
        comments="# ",
        header="d[m]  d^2[m^2]  I_p[kg m^2]  I_cm[kg m^2]  M*d^2[kg m^2]",
    )

    Tc = TT[np.isfinite(TT)]
    ylo = 0.95 * float(Tc.min()) if Tc.size else 0.5
    yhi = min(float(Tc.max()), max(float(np.percentile(Tc, 98)) * 1.15, float(Tc.min()) * 1.6)) * 1.08 if Tc.size else 2.0

    gp = (
        GNUPLOT_SCRIPT
        .replace("@YLO@", f"{ylo:.4f}")
        .replace("@YHI@", f"{yhi:.4f}")
        .replace("@XCM@", f"{x_cm:.6f}")
        .replace("@TH@", f"{th0:.0f}")
    )
    (OUT_DIR / "plot.gp").write_text(gp, encoding="utf-8")

    status_text.set_text(f"Tersimpan di {OUT_DIR.name}/")
    status_text.set_color(C_GREEN)
    fig.canvas.draw_idle()


# ============================================================
# 9. EVENT HANDLER & LOOP ANIMASI
# ============================================================


def on_input_change(_=None):
    if is_resetting:
        return
    sync_body_from_sliders()
    reset_motion()
    refresh_static()
    refresh_pose()
    if not running:
        fig.canvas.draw_idle()


def toggle_pause(_):
    global running, last_wall
    running = not running
    last_wall = time.perf_counter()
    btn_pause.label.set_text("Pause" if running else "Play")
    fig.canvas.draw_idle()


def on_default(_):
    global is_resetting
    is_resetting = True
    s_xp.set_val(0.170)
    s_th.set_val(8.0)
    s_x1.set_val(DEFAULT_CFG["x1"])
    s_x2.set_val(DEFAULT_CFG["x2"])
    s_m1.set_val(DEFAULT_CFG["m1"])
    s_m2.set_val(DEFAULT_CFG["m2"])
    is_resetting = False
    on_input_change()
    status_text.set_text("Parameter default aktif")
    status_text.set_color(C_BLUE)


def on_reset_motion(_):
    reset_motion()
    refresh_pose()
    status_text.set_text("Gerak direset")
    status_text.set_color(C_YELLOW)
    if not running:
        fig.canvas.draw_idle()


for sl in ALL_SLIDERS:
    sl.on_changed(on_input_change)

btn_pause.on_clicked(toggle_pause)
btn_default.on_clicked(on_default)
btn_reset.on_clicked(on_reset_motion)
btn_export.on_clicked(export_gnuplot)
btn_calc.on_clicked(show_calculation)

ANIMATED_ARTISTS = (
    rod_line, nut1_patch, nut2_patch, hole1_patch, hole2_patch,
    cm_line, cm_dot, pivot_dot, kpi_Ts[0], kpi_Ts[1],
)


def animate(_):
    global theta, omega, sim_clock, acc, last_wall, last_cross, T_meas, T_shown

    now = time.perf_counter()
    dt_wall = min(now - last_wall, MAX_FRAME_DT)
    last_wall = now

    if running and cur_k > 0.0:
        acc += dt_wall
        while acc >= DT:
            prev_theta = theta
            theta, omega = rk4_step(theta, omega, cur_k, DT)
            sim_clock += DT
            acc -= DT

            if prev_theta < 0.0 <= theta:
                frac = (-prev_theta) / (theta - prev_theta) if (theta - prev_theta) != 0 else 0.0
                t_cross = (sim_clock - DT) + DT * frac
                if last_cross is not None:
                    T_meas = t_cross - last_cross
                last_cross = t_cross

        if T_meas is not None and T_meas != T_shown:
            T_shown = T_meas
            kpi_Ts[0].set_text(f"{T_meas:.4f} s")
            if np.isfinite(Tamp_now) and Tamp_now > 0.0:
                pct = 100.0 * (T_meas - Tamp_now) / Tamp_now
                kpi_Ts[1].set_text(f"vs T(amp): {pct:+.3f}%")

    refresh_pose()
    return ANIMATED_ARTISTS


# Inisialisasi awal
sync_body_from_sliders()
reset_motion()
refresh_static()
refresh_pose()

ani = FuncAnimation(fig, animate, interval=16, blit=True, cache_frame_data=False)

if __name__ == "__main__":
    plt.show()