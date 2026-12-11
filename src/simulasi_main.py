"""
Simulasi Bandul Fisis  -  pembuktian Teorema Sumbu Sejajar
Pembanding: Eur. J. Phys. 35 (2014) 025018
            "Physical pendulum - a simple experiment can give comprehensive
             information about a rigid body"

Fitur:
  * Input interaktif (poros, sudut awal, posisi & massa kedua washer)
  * Simulasi RK4 non-linear + pengukuran periode dari simulasi
  * Dashboard rumus yang angkanya berubah mengikuti input
  * Perbandingan dengan data eksperimen paper (+ fit linear I_p vs d^2)
  * Export file .txt + script plot.gp untuk GNUplot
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
# 1. PARAMETER BENDA (PAPER)
# ============================================================

L = 0.600
m_rod = 0.1840
r_rod = 0.006
ri, ro, h = 0.006, 0.016, 0.010
g = 9.80916

PAPER = dict(m1=0.0294, m2=0.0290, x1=0.490, x2=0.580)


def compute_body(m1, m2, x1, x2):
    """Massa total, posisi CM, dan I_cm (batang + 2 washer)."""
    M = m_rod + m1 + m2
    x_cm = (m_rod * L / 2 + m1 * x1 + m2 * x2) / M

    I_rod = (m_rod / 12) * (L**2 + 3 * r_rod**2)

    def I_nut(m):           # silinder berlubang, sumbu transversal
        return (m / 12) * (3 * (ro**2 + ri**2) + h**2)

    I_cm = (
        I_rod + m_rod * (L / 2 - x_cm) ** 2
        + I_nut(m1) + m1 * (x1 - x_cm) ** 2
        + I_nut(m2) + m2 * (x2 - x_cm) ** 2
    )
    return M, x_cm, I_cm


# State benda yang sedang aktif (diubah oleh slider)
m1, m2, x1, x2 = PAPER["m1"], PAPER["m2"], PAPER["x1"], PAPER["x2"]
M, x_cm, I_cm = compute_body(m1, m2, x1, x2)

# Konstanta konfigurasi paper (dipakai untuk mengolah data eksperimen)
M0, XCM0, ICM0 = compute_body(**PAPER)

# ============================================================
# 2. DATA EKSPERIMEN PAPER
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

# Olah data eksperimen -> I_p, d^2, T^2 d  (konfigurasi paper)
d_exp = np.abs(XCM0 - x_exp)
d2_exp = d_exp**2
Ip_exp = T_exp**2 * M0 * g * d_exp / (4 * np.pi**2)
T2d_exp = T_exp**2 * d_exp

# Fit linear:  I_p = a + b d^2     (a = I_cm,  b = M)
b_fit, a_fit = np.polyfit(d2_exp, Ip_exp, 1)
# Fit linear:  T^2 d = c + s d^2   (s = 4 pi^2 / g)
s_fit, c_fit = np.polyfit(d2_exp, T2d_exp, 1)
g_fit = 4 * np.pi**2 / s_fit

# ============================================================
# 3. MODEL FISIKA
# ============================================================


def agm(a, b):
    """Rata-rata aritmetika-geometri (untuk koreksi amplitudo besar)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    for _ in range(25):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return a


def amp_factor(theta0_rad):
    """T(theta0) / T0 = 1 / AGM(1, cos(theta0/2))  (eksak, tanpa scipy)."""
    return float(1.0 / agm(1.0, math.cos(theta0_rad / 2)))


def period_arrays(xp):
    """d, I_p, T (sudut kecil) untuk posisi poros xp (skalar / array)."""
    xp = np.asarray(xp, float)
    d = np.abs(x_cm - xp)
    Ip = I_cm + M * d**2
    ok = d > 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(ok, 2 * np.pi * np.sqrt(Ip / (M * g * np.where(ok, d, 1.0))), np.nan)
    return d, Ip, T


def rk4_step(phi, w, k, step):
    k1p = w
    k1w = -k * math.sin(phi)
    k2p = w + 0.5 * step * k1w
    k2w = -k * math.sin(phi + 0.5 * step * k1p)
    k3p = w + 0.5 * step * k2w
    k3w = -k * math.sin(phi + 0.5 * step * k2p)
    k4p = w + step * k3w
    k4w = -k * math.sin(phi + step * k3p)
    phi += step * (k1p + 2 * k2p + 2 * k3p + k4p) / 6
    w += step * (k1w + 2 * k2w + 2 * k3w + k4w) / 6
    return phi, w


# ============================================================
# 4. STATE SIMULASI
# ============================================================

DT = 0.004
T_WINDOW = 6.0
MAX_FRAME_DT = 0.1

theta = np.deg2rad(8.0)
omega = 0.0
time_s = 0.0
sim_clock = 0.0
acc = 0.0
last_wall = time.perf_counter()
running = True
BUSY = False

last_cross = None
T_meas = None
T_shown = "init"

trace_t, trace_theta = [], []

cur_xp = 0.17
cur_k = 0.0
Tamp_now = np.nan

try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()
OUT_DIR = BASE / "output_gnuplot"

# ============================================================
# 5. TEMA WARNA
# ============================================================

BG, PANEL, PANEL2 = "#0b1220", "#131c31", "#1c2842"
GRID, TXT, MUTED = "#2a3550", "#e6edf7", "#8b9ab8"
C_BLUE, C_ORANGE, C_PINK = "#38bdf8", "#fb923c", "#f472b6"
C_GREEN, C_YELLOW, C_PURPLE, C_RED = "#4ade80", "#facc15", "#a78bfa", "#f87171"
ROD_COL = "#cbd5e1"

plt.rcParams.update({
    "font.size": 9,
    "mathtext.fontset": "stix",
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TXT,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.alpha": 0.55,
    "grid.linewidth": 0.6,
    "text.color": TXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.facecolor": PANEL2,
    "legend.edgecolor": GRID,
    "legend.labelcolor": TXT,
})

fig = plt.figure(figsize=(16, 9.5), facecolor=BG)
try:
    fig.canvas.manager.set_window_title("Simulasi Bandul Fisis")
except Exception:
    pass

fig.text(0.03, 0.985, "Simulasi Bandul Fisis  ·  Pembuktian Teorema Sumbu Sejajar",
         fontsize=15, fontweight="bold", va="top", color=TXT)
fig.text(0.97, 0.982, "Pembanding: Eur. J. Phys. 35 (2014) 025018",
         fontsize=9, ha="right", va="top", color=MUTED)

# ============================================================
# 6. KARTU KPI
# ============================================================


def make_card(x, label, color):
    a = fig.add_axes([x, 0.875, 0.18, 0.08], facecolor=PANEL)
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
    for s in a.spines.values():
        s.set_visible(True)
        s.set_color(color)
        s.set_linewidth(1.2)
    a.text(0.05, 0.86, label, color=MUTED, fontsize=8, va="top", transform=a.transAxes)
    v = a.text(0.05, 0.46, "", color=color, fontsize=15, fontweight="bold",
               va="center", transform=a.transAxes)
    s = a.text(0.05, 0.08, "", color=MUTED, fontsize=7.5, va="bottom", transform=a.transAxes)
    return v, s


card_T0 = make_card(0.03, "PERIODE TEORI  T₀", C_BLUE)
card_Ts = make_card(0.22, "PERIODE SIMULASI (RK4)", C_PINK)
card_Ip = make_card(0.41, "MOMEN INERSIA  I_p", C_GREEN)
card_d = make_card(0.60, "JARAK POROS–CM  d", C_YELLOW)
card_err = make_card(0.79, "RMSE TEORI vs DATA PAPER", C_ORANGE)

# ============================================================
# 7. ANIMASI BANDUL
# ============================================================

ax = fig.add_axes([0.03, 0.30, 0.285, 0.55], facecolor=PANEL)
ax.set_aspect("equal")
ax.set_xlim(-0.45, 0.45)
ax.set_ylim(-0.68, 0.12)
ax.set_title("Animasi Bandul", fontweight="bold")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")

ax.fill_between([-0.18, 0.18], 0.0, 0.03, facecolor=PANEL2, edgecolor=MUTED,
                hatch="////", zorder=1)
ax.plot([0, 0], [0, -0.66], color=MUTED, lw=1, ls=":", zorder=1)

rod_line, = ax.plot([], [], lw=7, color=ROD_COL, solid_capstyle="butt", zorder=2)
nut1_patch = Circle((0, 0), ro, fc=C_BLUE, ec="#0c4a6e", lw=1.2, zorder=3)
nut2_patch = Circle((0, 0), ro, fc=C_ORANGE, ec="#7c2d12", lw=1.2, zorder=3)
hole1_patch = Circle((0, 0), ri, fc=ROD_COL, ec="none", zorder=4)
hole2_patch = Circle((0, 0), ri, fc=ROD_COL, ec="none", zorder=4)
for p in (nut1_patch, nut2_patch, hole1_patch, hole2_patch):
    ax.add_patch(p)

cm_line, = ax.plot([], [], "--", color=C_GREEN, lw=1, zorder=2)
cm_dot, = ax.plot([], [], "o", color=C_GREEN, ms=8, zorder=5)
pivot_dot, = ax.plot([], [], "o", color=C_RED, ms=9, zorder=6, mec="white", mew=1.2)
ax.legend([rod_line, pivot_dot, cm_dot], ["Batang", "Poros", "Pusat massa"],
          loc="lower right", framealpha=0.9, fontsize=8)

# ============================================================
# 8. GRAFIK T vs x_p
# ============================================================

axg = fig.add_axes([0.385, 0.610, 0.265, 0.240])
X_GRID = np.linspace(0.01, 0.59, 400)

th_line, = axg.plot([], [], color=C_BLUE, lw=2, label="Teori (sudut kecil)")
amp_line, = axg.plot([], [], color=C_PURPLE, lw=1.4, ls=":", label="Teori (amplitudo θ₀)")
axg.scatter(x_exp, T_exp, color=C_ORANGE, s=22, zorder=3, label="Data paper",
            edgecolor=BG, linewidth=0.5)
cmv_T = axg.axvline(x_cm, color=C_GREEN, lw=1, ls="--", alpha=0.8)
cursor, = axg.plot([], [], "o", color=C_RED, ms=8, zorder=4, mec="white", mew=1.2)
axg.set_title("Periode terhadap posisi poros", fontweight="bold")
axg.set_xlabel(r"Posisi poros $x_p$ (m)")
axg.set_ylabel("Periode T (s)")
axg.set_xlim(0, 0.6)
axg.legend(fontsize=7.5, loc="upper center")

# ============================================================
# 9. GRAFIK I_p vs d^2  (pembuktian sumbu sejajar)
# ============================================================

axp = fig.add_axes([0.385, 0.315, 0.265, 0.205])
D2_GRID = np.linspace(0, 0.13, 50)

Ip_line, = axp.plot([], [], color=C_BLUE, lw=2, label=r"Teori: $I_{cm}+Md^2$")
axp.plot(D2_GRID, a_fit + b_fit * D2_GRID, color=C_PINK, lw=1.4, ls="--",
         label="Fit data paper")
axp.scatter(d2_exp, Ip_exp, color=C_ORANGE, s=22, zorder=3, label=r"Data ($I_p$ dari $T$)",
            edgecolor=BG, linewidth=0.5)
icm_hline = axp.axhline(I_cm, color=C_GREEN, lw=1, ls=":")
drop_line, = axp.plot([], [], color=C_RED, lw=1, ls="--", alpha=0.8)
cursor_p, = axp.plot([], [], "o", color=C_RED, ms=8, zorder=4, mec="white", mew=1.2)
axp.set_title(r"Teorema sumbu sejajar:  $I_p = I_{cm} + M d^2$", fontweight="bold")
axp.set_xlabel(r"$d^2$ (m²)")
axp.set_ylabel(r"$I_p$ (kg m²)")
axp.set_xlim(0, 0.13)
axp.legend(fontsize=7.5, loc="upper left")

# ============================================================
# 10. GRAFIK SUDUT-WAKTU (live)
# ============================================================

axt = fig.add_axes([0.725, 0.705, 0.245, 0.145])
axt.set_xlim(0, T_WINDOW)
axt.set_ylim(-9, 9)
axt.axhline(0, color=MUTED, lw=0.8)
axt.set_title(r"Sudut $\theta(t)$", fontweight="bold")
axt.set_xlabel("Waktu (s)")
axt.set_ylabel("Sudut (°)")
trace_line, = axt.plot([], [], color=C_PINK, lw=1.6)

# ============================================================
# 11. DASBOR RUMUS
# ============================================================

axd = fig.add_axes([0.70, 0.13, 0.285, 0.51], facecolor=PANEL)
axd.set_xticks([])
axd.set_yticks([])
axd.grid(False)
for s in axd.spines.values():
    s.set_color(GRID)
axd.text(0.04, 0.975, "DASBOR RUMUS  ·  angka mengikuti input", color=MUTED,
         fontsize=8.5, fontweight="bold", va="top", transform=axd.transAxes)

N_LINES = 13
dash_txt = [
    axd.text(0.04, 0.915 - i * 0.066, "", fontsize=8.6, va="center",
             transform=axd.transAxes)
    for i in range(N_LINES)
]

# ============================================================
# 12. SLIDER & TOMBOL
# ============================================================


def mk_slider(rect, label, vmin, vmax, vinit, step, fmt, color):
    a = fig.add_axes(rect, facecolor=PANEL)
    a.grid(False)
    s = Slider(a, label, vmin, vmax, valinit=vinit, valstep=step, valfmt=fmt, color=color)
    s.track.set_facecolor(PANEL2)
    s.label.set_color(TXT)
    s.label.set_fontsize(8.5)
    s.valtext.set_color(TXT)
    s.valtext.set_fontsize(8.5)
    return s


fig.text(0.03, 0.245, "INPUT", color=MUTED, fontsize=9, fontweight="bold")
Y1, Y2, Y3 = 0.195, 0.135, 0.075
A1 = lambda y: [0.14, y, 0.18, 0.028]
A2 = lambda y: [0.49, y, 0.14, 0.028]

s_xp = mk_slider(A1(Y1), r"Posisi poros $x_p$ (m)", 0.01, 0.59, 0.17, 0.001, "%.3f", C_RED)
s_th = mk_slider(A2(Y1), "Sudut awal (°)", 2, 25, 8, 1, "%.0f", C_PINK)
s_x1 = mk_slider(A1(Y2), r"Posisi washer 1 $x_1$ (m)", 0.02, 0.58, PAPER["x1"], 0.005, "%.3f", C_BLUE)
s_x2 = mk_slider(A2(Y2), r"Posisi washer 2 $x_2$ (m)", 0.02, 0.58, PAPER["x2"], 0.005, "%.3f", C_ORANGE)
s_m1 = mk_slider(A1(Y3), r"Massa washer 1 $m_1$ (kg)", 0.0, 0.08, PAPER["m1"], 0.0001, "%.4f", C_BLUE)
s_m2 = mk_slider(A2(Y3), r"Massa washer 2 $m_2$ (kg)", 0.0, 0.08, PAPER["m2"], 0.0001, "%.4f", C_ORANGE)
ALL_SLIDERS = (s_xp, s_th, s_x1, s_x2, s_m1, s_m2)


def mk_button(x, label, color):
    a = fig.add_axes([x, 0.045, 0.065, 0.045])
    a.grid(False)
    b = Button(a, label, color=PANEL2, hovercolor=color)
    b.label.set_color(TXT)
    b.label.set_fontsize(8.5)
    return b


pause_btn = mk_button(0.70, "Pause", C_BLUE)
reset_btn = mk_button(0.772, "Reset", C_BLUE)
paper_btn = mk_button(0.844, "Paper", C_PURPLE)
export_btn = mk_button(0.916, "Export .txt", C_GREEN)
status = fig.text(0.70, 0.10, "", fontsize=8, color=C_GREEN, va="bottom")

# ============================================================
# 13. PEMBARUAN
# ============================================================


def is_paper_config():
    return (abs(m1 - PAPER["m1"]) < 1e-9 and abs(m2 - PAPER["m2"]) < 1e-9
            and abs(x1 - PAPER["x1"]) < 1e-9 and abs(x2 - PAPER["x2"]) < 1e-9)


def apply_inputs():
    global m1, m2, x1, x2, M, x_cm, I_cm
    m1, m2, x1, x2 = s_m1.val, s_m2.val, s_x1.val, s_x2.val
    M, x_cm, I_cm = compute_body(m1, m2, x1, x2)


def reset_motion():
    global theta, omega, time_s, sim_clock, acc, last_wall, last_cross, T_meas, T_shown
    theta = np.deg2rad(s_th.val)
    omega = 0.0
    time_s = 0.0
    sim_clock = 0.0
    acc = 0.0
    last_wall = time.perf_counter()
    last_cross = None
    T_meas = None
    T_shown = None
    trace_t.clear()
    trace_theta.clear()
    card_Ts[0].set_text("mengukur…")
    card_Ts[1].set_text("menunggu 2 lintasan nol")


def update_dashboard(xp, d, Ip, T0, fac, amp):
    ok = d > 1e-6 and np.isfinite(T0)
    k = math.sqrt(I_cm / M)
    Tmin = 2 * math.pi * math.sqrt(2 * k / g)
    Md2 = M * d * d
    err_a = 100 * (a_fit - I_cm) / I_cm
    err_b = 100 * (b_fit - M) / M

    lines = [
        (rf"$x_{{cm}}=\frac{{m_r\,L/2+m_1x_1+m_2x_2}}{{M}}={x_cm:.4f}\ \mathrm{{m}}$", C_YELLOW),
        (rf"$I_{{cm}}=\sum(I_i+m_id_i^2)={I_cm:.6f}\ \mathrm{{kg\,m^2}}$", C_YELLOW),
        (rf"$d=|x_{{cm}}-x_p|=|{x_cm:.4f}-{xp:.3f}|={d:.4f}\ \mathrm{{m}}$", TXT),
        (rf"$I_p=I_{{cm}}+Md^2={I_cm:.6f}+{M:.4f}\cdot{d:.4f}^2={Ip:.6f}$", C_GREEN),
    ]
    if ok:
        leq = Ip / (M * d)
        lines += [
            (r"$T_0=2\pi\sqrt{I_p/(M\,g\,d)}$", C_BLUE),
            (rf"$=2\pi\sqrt{{{Ip:.6f}/({M:.4f}\cdot{g:.3f}\cdot{d:.4f})}}={T0:.4f}\ \mathrm{{s}}$", C_BLUE),
            (rf"$\ell_{{eq}}=I_p/(Md)=k^2/d+d={leq:.4f}\ \mathrm{{m}}$", C_BLUE),
            (rf"$k=\sqrt{{I_{{cm}}/M}}={k:.4f}\ \mathrm{{m}},\ T_{{min}}=2\pi\sqrt{{2k/g}}={Tmin:.4f}\ \mathrm{{s}}$", C_PURPLE),
            (rf"$T(\theta_0)=T_0/\mathrm{{AGM}}(1,\cos\frac{{\theta_0}}{{2}})={T0 * fac:.4f}\ \mathrm{{s}}\ (\theta_0={amp:.0f}^\circ)$", C_PURPLE),
        ]
    else:
        lines += [
            (r"$T_0=2\pi\sqrt{I_p/(M\,g\,d)}$", C_BLUE),
            (r"$d\to0:\ \mathrm{poros\ di\ CM,\ tidak\ ada\ torsi\ pemulih}$", C_RED),
            (rf"$k=\sqrt{{I_{{cm}}/M}}={k:.4f}\ \mathrm{{m}}$", C_PURPLE),
            (rf"$T_{{min}}=2\pi\sqrt{{2k/g}}={Tmin:.4f}\ \mathrm{{s}}$", C_PURPLE),
            (r"$T(\theta_0)\ \mathrm{tidak\ terdefinisi}$", C_PURPLE),
        ]
    lines += [
        (r"$\mathrm{Fit\ data\ paper:}\ I_p=a+b\,d^2$", MUTED),
        (rf"$a=I_{{cm}}^{{fit}}={a_fit:.6f}\ \ [{err_a:+.1f}\%\ \mathrm{{vs\ model}}]$", C_ORANGE),
        (rf"$b=M^{{fit}}={b_fit:.4f}\ \ [{err_b:+.1f}\%\ \mathrm{{vs\ model}}]$", C_ORANGE),
        (rf"$g^{{fit}}=4\pi^2/\mathrm{{slope}}(T^2d\ \mathrm{{vs}}\ d^2)={g_fit:.3f}\ \mathrm{{m/s^2}}$", C_ORANGE),
    ]
    for t, (s, c) in zip(dash_txt, lines):
        t.set_text(s)
        t.set_color(c)


def update_static():
    global cur_xp, cur_k, Tamp_now
    xp = s_xp.val
    amp = s_th.val
    cur_xp = xp

    d, Ip, T0 = (float(v) for v in period_arrays(xp))
    cur_k = M * g * d / Ip if d > 1e-6 else 0.0
    fac = amp_factor(math.radians(amp))
    Tamp_now = T0 * fac if np.isfinite(T0) else np.nan

    # --- kurva T(x_p)
    _, _, Tc = period_arrays(X_GRID)
    th_line.set_data(X_GRID, Tc)
    amp_line.set_data(X_GRID, Tc * fac)
    cmv_T.set_xdata([x_cm, x_cm])
    Tmin_c = np.nanmin(Tc)
    axg.set_ylim(0.97 * Tmin_c, 1.5 * Tmin_c)
    if np.isfinite(T0):
        cursor.set_data([xp], [T0])
    else:
        cursor.set_data([], [])

    # --- kurva I_p(d^2)
    Ip_line.set_data(D2_GRID, I_cm + M * D2_GRID)
    icm_hline.set_ydata([I_cm, I_cm])
    axp.set_ylim(0, (I_cm + M * 0.13) * 1.08)
    cursor_p.set_data([d * d], [Ip])
    drop_line.set_data([d * d, d * d], [0, Ip])

    axt.set_ylim(-amp * 1.15, amp * 1.15)

    # --- RMSE vs data paper
    _, _, Tx = period_arrays(x_exp)
    rmse = float(np.sqrt(np.nanmean((Tx - T_exp) ** 2)))

    # --- kartu KPI
    card_T0[0].set_text(f"{T0:.4f} s" if np.isfinite(T0) else "∞")
    card_T0[1].set_text(f"T(θ₀={amp:.0f}°) = {Tamp_now:.4f} s" if np.isfinite(T0) else "poros tepat di CM")
    card_Ip[0].set_text(f"{Ip:.5f} kg·m²")
    card_Ip[1].set_text(f"I_cm {I_cm:.5f} + M d² {M * d * d:.5f}")
    card_d[0].set_text(f"{d:.4f} m")
    card_d[1].set_text(f"x_cm = {x_cm:.4f} m   x_p = {xp:.3f} m")
    card_err[0].set_text(f"{rmse * 1000:.2f} ms")
    card_err[1].set_text("25 titik data paper" if is_paper_config()
                         else "⚠ konfigurasi ≠ paper (data tdk berlaku)")

    update_dashboard(xp, d, Ip, T0, fac, amp)


def update_pose():
    xp = cur_xp
    st, ct = math.sin(theta), math.cos(theta)

    def pos(s):
        return s * st, -s * ct

    xa, ya = pos(-xp)
    xb, yb = pos(L - xp)
    rod_line.set_data([xa, xb], [ya, yb])

    c1, c2 = pos(x1 - xp), pos(x2 - xp)
    nut1_patch.center = c1
    hole1_patch.center = c1
    nut2_patch.center = c2
    hole2_patch.center = c2

    xc, yc = pos(x_cm - xp)
    cm_dot.set_data([xc], [yc])
    cm_line.set_data([0, xc], [0, yc])
    pivot_dot.set_data([0], [0])


# ============================================================
# 14. EXPORT UNTUK GNUPLOT
# ============================================================

GP_TEMPLATE = r'''# Jalankan:  gnuplot plot.gp
# Semua file data ada di folder yang sama dengan script ini.
set datafile missing "NaN"
set grid
set terminal pngcairo size 1000,650 enhanced font "Arial,12"

# ---------- 1. Periode vs posisi poros ----------
set output "grafik_periode.png"
set title "Periode terhadap posisi poros"
set xlabel "x_p (m)"
set ylabel "T (s)"
set yrange [@YLO@:@YHI@]
set arrow 1 from @XCM@, graph 0 to @XCM@, graph 1 nohead dt 2 lc rgb "#2e8b57"
plot "periode_teori.txt" using 1:4 with lines lw 2 lc rgb "#1f77b4" title "Teori (sudut kecil)", \
     "" using 1:5 with lines lw 2 dt 3 lc rgb "#9467bd" title "Teori (amplitudo @TH@ deg)", \
     "data_paper.txt" using 1:2 with points pt 7 ps 1.2 lc rgb "#ff7f0e" title "Data paper"
unset arrow
set yrange [*:*]

# ---------- 2. Teorema sumbu sejajar ----------
set output "grafik_sumbu_sejajar.png"
set title "Teorema sumbu sejajar:  I_p = I_{cm} + M d^2"
set xlabel "d^2 (m^2)"
set ylabel "I_p (kg m^2)"
a = @A@
b = @B@
plot "sumbu_sejajar.txt" using 2:3 with lines lw 2 lc rgb "#1f77b4" title "Teori", \
     "data_paper.txt" using 4:5 with points pt 7 ps 1.2 lc rgb "#ff7f0e" title "Data paper (dari T)", \
     a + b*x with lines dt 2 lw 2 lc rgb "#d62728" \
     title sprintf("Fit: I_{cm} = %.5f, M = %.4f", a, b)

# ---------- 3. Linearisasi T^2 d vs d^2  ->  g ----------
set output "grafik_linearisasi.png"
set title "Linearisasi: T^2 d = (4{/Symbol p}^2/g)(k^2 + d^2)"
set xlabel "d^2 (m^2)"
set ylabel "T^2 d (s^2 m)"
f(x) = c + s*x
fit f(x) "data_paper.txt" using 4:6 via c, s
plot "data_paper.txt" using 4:6 with points pt 7 ps 1.2 lc rgb "#ff7f0e" title "Data paper", \
     f(x) with lines lw 2 lc rgb "#d62728" \
     title sprintf("g = 4{/Symbol p}^2/slope = %.3f m/s^2", 4*pi**2/s)

# ---------- 4. Sudut vs waktu ----------
set output "grafik_sudut_waktu.png"
set title "Sudut terhadap waktu (x_p = @XP@ m)"
set xlabel "t (s)"
set ylabel "{/Symbol q} (deg)"
plot "sudut_waktu.txt" using 1:2 with lines lw 2 lc rgb "#d62728" title "RK4 non-linear", \
     "" using 1:4 with lines lw 1.5 dt 2 lc rgb "#1f77b4" title "Sudut kecil (analitik)"
'''


def export_all(_=None):
    OUT_DIR.mkdir(exist_ok=True)
    xp, th0 = s_xp.val, s_th.val
    d, Ip, T0 = (float(v) for v in period_arrays(xp))
    k_now = M * g * d / Ip if d > 1e-6 else 0.0
    fac = amp_factor(math.radians(th0))

    # 1. parameter
    with open(OUT_DIR / "parameter.txt", "w", encoding="utf-8") as f:
        f.write("# Parameter simulasi (SI)\n")
        for key, val in [
            ("L", L), ("m_rod", m_rod), ("m1", m1), ("m2", m2), ("x1", x1), ("x2", x2),
            ("g", g), ("M_total", M), ("x_cm", x_cm), ("I_cm", I_cm),
            ("x_p", xp), ("d", d), ("I_p", Ip), ("T0_teori", T0),
            ("theta0_deg", th0), ("T_amplitudo", T0 * fac),
            ("T_simulasi", T_meas if T_meas else float("nan")),
            ("fit_I_cm_a", a_fit), ("fit_M_b", b_fit), ("fit_g", g_fit),
            ("konfigurasi_paper", int(is_paper_config())),
        ]:
            f.write(f"# {key:<18s} = {val:.10g}\n")

    # 2. periode teori
    xs = np.arange(0.01, 0.5901, 0.002)
    dd, Ipp, TT = period_arrays(xs)
    np.savetxt(OUT_DIR / "periode_teori.txt",
               np.column_stack([xs, dd, Ipp, TT, TT * fac]),
               fmt="%.8g", comments="# ",
               header="x_p[m]  d[m]  I_p[kg m^2]  T_teori[s]  T_amplitudo[s]")

    # 3. data paper
    np.savetxt(OUT_DIR / "data_paper.txt",
               np.column_stack([x_exp, T_exp, d_exp, d2_exp, Ip_exp, T2d_exp]),
               fmt="%.8g", comments="# ",
               header="x_p[m]  T_exp[s]  d[m]  d^2[m^2]  I_p_exp[kg m^2]  T^2*d[s^2 m]"
                      "   (d, I_p dihitung dengan M dan x_cm konfigurasi paper)")

    # 4. sumbu sejajar (teori)
    dg = np.linspace(0, 0.36, 181)
    np.savetxt(OUT_DIR / "sumbu_sejajar.txt",
               np.column_stack([dg, dg**2, I_cm + M * dg**2, np.full_like(dg, I_cm), M * dg**2]),
               fmt="%.8g", comments="# ",
               header="d[m]  d^2[m^2]  I_p[kg m^2]  I_cm[kg m^2]  M*d^2[kg m^2]")

    # 5. sudut-waktu (integrasi terpisah 10 s agar reproducible)
    th, w = math.radians(th0), 0.0
    DTX, EVERY, N = 0.002, 5, 5000
    rows = [(0.0, th0, 0.0, th0)]
    w0 = math.sqrt(k_now)
    for i in range(1, N + 1):
        th, w = rk4_step(th, w, k_now, DTX)
        if i % EVERY == 0:
            t = i * DTX
            rows.append((t, math.degrees(th), math.degrees(w), th0 * math.cos(w0 * t)))
    np.savetxt(OUT_DIR / "sudut_waktu.txt", np.array(rows), fmt="%.8g", comments="# ",
               header="t[s]  theta_RK4[deg]  omega[deg/s]  theta_sudut_kecil[deg]")

    # 6. script gnuplot
    Tc = TT[np.isfinite(TT)]
    gp = (GP_TEMPLATE
          .replace("@YLO@", f"{0.97 * Tc.min():.4f}")
          .replace("@YHI@", f"{1.5 * Tc.min():.4f}")
          .replace("@XCM@", f"{x_cm:.6f}")
          .replace("@TH@", f"{th0:.0f}")
          .replace("@XP@", f"{xp:.3f}")
          .replace("@A@", f"{a_fit:.8g}")
          .replace("@B@", f"{b_fit:.8g}"))
    (OUT_DIR / "plot.gp").write_text(gp, encoding="utf-8")

    status.set_text(f"✔ 7 file tersimpan di  {OUT_DIR.name}/")
    status.set_color(C_GREEN)
    print(f"[export] file tersimpan di: {OUT_DIR}")
    fig.canvas.draw_idle()


# ============================================================
# 15. INTERAKSI
# ============================================================


def on_slider(_=None):
    if BUSY:
        return
    apply_inputs()
    reset_motion()
    update_static()
    update_pose()
    fig.canvas.draw_idle()


def toggle_pause(_):
    global running, last_wall
    running = not running
    last_wall = time.perf_counter()
    pause_btn.label.set_text("Pause" if running else "Play")
    fig.canvas.draw_idle()


def on_paper(_):
    global BUSY
    BUSY = True
    for s in ALL_SLIDERS:
        s.reset()
    BUSY = False
    on_slider()


for s in ALL_SLIDERS:
    s.on_changed(on_slider)
pause_btn.on_clicked(toggle_pause)
reset_btn.on_clicked(on_slider)
paper_btn.on_clicked(on_paper)
export_btn.on_clicked(export_all)

# ============================================================
# 16. ANIMASI (waktu nyata + blitting)
# ============================================================

ANIMATED = (rod_line, nut1_patch, nut2_patch, hole1_patch, hole2_patch,
            cm_line, cm_dot, pivot_dot, trace_line, card_Ts[0], card_Ts[1])


def animate(_):
    global theta, omega, time_s, sim_clock, acc, last_wall
    global last_cross, T_meas, T_shown

    now = time.perf_counter()
    elapsed = min(now - last_wall, MAX_FRAME_DT)
    last_wall = now

    if running:
        acc += elapsed
        while acc >= DT:
            prev = theta
            theta, omega = rk4_step(theta, omega, cur_k, DT)
            sim_clock += DT
            time_s += DT
            acc -= DT

            # periode terukur: selisih dua lintasan nol naik (interpolasi linier)
            if cur_k > 0 and prev < 0.0 <= theta:
                tc = sim_clock - DT + DT * (-prev) / (theta - prev)
                if last_cross is not None:
                    T_meas = tc - last_cross
                last_cross = tc

            if time_s > T_WINDOW:
                trace_t.clear()
                trace_theta.clear()
                time_s = 0.0
            trace_t.append(time_s)
            trace_theta.append(math.degrees(theta))

        trace_line.set_data(trace_t, trace_theta)

        if T_meas is not None and T_meas != T_shown:
            T_shown = T_meas
            card_Ts[0].set_text(f"{T_meas:.4f} s")
            if np.isfinite(Tamp_now):
                card_Ts[1].set_text(f"selisih vs T(θ₀): {100 * (T_meas - Tamp_now) / Tamp_now:+.3f} %")

    update_pose()
    return ANIMATED


# ============================================================
# 17. JALANKAN
# ============================================================

apply_inputs()
reset_motion()
update_static()
update_pose()

ani = FuncAnimation(fig, animate, interval=16, blit=True, cache_frame_data=False)

if __name__ == "__main__":
    plt.show()
