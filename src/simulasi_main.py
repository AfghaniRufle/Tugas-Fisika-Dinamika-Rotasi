import math
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

# ============================================================
# 1. PARAMETER BENDA DARI PAPER
# ============================================================

L = 0.600
m_rod = 0.1840
m1, m2 = 0.0294, 0.0290
x1, x2 = 0.490, 0.580

r_rod = 0.006
ri, ro, h = 0.006, 0.016, 0.010
g = 9.80916

M = m_rod + m1 + m2

# Posisi center of mass
x_cm = (m_rod * L / 2 + m1 * x1 + m2 * x2) / M

# Momen inersia terhadap center of mass
Irod_cm = (m_rod / 12) * (L**2 + 3 * r_rod**2)
Inut1_cm = (m1 / 12) * (3 * (ro**2 + ri**2) + h**2)
Inut2_cm = (m2 / 12) * (3 * (ro**2 + ri**2) + h**2)

I_cm = (
    Irod_cm
    + m_rod * (L / 2 - x_cm) ** 2
    + Inut1_cm + m1 * (x1 - x_cm) ** 2
    + Inut2_cm + m2 * (x2 - x_cm) ** 2
)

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

# ============================================================
# 3. MODEL FISIKA
# ============================================================


def physical_values(xp):
    d = abs(x_cm - xp)
    Ip = I_cm + M * d**2
    T = np.inf if d < 1e-8 else 2 * np.pi * np.sqrt(Ip / (M * g * d))
    return d, Ip, T


# ============================================================
# 4. RUNGE-KUTTA ORDE 4  (phi'' = -k sin(phi), k = M g d / Ip)
#    k dihitung SEKALI per posisi poros, bukan tiap langkah.
#    math.sin jauh lebih cepat daripada np.sin untuk skalar.
# ============================================================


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
# 5. KONDISI AWAL & STATE
# ============================================================

DT = 0.004          # langkah simulasi (s)
T_WINDOW = 6.0      # lebar grafik sudut-waktu (s)
MAX_FRAME_DT = 0.1  # batas waktu per frame agar tidak "loncat"

theta0_deg = 8.0
theta = np.deg2rad(theta0_deg)
omega = 0.0
time_s = 0.0
acc = 0.0
last_wall = time.perf_counter()
running = True

trace_t = []
trace_theta = []

# Parameter poros saat ini (diisi oleh update_static)
cur_xp = 0.17
cur_k = 0.0

# ============================================================
# 6. JENDELA & TAMPILAN UMUM
# ============================================================

plt.rcParams.update({
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BG = "#fafafa"
fig = plt.figure(figsize=(13, 8), facecolor=BG)
fig.canvas.manager.set_window_title("Simulasi Bandul Fisis")

# ============================================================
# 7. AREA ANIMASI BANDUL
# ============================================================

ax = fig.add_axes([0.04, 0.22, 0.44, 0.72], facecolor="white")
ax.set_aspect("equal")
ax.set_xlim(-0.45, 0.45)
ax.set_ylim(-0.68, 0.12)   # batang bisa menjuntai sampai 0.59 m dari poros
ax.set_title("Animasi Bandul Fisis", fontweight="bold")
ax.set_xlabel("Posisi horizontal (m)")
ax.set_ylabel("Posisi vertikal (m)")

# Penyangga (langit-langit) + garis kesetimbangan
ax.fill_between([-0.18, 0.18], 0.0, 0.03,
                facecolor="#d0d0d0", edgecolor="#808080", hatch="////", zorder=1)
ax.plot([0, 0], [0, -0.66], color="#b0b0b0", lw=1, ls=":", zorder=1)

# Batang
rod_line, = ax.plot([], [], lw=7, color="#37474f",
                    solid_capstyle="butt", zorder=2)

# Washer (cincin: lingkaran luar + lubang)
nut1_patch = Circle((0, 0), ro, fc="tab:blue", ec="#0d3c61", lw=1.2, zorder=3)
nut2_patch = Circle((0, 0), ro, fc="tab:orange", ec="#7a3e00", lw=1.2, zorder=3)
hole1_patch = Circle((0, 0), ri, fc="white", ec="none", zorder=4)
hole2_patch = Circle((0, 0), ri, fc="white", ec="none", zorder=4)
for p in (nut1_patch, nut2_patch, hole1_patch, hole2_patch):
    ax.add_patch(p)

# Garis poros-CM, titik CM, titik poros
cm_line, = ax.plot([], [], "--", color="green", lw=1, zorder=2)
cm_dot, = ax.plot([], [], "o", color="green", ms=8, zorder=5)
pivot_dot, = ax.plot([], [], "o", color="red", ms=9, zorder=6,
                     mec="white", mew=1.2)

ax.legend([rod_line, pivot_dot, cm_dot],
          ["Batang", "Poros", "Center of Mass"],
          loc="lower right", framealpha=0.9)

# ============================================================
# 8. GRAFIK PERIODE TERHADAP POSISI POROS (statis)
# ============================================================

axg = fig.add_axes([0.56, 0.62, 0.40, 0.31], facecolor="white")

x_theory = np.linspace(0.01, 0.59, 300)
T_theory = np.array([physical_values(x)[2] for x in x_theory])
valid = np.isfinite(T_theory)

axg.plot(x_theory[valid], T_theory[valid], label="Teori", color="tab:blue")
axg.scatter(x_exp, T_exp, label="Data paper", color="tab:orange", s=25, zorder=3)
cursor, = axg.plot([], [], "o", color="red", ms=8, zorder=4,
                   mec="white", mew=1.2)

axg.set_title("Periode terhadap Posisi Poros", fontweight="bold")
axg.set_xlabel(r"Posisi poros $x_p$ (m)")
axg.set_ylabel("Periode (s)")
axg.legend()

# ============================================================
# 9. GRAFIK SUDUT TERHADAP WAKTU (live)
# ============================================================

axt = fig.add_axes([0.56, 0.31, 0.40, 0.22], facecolor="white")
axt.set_xlim(0, T_WINDOW)
axt.set_ylim(-theta0_deg * 1.15, theta0_deg * 1.15)
axt.axhline(0, color="#999999", lw=0.8)
axt.set_title(r"Sudut $\theta(t)$", fontweight="bold")
axt.set_xlabel("Waktu (s)")
axt.set_ylabel("Sudut (°)")
trace_line, = axt.plot([], [], color="tab:red", lw=1.5)

# ============================================================
# 10. INFORMASI PARAMETER (diperbarui hanya saat slider berubah)
# ============================================================

info = fig.text(0.56, 0.235, "", fontsize=9, family="monospace",
                va="top", linespacing=1.4)

# ============================================================
# 11. SLIDER & TOMBOL
# ============================================================

pivot_slider = Slider(
    fig.add_axes([0.13, 0.125, 0.33, 0.025]),
    r"Posisi poros $x_p$ (m)", 0.01, 0.59, valinit=0.17, valstep=0.001
)
angle_slider = Slider(
    fig.add_axes([0.13, 0.075, 0.33, 0.025]),
    "Sudut awal (°)", 2, 25, valinit=theta0_deg, valstep=1
)

pause_btn = Button(fig.add_axes([0.80, 0.07, 0.07, 0.05]), "Pause")
reset_btn = Button(fig.add_axes([0.89, 0.07, 0.07, 0.05]), "Reset")

# ============================================================
# 12. FUNGSI PEMBARUAN
# ============================================================


def reset_motion():
    global theta, omega, time_s, acc, last_wall
    theta = np.deg2rad(angle_slider.val)
    omega = 0.0
    time_s = 0.0
    acc = 0.0
    last_wall = time.perf_counter()
    trace_t.clear()
    trace_theta.clear()


def update_static():
    """Dipanggil HANYA saat slider berubah (bukan tiap frame)."""
    global cur_xp, cur_k

    xp = pivot_slider.val
    cur_xp = xp
    d, Ip, T = physical_values(xp)
    cur_k = M * g * d / Ip if d >= 1e-8 else 0.0

    amp = angle_slider.val
    axt.set_ylim(-amp * 1.15, amp * 1.15)

    base = (
        f"Massa total    = {M:.4f} kg\n"
        f"Posisi CM      = {x_cm:.4f} m\n"
        f"Posisi poros   = {xp:.3f} m\n"
        f"Jarak poros-CM = {d:.4f} m\n"
        f"I_CM           = {I_cm:.6f} kg m²\n"
    )
    if np.isfinite(T):
        cursor.set_data([xp], [T])
        info.set_text(base +
                      f"I_p            = {Ip:.6f} kg m²\n"
                      f"Periode teori  = {T:.4f} s")
    else:
        cursor.set_data([], [])
        info.set_text(base +
                      "Poros tepat di CM:\n"
                      "tidak ada torsi pemulih.")


def update_pose():
    """Dipanggil tiap frame: hanya menggeser objek yang bergerak."""
    xp = cur_xp
    st, ct = math.sin(theta), math.cos(theta)

    def pos(s):
        return s * st, -s * ct

    xa, ya = pos(-xp)
    xb, yb = pos(L - xp)
    rod_line.set_data([xa, xb], [ya, yb])

    c1 = pos(x1 - xp)
    c2 = pos(x2 - xp)
    nut1_patch.center = c1
    hole1_patch.center = c1
    nut2_patch.center = c2
    hole2_patch.center = c2

    xc, yc = pos(x_cm - xp)
    cm_dot.set_data([xc], [yc])
    cm_line.set_data([0, xc], [0, yc])
    pivot_dot.set_data([0], [0])


# ============================================================
# 13. INTERAKSI
# ============================================================


def on_slider(_):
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


def on_reset(_):
    on_slider(None)


pivot_slider.on_changed(on_slider)
angle_slider.on_changed(on_slider)
pause_btn.on_clicked(toggle_pause)
reset_btn.on_clicked(on_reset)

# ============================================================
# 14. ANIMASI (waktu nyata + blitting)
# ============================================================

ANIMATED = (rod_line, nut1_patch, nut2_patch, hole1_patch, hole2_patch,
            cm_line, cm_dot, pivot_dot, trace_line)


def animate(_):
    global theta, omega, time_s, acc, last_wall

    now = time.perf_counter()
    elapsed = min(now - last_wall, MAX_FRAME_DT)
    last_wall = now

    if running:
        acc += elapsed
        while acc >= DT:
            theta, omega = rk4_step(theta, omega, cur_k, DT)
            time_s += DT
            acc -= DT

            if time_s > T_WINDOW:      # grafik penuh -> mulai dari kiri lagi
                trace_t.clear()
                trace_theta.clear()
                time_s = 0.0
            trace_t.append(time_s)
            trace_theta.append(math.degrees(theta))

        trace_line.set_data(trace_t, trace_theta)

    update_pose()
    return ANIMATED


# ============================================================
# 15. JALANKAN
# ============================================================

reset_motion()
update_static()
update_pose()

ani = FuncAnimation(fig, animate, interval=16, blit=True,
                    cache_frame_data=False)

plt.show()