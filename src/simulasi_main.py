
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
x_cm = (m_rod * L/2 + m1*x1 + m2*x2) / M

# Momen inersia terhadap center of mass
Irod_cm = (m_rod/12) * (L**2 + 3*r_rod**2)

Inut1_cm = (m1/12) * (3*(ro**2 + ri**2) + h**2)
Inut2_cm = (m2/12) * (3*(ro**2 + ri**2) + h**2)

I_cm = (
    Irod_cm
    + m_rod*(L/2 - x_cm)**2
    + Inut1_cm + m1*(x1 - x_cm)**2
    + Inut2_cm + m2*(x2 - x_cm)**2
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
    Ip = I_cm + M*d**2

    if d < 1e-8:
        T = np.inf
    else:
        T = 2*np.pi*np.sqrt(Ip/(M*g*d))

    return d, Ip, T


def acceleration(phi, xp):

    d, Ip, _ = physical_values(xp)

    if d < 1e-8:
        return 0.0
    return -(M*g*d/Ip)*np.sin(phi)


# ============================================================
# 4. METODE RUNGE-KUTTA ORDE 4
# ============================================================

def rk4_step(phi, omega, xp, step):

    def f(p, v):
        return v, acceleration(p, xp)

    k1p, k1w = f(phi, omega)

    k2p, k2w = f(
        phi + 0.5*step*k1p,
        omega + 0.5*step*k1w
    )

    k3p, k3w = f(
        phi + 0.5*step*k2p,
        omega + 0.5*step*k2w
    )

    k4p, k4w = f(
        phi + step*k3p,
        omega + step*k3w
    )

    phi_new = phi + step*(k1p + 2*k2p + 2*k3p + k4p)/6

    omega_new = omega + step*(k1w + 2*k2w + 2*k3w + k4w)/6

    return phi_new, omega_new


# ============================================================
# 5. KONDISI AWAL
# ============================================================

theta0_deg = 8.0
dt = 0.002

theta = np.deg2rad(theta0_deg)
omega = 0.0
time_s = 0.0

trace_t = []
trace_theta = []

running = True


# ============================================================
# 6. MEMBUAT JENDELA GUI
# ============================================================

plt.rcParams.update({"font.size": 9})

fig = plt.figure(figsize=(13, 8))

fig.canvas.manager.set_window_title(
    "Simulasi Bandul Fisis"
)


# ============================================================
# 7. AREA ANIMASI BANDUL
# ============================================================

ax = fig.add_axes([0.05, 0.30, 0.43, 0.63])

ax.set_aspect("equal")
ax.set_xlim(-0.40, 0.40)
ax.set_ylim(-0.42, 0.42)

ax.set_title("Animasi Bandul Fisis")
ax.set_xlabel("Posisi horizontal (m)")
ax.set_ylabel("Posisi vertikal (m)")
ax.grid(True)

# Batang
rod_line, = ax.plot(
    [], [],
    linewidth=5,
    color="black"
)

# Washer
nut1_patch = Circle(
    (0, 0), 0.018,
    color="tab:blue"
)

nut2_patch = Circle(
    (0, 0), 0.018,
    color="tab:orange"
)

ax.add_patch(nut1_patch)
ax.add_patch(nut2_patch)

# Poros dan center of mass
pivot_dot, = ax.plot(
    [], [], "ro",
    markersize=8
)

cm_dot, = ax.plot(
    [], [], "go",
    markersize=7
)

cm_vertical, = ax.plot(
    [], [], "g--"
)

ax.legend(
    [rod_line, pivot_dot, cm_dot],
    ["Batang", "Poros", "Center of Mass"],
    loc="upper right"
)


# ============================================================
# 8. GRAFIK PERIODE TERHADAP POSISI POROS
# ============================================================

axg = fig.add_axes([0.55, 0.48, 0.40, 0.43])

# Menggunakan 300 titik seperti kode proyek sebelumnya
x_theory = np.linspace(0.01, 0.59, 300)

T_theory = np.array([
    physical_values(x)[2]
    for x in x_theory
])

valid = np.isfinite(T_theory)

axg.plot(
    x_theory[valid],
    T_theory[valid],
    label="Teori",
    color="tab:blue"
)

# Data eksperimen paper
axg.scatter(
    x_exp,
    T_exp,
    label="Data paper",
    color="tab:orange",
    s=25
)

# Penanda posisi poros saat ini
cursor, = axg.plot(
    [], [], "ro",
    markersize=8
)

axg.set_title("Periode terhadap Posisi Poros")
axg.set_xlabel("Posisi poros xₚ (m)")
axg.set_ylabel("Periode (s)")

axg.grid(True)
axg.legend()

# Skala otomatis dipertahankan agar puncak grafik tetap lancip


# ============================================================
# 9. INFORMASI PARAMETER
# ============================================================

info = fig.text(
    0.56, 0.395,
    "",
    fontsize=9,
    family="monospace",
    verticalalignment="top",
    linespacing=1.35
)


# ============================================================
# 10. SLIDER POSISI POROS DAN SUDUT AWAL
# ============================================================

slider_ax = fig.add_axes(
    [0.12, 0.16, 0.40, 0.025]
)

pivot_slider = Slider(
    slider_ax,
    "Posisi poros xₚ (m)",
    0.01,
    0.59,
    valinit=0.17,
    valstep=0.001
)

angle_ax = fig.add_axes(
    [0.12, 0.105, 0.40, 0.025]
)

angle_slider = Slider(
    angle_ax,
    "Sudut awal (°)",
    2,
    25,
    valinit=theta0_deg,
    valstep=1
)


# ============================================================
# 11. TOMBOL PAUSE DAN RESET
# ============================================================

pause_ax = fig.add_axes(
    [0.62, 0.12, 0.12, 0.055]
)

reset_ax = fig.add_axes(
    [0.78, 0.12, 0.12, 0.055]
)

pause_btn = Button(pause_ax, "Pause")
reset_btn = Button(reset_ax, "Reset")


# ============================================================
# 12. RESET GERAKAN BANDUL
# ============================================================

def reset_motion():

    global theta, omega, time_s
    global trace_t, trace_theta

    theta = np.deg2rad(angle_slider.val)
    omega = 0.0
    time_s = 0.0

    trace_t = []
    trace_theta = []


# ============================================================
# 13. MEMPERBARUI GAMBAR DAN INFORMASI
# ============================================================

def update_artists():

    xp = pivot_slider.val

    d, Ip, T = physical_values(xp)

    phi = theta

    def pos(s):
        return s*np.sin(phi), -s*np.cos(phi)

    # Posisi ujung batang
    sA = -xp
    sB = L - xp

    xa, ya = pos(sA)
    xb, yb = pos(sB)

    rod_line.set_data(
        [xa, xb],
        [ya, yb]
    )

    # Posisi washer
    for patch, s in [
        (nut1_patch, x1 - xp),
        (nut2_patch, x2 - xp)
    ]:

        xx, yy = pos(s)
        patch.center = (xx, yy)

    # Posisi poros
    pivot_dot.set_data([0], [0])

    # Posisi center of mass
    xc, yc = pos(x_cm - xp)

    cm_dot.set_data([xc], [yc])

    cm_vertical.set_data(
        [0, xc],
        [0, yc]
    )

    # Informasi parameter saat periode terdefinisi
    if np.isfinite(T):

        cursor.set_data([xp], [T])

        info.set_text(
            f"Massa total       = {M:.4f} kg\n"
            f"Posisi CM         = {x_cm:.4f} m\n"
            f"Posisi poros      = {xp:.3f} m\n"
            f"Jarak poros-CM    = {d:.4f} m\n"
            f"I_CM              = {I_cm:.6f} kg m²\n"
            f"I_p               = {Ip:.6f} kg m²\n"
            f"Periode teori     = {T:.4f} s\n"
            f"\n"
            f"xₚ = {xp:.3f} m    "
            f"d = {d:.3f} m    "
            f"T = {T:.3f} s"
        )

    # Informasi ketika poros tepat di CM
    else:

        cursor.set_data([], [])

        info.set_text(
            f"Massa total       = {M:.4f} kg\n"
            f"Posisi CM         = {x_cm:.4f} m\n"
            f"Posisi poros      = {xp:.3f} m\n"
            f"Jarak poros-CM    = 0 m\n"
            f"I_CM              = {I_cm:.6f} kg m²\n"
            "Poros tepat di CM:\n"
            "Tidak ada torsi pemulih."
        )

    return (
        rod_line,
        nut1_patch,
        nut2_patch,
        pivot_dot,
        cm_dot,
        cm_vertical,
        cursor
    )


# ============================================================
# 14. INTERAKSI SLIDER DAN TOMBOL
# ============================================================

def on_slider(_):

    reset_motion()
    update_artists()

    fig.canvas.draw_idle()


def toggle_pause(_):

    global running

    running = not running

    pause_btn.label.set_text(
        "Pause" if running else "Play"
    )

    fig.canvas.draw_idle()


def on_reset(_):

    reset_motion()
    update_artists()
    fig.canvas.draw_idle()


pivot_slider.on_changed(on_slider)
angle_slider.on_changed(on_slider)

pause_btn.on_clicked(toggle_pause)
reset_btn.on_clicked(on_reset)


# ============================================================
# 15. ANIMASI BANDUL MENGGUNAKAN RK4
# ============================================================

def animate(_):

    global theta, omega, time_s

    if running:

        xp = pivot_slider.val

        for _ in range(5):

            theta, omega = rk4_step(
                theta,
                omega,
                xp,
                dt
            )

            time_s += dt

        trace_t.append(time_s)
        trace_theta.append(np.rad2deg(theta))

    update_artists()

    return (
        rod_line,
        nut1_patch,
        nut2_patch,
        pivot_dot,
        cm_dot,
        cm_vertical,
        cursor
    )


# ============================================================
# 16. MENJALANKAN GUI
# ============================================================

ani = FuncAnimation(
    fig,
    animate,
    interval=20,
    blit=False,
    cache_frame_data=False
)

reset_motion()
update_artists()

plt.show()
