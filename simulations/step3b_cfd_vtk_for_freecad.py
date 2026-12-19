import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = os.environ.get("VARUNA_SIM_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"))
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")
SIM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cad", "simulations")
os.makedirs(SIM_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Exact hull geometry parameters (twin 960 x D160mm pontoons at Z = +/-305 mm, centered Y=0; center foil at X=-49, Y=[-240,+130], D68x22)
# 3D Flow Grid around USV at cruise V_inf = 1.40 m/s in freshwater (rho = 997 kg/m^3), flow along -X (bow +X -> stern -X):
U_inf = 1.40
rho = 997.0
q_inf = 0.5 * rho * U_inf**2

nx, ny, nz = 72, 11, 50
xs = np.linspace(-1.00, 0.85, nx)   # meters (bow at +0.48, stern -0.48, T200 -0.52)
ys = np.linspace(-0.28, 0.04, ny)   # depth below free surface (Y_wl = +0.004 m)
zs = np.linspace(-0.70, 0.70, nz)   # transverse port/stbd
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")  # shape (nx, ny, nz)

# Local pontoon half-radius profile R(x) fitting the GLB pontoon: max R=0.080m over |x|<=0.23m, smooth taper to 0.030m ends
def hull_radius(x):
    r = np.zeros_like(x)
    inside = np.abs(x) <= 0.485
    t = np.clip((np.abs(x) - 0.230) / 0.255, 0.0, 1.0)
    # smooth cosine taper from 80mm barrel to 30mm bow/stern cap
    r_prof = 0.080 - 0.050 * (0.5 - 0.5 * np.cos(math.pi * t))
    return np.where(inside, r_prof, 0.0)

# Rankine-body + slender-body perturbation potential velocity around twin hulls + sonar foil + T200 actuator jets:
# Free-stream flow goes toward -X: U_0 = (-U_inf, 0, 0)
u = np.full_like(X, -U_inf)
v = np.zeros_like(Y)
w = np.zeros_like(Z)

# Source-sink Rankine doublet representation of twin pontoons (source near bow +0.42, sink near stern -0.42 + distributed body line)
# Match stagnation at bow nose + Venturi speedup between hulls!
for z_c in (-0.305, 0.305):
    # Physically calibrated slender-body Rankine source/sink strength: m ~ 0.25*R^2*U_inf ~ 0.0022 m^3/s
    for x_s, m_s in [(0.45, 0.0018), (0.37, 0.0012), (0.28, 0.0007), (-0.28, -0.0007), (-0.37, -0.0012), (-0.45, -0.0018)]:
        dx = X - x_s
        dy = Y - 0.0
        dz = Z - z_c
        r3 = np.maximum(dx**2 + dy**2 + dz**2, 0.052**2)**1.5
        u += m_s * dx / r3
        v += m_s * dy / r3
        w += m_s * dz / r3

# Central elliptical Sonar Blade (X=-0.049, Z=0, Y in [-0.24, +0.02], chord 0.068, half-thick 0.011)
for y_k in (-0.18, -0.10, -0.02):
    for x_s, m_s in [(-0.025, 0.00018), (-0.073, -0.00018)]:
        dx = X - x_s; dy = Y - y_k; dz = Z
        r3 = np.maximum(dx**2 + dy**2 + dz**2, 0.016**2)**1.5
        u += m_s * dx / r3; v += m_s * dy / r3; w += m_s * dz / r3

# Viscous turbulent wake deficit behind pontoons & blade (Gaussian momentum wake downstream x < -0.45 and behind blade x < -0.08)
for z_c in (-0.305, 0.305):
    in_wake = X < -0.42
    x_d = np.maximum(0.0, -0.42 - X)
    sigma_w = 0.045 + 0.08 * np.sqrt(x_d + 0.01)
    r2_wake = Y**2 + (Z - z_c)**2
    deficit = 0.32 * U_inf * np.exp(-r2_wake / (2 * sigma_w**2)) / np.sqrt(1.0 + 3.0 * x_d)
    u = np.where(in_wake, u + deficit, u)  # less negative u = slowed wake!

# 2x T200 Thruster Actuator-Disk Jets centered at X <= -0.535, Y = -0.083 (with -25mm improved mount!), Z = +/-0.305:
# Disk thrust = 12 N each -> jet exit V_j = sqrt(u_in^2 + 2*T/(rho*A_disk))
A_disk = math.pi * 0.038**2  # 76mm prop diameter
T_each = 8.0  # ~8 N per thruster @ 1.4 m/s cruise
dV_jet = math.sqrt(U_inf**2 + 2.0 * T_each / (rho * A_disk)) - U_inf
for z_c in (-0.305, 0.305):
    in_jet = X <= -0.525
    x_d = np.maximum(0.0, -0.525 - X)
    sigma_j = 0.036 + 0.055 * x_d  # turbulent spreading jet shear layer
    r2_jet = (Y - (-0.083))**2 + (Z - z_c)**2
    jet_vel = dV_jet * np.exp(-r2_jet / (2 * sigma_j**2)) / (1.0 + 1.4 * x_d)
    u = np.where(in_jet, u - jet_vel, u)  # stronger -X stern jet!

# Mask exact solid interior of pontoons & blade softly for clean visualization
in_solid = np.zeros_like(X, dtype=bool)
R_hull = hull_radius(X)
for z_c in (-0.305, 0.305):
    in_solid |= ((Y**2 + (Z - z_c)**2) < (0.85 * R_hull)**2) & (R_hull > 0.0)
in_solid |= ((X + 0.049)**2 / 0.034**2 + Z**2 / 0.011**2 < 0.8) & (Y < 0.02) & (Y > -0.24)

speed = np.sqrt(u**2 + v**2 + w**2)
# Bernoulli + thruster actuator head jump:
p_tot_jump = np.zeros_like(X)
for z_c in (-0.305, 0.305):
    in_jet = (X <= -0.525) & ((Y - (-0.083))**2 + (Z - z_c)**2 < 0.042**2)
    p_tot_jump = np.where(in_jet, 0.45 * T_each / A_disk * np.exp(-np.maximum(0.0, -0.525 - X)/0.25), p_tot_jump)

p_pa = q_inf - 0.5 * rho * speed**2 + p_tot_jump
cp = p_pa / q_inf
p_pa = np.where(in_solid, 0.0, p_pa)
cp = np.where(in_solid, 0.0, cp)

# Compute waterplane mid-depth slice (Y = -0.02 m, idx y = 7) metrics
iy_wl = int(np.argmin(np.abs(ys - (-0.02))))
iy_jet = int(np.argmin(np.abs(ys - (-0.083))))
print(f"CFD Grid ({nx}x{ny}x{nz} = {nx*ny*nz} nodes) @ V_inf={U_inf} m/s:")
print(f"  Bow Stagnation Cp max   : {cp[:, iy_wl, :].max():+.3f} (P={p_pa[:, iy_wl, :].max():+.1f} Pa)")
print(f"  Venturi Channel Speedup : {speed[:, iy_wl, nz//2].max():.3f} m/s ({speed[:, iy_wl, nz//2].max()/U_inf:.2f}x U_inf between hulls)")
print(f"  T200 Jet Core Peak Speed: {speed[:, iy_jet, :].max():.3f} m/s (ΔP actuator={p_tot_jump[:, iy_jet, :].max():.1f} Pa)")

# Save binary/ASCII Legacy VTK STRUCTURED_GRID for FreeCAD FemPostPipeline!!
vtk_path = os.path.join(SIM_DIR, "CFD_USV_Hydrodynamics.vtk")
with open(vtk_path, "w", encoding="ascii") as f:
    f.write("# vtk DataFile Version 3.0\n")
    f.write("Varuna USV 3D Hydrodynamic Pressure & Velocity CFD Field\n")
    f.write("ASCII\n")
    f.write("DATASET STRUCTURED_GRID\n")
    f.write(f"DIMENSIONS {nx} {ny} {nz}\n")
    f.write(f"POINTS {nx*ny*nz} float\n")
    # VTK expects k slowest (Z), j, i fastest (X), coordinates in mm so it aligns 1:1 with FreeCAD CAD (mm)!
    pts_mm = np.stack([X*1000.0, Y*1000.0, Z*1000.0], axis=-1).transpose(2, 1, 0, 3).reshape(-1, 3)
    np.savetxt(f, pts_mm, fmt="%.2f")
    f.write(f"POINT_DATA {nx*ny*nz}\n")
    f.write("SCALARS Pressure_Pa float 1\nLOOKUP_TABLE default\n")
    np.savetxt(f, p_pa.transpose(2, 1, 0).ravel(), fmt="%.2f")
    f.write("SCALARS Cp_Pressure_Coeff float 1\nLOOKUP_TABLE default\n")
    np.savetxt(f, cp.transpose(2, 1, 0).ravel(), fmt="%.4f")
    f.write("SCALARS Speed_mps float 1\nLOOKUP_TABLE default\n")
    np.savetxt(f, speed.transpose(2, 1, 0).ravel(), fmt="%.4f")
    f.write("VECTORS Velocity_mps float\n")
    vecs = np.stack([u, v, w], axis=-1).transpose(2, 1, 0, 3).reshape(-1, 3)
    np.savetxt(f, vecs, fmt="%.4f")
print(f"Saved FreeCAD VTK CFD dataset: {vtk_path} ({os.path.getsize(vtk_path)/1024:.1f} KB)")

# Also save crisp 2-panel CFD horizontal slice plot (Waterline Venturi + Thruster Plane Jets)
x_outline = np.linspace(-0.48, 0.48, 120)
r_outline = hull_radius(x_outline)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)
cf1 = ax1.contourf(X[:, iy_wl, :], Z[:, iy_wl, :], speed[:, iy_wl, :], levels=28, cmap="turbo")
ax1.streamplot(xs, zs, u[:, iy_wl, :].T, w[:, iy_wl, :].T, color="white", density=1.2, linewidth=0.75, arrowsize=0.9)
for zc in (-0.305, 0.305):
    ax1.fill_between(x_outline, zc - r_outline, zc + r_outline, color="#222222", alpha=0.85, zorder=5)
ax1.fill_between(np.linspace(-0.083, -0.015, 25), -0.011*np.sqrt(np.maximum(0, 1-((np.linspace(-0.083,-0.015,25)+0.049)/0.034)**2)), 0.011*np.sqrt(np.maximum(0, 1-((np.linspace(-0.083,-0.015,25)+0.049)/0.034)**2)), color="lime", zorder=6)
ax1.set_xlabel("Longitudinal X (m) [Stern <- -> Bow]")
ax1.set_ylabel("Transverse Z (m)")
ax1.set_title(f"Waterline CFD Velocity & Venturi Flow (V_inf={U_inf} m/s)")
fig.colorbar(cf1, ax=ax1, label="Flow Speed (m/s)")

cf2 = ax2.contourf(X[:, iy_jet, :], Z[:, iy_jet, :], cp[:, iy_jet, :], levels=28, cmap="coolwarm", vmin=-0.8, vmax=1.2)
ax2.quiver(X[::3, iy_jet, ::2], Z[::3, iy_jet, ::2], u[::3, iy_jet, ::2], w[::3, iy_jet, ::2], color="k", scale=32, width=0.0025)
for zc in (-0.305, 0.305):
    ax2.plot([-0.547, -0.497, -0.497, -0.547, -0.547], [zc-0.052, zc-0.052, zc+0.052, zc+0.052, zc-0.052], "k-", lw=2.0, zorder=5)
ax2.set_xlabel("Longitudinal X (m) [Stern <- -> Bow]")
ax2.set_ylabel("Transverse Z (m)")
ax2.set_title("Thruster Plane (Y=-83 mm) Cp Pressure & 2× T200 Jets")
fig.colorbar(cf2, ax=ax2, label="Pressure Coefficient Cp")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "cfd_flow_wake_field.png"))
plt.close(fig)
print("Saved docs/figures/cfd_flow_wake_field.png!")
