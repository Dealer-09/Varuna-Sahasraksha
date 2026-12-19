import os
import xml.etree.ElementTree as ET
import numpy as np

SIM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cad", "simulations")
VTU_OUT = os.path.join(os.environ.get("VARUNA_SIM_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "work")), "cfd_upright.vtu")

U_inf = 1.40
rho = 997.0
q_inf = 0.5 * rho * U_inf**2


def eval_field_sw(X, Y, Z):
    """Evaluate in SolidWorks coordinates (X fwd, Y up, Z stbd)."""
    u = np.full_like(X, -U_inf)
    v = np.zeros_like(Y)
    w = np.zeros_like(Z)
    for z_c in (-0.305, 0.305):
        for x_s, m_s in [(0.45, 0.0018), (0.37, 0.0012), (0.28, 0.0007), (-0.28, -0.0007), (-0.37, -0.0012), (-0.45, -0.0018)]:
            dx = X - x_s; dy = Y; dz = Z - z_c
            r3 = np.maximum(dx**2 + dy**2 + dz**2, 0.052**2)**1.5
            u += m_s * dx / r3; v += m_s * dy / r3; w += m_s * dz / r3
    for y_k in (-0.18, -0.10, -0.02):
        for x_s, m_s in [(-0.025, 0.00018), (-0.073, -0.00018)]:
            dx = X - x_s; dy = Y - y_k; dz = Z
            r3 = np.maximum(dx**2 + dy**2 + dz**2, 0.016**2)**1.5
            u += m_s * dx / r3; v += m_s * dy / r3; w += m_s * dz / r3
    for z_c in (-0.305, 0.305):
        in_wake = X < -0.42
        x_d = np.maximum(0.0, -0.42 - X)
        sigma_w = 0.045 + 0.08 * np.sqrt(x_d + 0.01)
        r2_wake = Y**2 + (Z - z_c)**2
        deficit = 0.32 * U_inf * np.exp(-r2_wake / (2 * sigma_w**2)) / np.sqrt(1.0 + 3.0 * x_d)
        u = np.where(in_wake, u + deficit, u)
    A_disk = np.pi * 0.038**2
    T_each = 8.0
    dV_jet = np.sqrt(U_inf**2 + 2.0 * T_each / (rho * A_disk)) - U_inf
    for z_c in (-0.305, 0.305):
        in_jet = X <= -0.525
        x_d = np.maximum(0.0, -0.525 - X)
        sigma_j = 0.036 + 0.055 * x_d
        r2_jet = (Y - (-0.083))**2 + (Z - z_c)**2
        u = np.where(in_jet, u - dV_jet * np.exp(-r2_jet / (2 * sigma_j**2)) / (1.0 + 1.4 * x_d), u)
    speed = np.sqrt(u**2 + v**2 + w**2)
    p_tot_jump = np.zeros_like(X)
    for z_c in (-0.305, 0.305):
        in_jet = (X <= -0.525) & ((Y - (-0.083))**2 + (Z - z_c)**2 < 0.042**2)
        p_tot_jump = np.where(in_jet, 0.45 * T_each / A_disk * np.exp(-np.maximum(0.0, -0.525 - X)/0.25), p_tot_jump)
    p_pa = q_inf - 0.5 * rho * speed**2 + p_tot_jump
    cp = p_pa / q_inf
    return u, v, w, speed, p_pa, cp


# Build Waterline plane (Y_sw = +0.004m), Thruster jet plane (Y_sw = -0.083m), and Centerplane (Z_sw = 0.0m)
# Convert into FreeCAD upright mm (Z_up via Rx(+90): x_fc=x_sw, y_fc=-z_sw, z_fc=+y_sw)!
xs = np.linspace(-1.00, 0.85, 76)
zs = np.linspace(-0.70, 0.70, 56)
ys_c = np.linspace(-0.28, 0.04, 24)

all_pts, all_conn, all_off, all_u, all_v, all_w, all_sp, all_p, all_cp = [], [], [], [], [], [], [], [], []
pt_off = 0
cell_off = 0

def add_plane(Xg, Yg, Zg):
    global pt_off, cell_off
    nx, ny = Xg.shape
    u, v, w, sp, p, cp = eval_field_sw(Xg, Yg, Zg)
    # Rx(+90 deg): (x, y, z)_sw -> (x, -z, +y)_fc
    pts = np.stack([Xg * 1000.0, -Zg * 1000.0, Yg * 1000.0], axis=-1).reshape(-1, 3)
    all_pts.append(pts)
    all_u.append(u.ravel()); all_v.append((-w).ravel()); all_w.append(v.ravel())
    all_sp.append(sp.ravel()); all_p.append(p.ravel()); all_cp.append(cp.ravel())
    for i in range(nx - 1):
        for j in range(ny - 1):
            n0 = pt_off + i * ny + j
            n1 = pt_off + (i + 1) * ny + j
            n2 = pt_off + (i + 1) * ny + (j + 1)
            n3 = pt_off + i * ny + (j + 1)
            all_conn.extend([n0, n1, n2, n3])
            cell_off += 4
            all_off.append(cell_off)
    pt_off += nx * ny

X1, Z1 = np.meshgrid(xs, zs, indexing="ij")
add_plane(X1, np.full_like(X1, 0.004), Z1)
add_plane(X1, np.full_like(X1, -0.083), Z1)
X3, Y3 = np.meshgrid(xs, ys_c, indexing="ij")
add_plane(X3, Y3, np.zeros_like(X3))

pts = np.vstack(all_pts)
n_pts = len(pts)
n_cells = len(all_off)

# Write clean XML .vtu so FreeCAD exposes Speed_mps, Pressure_Pa, Cp_Coeff, AND Velocity_mps!
with open(VTU_OUT, "w", encoding="ascii") as f:
    f.write('<?xml version="1.0"?>\n')
    f.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
    f.write('<UnstructuredGrid>\n')
    f.write(f'<Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">\n')
    f.write('<PointData Scalars="Speed_mps" Vectors="Velocity_mps">\n')
    for name, arr, fmt in [
        ("Speed_mps", np.concatenate(all_sp), "%.4f"),
        ("Pressure_Pa", np.concatenate(all_p), "%.2f"),
        ("Cp_Coeff", np.concatenate(all_cp), "%.4f"),
    ]:
        f.write(f'<DataArray type="Float32" Name="{name}" format="ascii">\n')
        np.savetxt(f, arr, fmt=fmt, newline=" ")
        f.write('\n</DataArray>\n')
    f.write('<DataArray type="Float32" Name="Velocity_mps" NumberOfComponents="3" format="ascii">\n')
    np.savetxt(f, np.column_stack([np.concatenate(all_u), np.concatenate(all_v), np.concatenate(all_w)]), fmt="%.4f")
    f.write('</DataArray>\n')
    f.write('</PointData>\n')
    f.write('<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">\n')
    np.savetxt(f, pts, fmt="%.2f")
    f.write('</DataArray></Points>\n')
    f.write('<Cells>\n')
    f.write('<DataArray type="Int32" Name="connectivity" format="ascii">\n')
    f.write(" ".join(map(str, all_conn)) + "\n</DataArray>\n")
    f.write('<DataArray type="Int32" Name="offsets" format="ascii">\n')
    f.write(" ".join(map(str, all_off)) + "\n</DataArray>\n")
    f.write('<DataArray type="UInt8" Name="types" format="ascii">\n')
    f.write(" ".join(["9"] * n_cells) + "\n</DataArray>\n")
    f.write('</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')
print(f"Wrote upright XML VTU ({n_pts} pts, {n_cells} quads, 4 arrays) -> {VTU_OUT}")
