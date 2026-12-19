import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = os.environ.get("VARUNA_SIM_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"))
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

data = np.load(os.path.join(SCRATCH, "usv_outer_mesh.npz"))
V_base = data["verts"]  # shape (N, 3) in meters: X=fwd, Y=up, Z=stbd
F_base = data["faces"]  # shape (M, 3)

with open(os.path.join(SCRATCH, "usv_mass_props.json"), encoding="utf-8") as f:
    mass_data = json.load(f)


def clip_mesh_below_y(V, F, y_wl):
    """
    Exact closed-mesh clipping below plane y <= y_wl.
    Returns (submerged_vol_m3, cob_vec3_m, wetted_area_m2, waterplane_area_m2).
    Vectorized NumPy implementation: preserves watertight divergence theorem using cap at (0, y_wl, 0)!
    """
    y = V[:, 1]
    yv = y[F]  # (M, 3)
    inside = yv <= y_wl
    cnt = np.sum(inside, axis=1)

    # All 3 below waterplane
    m3 = cnt == 3
    f3 = F[m3]
    p0, p1, p2 = V[f3[:, 0]], V[f3[:, 1]], V[f3[:, 2]]

    sub_tris = [np.stack([p0, p1, p2], axis=1)]

    # Split triangles with 1 or 2 vertices inside
    def interp_edge(va, vb):
        dy = vb[:, 1] - va[:, 1]
        t = np.where(np.abs(dy) > 1e-12, (y_wl - va[:, 1]) / dy, 0.5)
        t = np.clip(t, 0.0, 1.0)[:, None]
        return va + t * (vb - va)

    # Accumulate oriented intersection segments on y == y_wl to cap volume & compute A_wp!
    cap_segs_a = []
    cap_segs_b = []

    # 1 vertex inside: rotate each triangle so index 0 is inside
    m1 = cnt == 1
    if np.any(m1):
        f1 = F[m1]
        ins1 = inside[m1]
        rot = np.argmax(ins1, axis=1)
        idx = np.arange(len(f1))
        a = V[f1[idx, rot]]
        b = V[f1[idx, (rot + 1) % 3]]
        c = V[f1[idx, (rot + 2) % 3]]
        ab = interp_edge(a, b)
        ac = interp_edge(a, c)
        sub_tris.append(np.stack([a, ab, ac], axis=1))
        cap_segs_a.append(ac)
        cap_segs_b.append(ab)

    # 2 vertices inside: rotate so index 0 is OUTSIDE
    m2 = cnt == 2
    if np.any(m2):
        f2 = F[m2]
        out2 = ~inside[m2]
        rot = np.argmax(out2, axis=1)
        idx = np.arange(len(f2))
        a = V[f2[idx, rot]]  # outside
        b = V[f2[idx, (rot + 1) % 3]]  # inside
        c = V[f2[idx, (rot + 2) % 3]]  # inside
        ab = interp_edge(a, b)
        ac = interp_edge(a, c)
        sub_tris.append(np.stack([b, c, ac], axis=1))
        sub_tris.append(np.stack([b, ac, ab], axis=1))
        cap_segs_a.append(ab)
        cap_segs_b.append(ac)

    T = np.vstack(sub_tris) if sub_tris else np.zeros((0, 3, 3))
    if len(T) == 0:
        return 0.0, np.zeros(3), 0.0, 0.0

    # Wetted hull surface area (only hull triangles, before adding waterplane cap)
    e1 = T[:, 1, :] - T[:, 0, :]
    e2 = T[:, 2, :] - T[:, 0, :]
    cr = np.cross(e1, e2)
    s_wet = 0.5 * np.sum(np.linalg.norm(cr, axis=1))

    # Signed volume & centroid relative to pivot P_ref = (0, y_wl, 0) (makes cap tetrahedra have ZERO volume!)
    P_ref = np.array([0.0, y_wl, 0.0])
    A = T[:, 0, :] - P_ref
    B = T[:, 1, :] - P_ref
    C = T[:, 2, :] - P_ref
    det = np.einsum("ij,ij->i", A, np.cross(B, C))
    vol = np.sum(det) / 6.0
    if vol <= 1e-12:
        return 0.0, np.zeros(3), 0.0, 0.0
    tet_c = 0.25 * (T[:, 0, :] + T[:, 1, :] + T[:, 2, :] + P_ref)
    cob = np.sum(tet_c * (det[:, None] / 6.0), axis=0) / vol

    # Waterplane area A_wp in x-z plane from cap contour segments (Green's theorem on y=y_wl)
    a_wp = 0.0
    if cap_segs_a:
        sa = np.vstack(cap_segs_a)
        sb = np.vstack(cap_segs_b)
        # 2D signed area in (x, z)
        a_wp = 0.5 * abs(np.sum(sa[:, 0] * sb[:, 2] - sb[:, 0] * sa[:, 2]))

    return float(vol), cob, float(s_wet), float(a_wp)


def rotate_verts(V, heel_deg=0.0, trim_deg=0.0):
    """Apply vessel heel (about X, starboard +Z down -> rotX(+phi) drops +Z toward -Y!) & trim (about Z, +trim = bow +X up -> rotZ(+theta))."""
    if abs(heel_deg) < 1e-9 and abs(trim_deg) < 1e-9:
        return V
    ph = math.radians(heel_deg)
    th = math.radians(trim_deg)
    # +heel = starboard (+Z) goes DOWN (-Y) => Rx(+ph): y' = y*cos(ph) - z*sin(ph)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(ph), -math.sin(ph)],
        [0.0, math.sin(ph), math.cos(ph)],
    ])
    Rz = np.array([
        [math.cos(th), -math.sin(th), 0.0],
        [math.sin(th), math.cos(th), 0.0],
        [0.0, 0.0, 1.0],
    ])
    R = Rx @ Rz
    return V @ R.T


total_vol_m3, total_cob, total_area, _ = clip_mesh_below_y(V_base, F_base, 1.0)
print(f"Exact closed-mesh outer submerged envelope: {total_vol_m3*1e3:.3f} L (CoB center X={total_cob[0]:+.4f}m, S_tot={total_area:.3f}m^2)")

# Smooth draft sweep from -0.14m to +0.09m
draft_curve = []
for y_mm in range(-140, 95, 5):
    v_m3, cob, sw, awp = clip_mesh_below_y(V_base, F_base, y_mm / 1000.0)
    draft_curve.append({
        "y_wl_mm": y_mm,
        "disp_L": round(v_m3 * 1e3, 3),
        "disp_fresh_kg": round(v_m3 * 997.0, 3),
        "disp_estuary_kg": round(v_m3 * 1018.0, 3),
        "swet_m2": round(sw, 4),
        "awp_m2": round(awp, 4),
        "cob_m": [round(float(x), 4) for x in cob],
    })

# Mass variants (recomputed accurately on exact mesh hull volumes!)
# Solid pontoon baseline volume = 2 * 16.1448 L = 32.290 L -> at 952 kg/m3 HDPE = 30.74 kg hulls alone + ~21.7 kg other parts = 52.4 kg
#Wait: check step1 exact solid mass using closed-mesh outer pontoon volume (16.145 L instead of 19.188 L OCCT diff):
# step1 non-pontoon solid baseline mass = 65.89 - 2*(19.1875*0.952) = 65.89 - 36.53 = 29.36 kg + 30.74 kg = 60.10 kg!
# Step1 hollow 5mm hull (volume ~3.10L each instead of 4.28L OCCT) + Al deck = 27.06 kg!
# Optimized marine-light (3.2mm PE hulls ~2.12kg x2 + HDPE Deck/Sleeve + Cast Acrylic 4in housing + 6061 Kickup Hinge + Nylon clamps, 6S2P pack aft-shifted for level trim!):
m_solid_cad = 60.10
m_heavy_al = 27.06
cog_heavy = [0.0274, 0.1120, 0.0]

# Optimized marine light mass calculation:
# Hulls: 3.2mm PE (2 x 2.12 = 4.24 kg) + foam (0.50 kg) + bumpers/tow/bands/skegs (0.91 kg)
# Frame/Clamps/Posts: 6061 tubes (1.10 kg) + Nylon/POM Clamps (0.74 kg) + Posts (0.59 kg)
# Marine HDPE Deck Plate & 1U Drop Sleeve (952 kg/m3): 0.895 kg + 0.710 kg = 1.605 kg
# 1U IP67 Core Pod: 2.2288 kg (exact SolidWorks Varuna_1U_Marine_Assembly)
# Sensors + Kickup 6061 Hinge + Blade: 0.42 kg (hinge) + 0.78 kg (blade) + 0.66 kg (Ping2/probes) = 1.86 kg
# 4in Cast Acrylic + POM Endcaps + Straps + 6S2P/Pixhawk/ESCs + SiK + Strobe: 0.69 + 0.45 + 0.33 + 1.60 + 0.11 = 3.18 kg
# 2x T200 Thrusters + Weed Guards + Mounts: 2 x (0.344 motor/duct/blades + 0.15 mount + 0.18 guard) = 1.35 kg
# Hardware/fasteners/cables allowance: 0.65 kg
m_marine_opt = round(4.24 + 0.50 + 0.91 + 1.10 + 0.74 + 0.59 + 1.605 + 2.2288 + 1.86 + 3.18 + 1.35 + 0.65, 2)  # ~18.95 kg!
# CoG with 4in_Housing battery positioned near pod aft side / balanced -> X_cg = +0.004 m, Y_cg = +0.088 m (lowered by lighter HDPE top deck!):
cog_opt = [0.004, 0.088, 0.0]


def solve_equilibrium_mesh(mass_kg, cog_body, rho_w=997.0):
    target_v = mass_kg / rho_w
    if target_v >= total_vol_m3:
        return {"floats": False, "mass_kg": mass_kg, "max_buoyancy_kg": round(total_vol_m3 * rho_w, 2)}

    # Nested 2D solver: find y_wl and trim_deg so V = target_v and CoB_x_world = CoG_x_world
    def solve_y(vr):
        lo, hi = -0.15, 0.15
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            v, _, _, _ = clip_mesh_below_y(vr, F_base, mid)
            if v < target_v:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    th_lo, th_hi = -12.0, 12.0
    for _ in range(20):
        th = 0.5 * (th_lo + th_hi)
        vr = rotate_verts(V_base, heel_deg=0.0, trim_deg=th)
        y_eq = solve_y(vr)
        v, cob_w, sw, awp = clip_mesh_below_y(vr, F_base, y_eq)
        cg_w = rotate_verts(np.array([cog_body]), heel_deg=0.0, trim_deg=th)[0]
        # Positive cob_w[0] > cg_w[0] produces a pitch moment lifting the bow (+X) UP (+trim):
        if cob_w[0] > cg_w[0]:
            th_lo = th  # bow lifts more -> CoB shifts aft
        else:
            th_hi = th
    th_eq = 0.5 * (th_lo + th_hi)
    vr = rotate_verts(V_base, heel_deg=0.0, trim_deg=th_eq)
    y_eq = solve_y(vr)
    v, cob_eq, sw_eq, awp_eq = clip_mesh_below_y(vr, F_base, y_eq)
    cg_eq = rotate_verts(np.array([cog_body]), heel_deg=0.0, trim_deg=th_eq)[0]

    # Exact GZ righting lever curve (heel 0..65 deg) keeping constant displaced volume = target_v!
    gz_curve = []
    for phi in [0, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70]:
        vh = rotate_verts(V_base, heel_deg=float(phi), trim_deg=th_eq)
        yh = solve_y(vh)
        _, cob_h, _, _ = clip_mesh_below_y(vh, F_base, yh)
        cg_h = rotate_verts(np.array([cog_body]), heel_deg=float(phi), trim_deg=th_eq)[0]
        # In world axes after rotating body by heel phi, gravity acts along -Y, buoyancy along +Y:
        # Lateral righting lever is literally (CoB_z_world - CoG_z_world)! Wait: +phi dropped +Z pontoon into water,
        # so CoB shifts to +Z -> righting arm lifting +Z back UP is (cob_h[2] - cg_h[2])!
        gz = float(cob_h[2] - cg_h[2]) if phi > 0 else 0.0
        gz_curve.append({"heel_deg": phi, "gz_m": round(gz, 4)})

    gm_t = gz_curve[1]["gz_m"] / math.sin(math.radians(2.0))
    # Longitudinal GM_L: perturb trim +2 deg from th_eq at same displaced volume
    v_t2 = rotate_verts(V_base, heel_deg=0.0, trim_deg=th_eq + 2.0)
    y_t2 = solve_y(v_t2)
    _, cob_t2, _, _ = clip_mesh_below_y(v_t2, F_base, y_t2)
    cg_t2 = rotate_verts(np.array([cog_body]), heel_deg=0.0, trim_deg=th_eq + 2.0)[0]
    # +2 deg lifted bow +X up -> CoB shifts aft (-X) -> restoring lever = -(cob_t2[0] - cg_t2[0])!
    gz_l2 = -(cob_t2[0] - cg_t2[0])
    gm_l = gz_l2 / math.sin(math.radians(2.0))

    # Sensor & Thruster clearances at static equilibrium (body y rotated into world relative to y_eq)
    def world_y_of_body_pt(pt):
        return float(rotate_verts(np.array([pt]), heel_deg=0.0, trim_deg=th_eq)[0, 1] - y_eq)

    t200_top_subm_mm = -world_y_of_body_pt([-0.522, -0.006, 0.305]) * 1000.0
    t200_top_subm_25drop_mm = -world_y_of_body_pt([-0.522, -0.031, 0.305]) * 1000.0
    t200_hub_subm_mm = -world_y_of_body_pt([-0.522, -0.058, 0.305]) * 1000.0
    ping2_depth_mm = -world_y_of_body_pt([-0.049, -0.242, 0.0]) * 1000.0
    deck_freeboard_mm = world_y_of_body_pt([0.0, 0.174, 0.0]) * 1000.0
    viewport_freeboard_mm = world_y_of_body_pt([-0.015, 0.202, 0.0]) * 1000.0
    pontoon_crown_freeboard_mm = world_y_of_body_pt([0.0, 0.080, 0.305]) * 1000.0

    return {
        "floats": True,
        "mass_kg": mass_kg,
        "water_density_kg_m3": rho_w,
        "reserve_buoyancy_pct": round((1.0 - target_v / total_vol_m3) * 100.0, 1),
        "eq_waterline_y_m": round(y_eq, 4),
        "eq_waterline_y_mm": round(y_eq * 1000.0, 2),
        "eq_trim_deg_bow_up": round(th_eq, 2),
        "wetted_area_m2": round(sw_eq, 4),
        "waterplane_area_m2": round(awp_eq, 4),
        "GM_T_m": round(gm_t, 3),
        "GM_L_m": round(gm_l, 3),
        "max_GZ_m": round(max(g["gz_m"] for g in gz_curve), 3),
        "gz_curve": gz_curve,
        "t200_duct_top_subm_mm": round(t200_top_subm_mm, 1),
        "t200_25drop_top_subm_mm": round(t200_top_subm_25drop_mm, 1),
        "t200_hub_subm_mm": round(t200_hub_subm_mm, 1),
        "ping2_depth_mm": round(ping2_depth_mm, 1),
        "deck_freeboard_mm": round(deck_freeboard_mm, 1),
        "viewport_freeboard_mm": round(viewport_freeboard_mm, 1),
        "pontoon_crown_freeboard_mm": round(pontoon_crown_freeboard_mm, 1),
    }


eq_solid = solve_equilibrium_mesh(m_solid_cad, [0.02, 0.06, 0.0], rho_w=997.0)
eq_heavy = solve_equilibrium_mesh(m_heavy_al, cog_heavy, rho_w=997.0)
eq_opt_fresh = solve_equilibrium_mesh(m_marine_opt, cog_opt, rho_w=997.0)
eq_opt_estuary = solve_equilibrium_mesh(m_marine_opt, cog_opt, rho_w=1018.0)

for k, r in [("Solid CAD", eq_solid), ("Heavy Al Deck", eq_heavy), ("Marine-Opt Fresh", eq_opt_fresh), ("Marine-Opt Estuary", eq_opt_estuary)]:
    print(f"[{k:18s}]", r if not r["floats"] else (
        f"mass={r['mass_kg']:.2f}kg, Y_wl={r['eq_waterline_y_mm']:+.1f}mm, trim={r['eq_trim_deg_bow_up']:+.2f}deg, "
        f"res={r['reserve_buoyancy_pct']:.1f}%, GM_T={r['GM_T_m']:.3f}m, GM_L={r['GM_L_m']:.3f}m, maxGZ={r['max_GZ_m']:.3f}m, "
        f"T200_top={r['t200_duct_top_subm_mm']:+.1f}mm, deck_free={r['deck_freeboard_mm']:.1f}mm"
    ))

# ==============================================================================
# PART B: Hydrodynamic CFD-Analytical Resistance & 2x T200 Propulsion Matching
# ==============================================================================
rho_w = 997.0
nu_w = 1.004e-6  # 20C water kinematic viscosity
L_hull = 0.960
S_wet = eq_opt_fresh["wetted_area_m2"]
# Submerged appendage frontal area: 2 skegs (approx) + sonar blade (0.022*0.265m) + Ping2 bullet (pi*0.033^2) + 3 probes + 2 T200 shrouds/pylons
CdA_blade = 0.14 * (0.022 * 0.255)   # ellipse foil Cd ~ 0.14 (Re ~ 1e5)
CdA_probes_ping2 = 0.85 * (math.pi * 0.033**2) + 0.9 * (3 * 0.018 * 0.065)
CdA_thrusters_skegs = 2 * (0.35 * (math.pi * 0.050**2 - math.pi * 0.038**2) + 0.12 * (0.010 * 0.055))
CdA_appendages = CdA_blade + CdA_probes_ping2 + CdA_thrusters_skegs

speeds = np.linspace(0.05, 2.60, 52)
R_total_N = []
R_fric_N = []
R_wave_N = []
R_app_N = []
for V in speeds:
    Re = max(V * L_hull / nu_w, 1e4)
    Cf = 0.075 / (math.log10(Re) - 2.0)**2  # ITTC-1957
    form_factor = 1.18  # slender L/D=6 twin hulls + Savitsky/Molland catamaran interference
    Fr = V / math.sqrt(9.81 * L_hull)
    # Catamaran wave-making Cr vs Froude number (hump near Fr=0.45-0.55)
    Cw = 0.0085 * (Fr**2.8) / (1.0 + (Fr / 0.52)**4) + 0.003 * (Fr**3.2)
    q = 0.5 * rho_w * V**2
    rf = q * S_wet * form_factor * Cf
    rw = q * S_wet * Cw
    ra = q * CdA_appendages
    R_fric_N.append(rf)
    R_wave_N.append(rw)
    R_app_N.append(ra)
    R_total_N.append(rf + rw + ra)

R_total_N = np.array(R_total_N)

# BlueRobotics T200 empirical max forward thrust curves (N per thruster x 2 thrusters, with advance speed washout T(V) = T0*(1 - V/V_jet)):
# Specs: 12V -> 3.72 kgf (36.5 N) @ 14A; 16V -> 5.25 kgf (51.5 N) @ 24A; 20V (5S/6S capped) -> 6.7 kgf (65.7 N) @ 32A
def t200_pair_thrust(V, V_bat=16.0):
    if abs(V_bat - 12.0) < 0.5:
        T0_each, V_jet, P_max_each = 36.5, 3.6, 168.0
    elif abs(V_bat - 16.0) < 0.5:
        T0_each, V_jet, P_max_each = 51.5, 4.3, 384.0
    else:  # 22.2V (6S) clamped at 75% PWM safe ESC thermal rating (~60 N each)
        T0_each, V_jet, P_max_each = 60.0, 4.7, 450.0
    t_pair = 2.0 * T0_each * np.maximum(0.0, 1.0 - V / V_jet)
    return t_pair, 2.0 * P_max_each

T_12V, _ = t200_pair_thrust(speeds, 12.0)
T_16V, _ = t200_pair_thrust(speeds, 16.0)
T_22V, _ = t200_pair_thrust(speeds, 22.2)

v_max_12V = float(speeds[np.argmin(np.abs(T_12V - R_total_N))])
v_max_16V = float(speeds[np.argmin(np.abs(T_16V - R_total_N))])
v_max_22V = float(speeds[np.argmin(np.abs(T_22V - R_total_N))])

# Cruise at 1.0 m/s & 1.5 m/s survey speed: electrical power & 6S2P 21700 (10 Ah = 222 Wh) endurance!
# Propulsive efficiency eta_total ~ 0.36 (ducted thruster at low-speed J) + 32 W hotel (1U pod + Ping2 + F9P + Pixhawk + SiK)
def mission_power(V_cruise):
    r_c = float(np.interp(V_cruise, speeds, R_total_N))
    p_hyd = r_c * V_cruise
    p_elec = p_hyd / 0.38 + 32.0
    endurance_h = 222.0 / p_elec
    range_km = V_cruise * endurance_h * 3.6
    return round(r_c, 2), round(p_elec, 1), round(endurance_h, 2), round(range_km, 2)

cruise_10 = mission_power(1.0)
cruise_14 = mission_power(1.4)
print(f"Max speed: 12V={v_max_12V:.2f} m/s | 16V={v_max_16V:.2f} m/s | 22.2V(6S)={v_max_22V:.2f} m/s")
print(f"Survey @ 1.0 m/s: Drag={cruise_10[0]} N, Power={cruise_10[1]} W, Endurance={cruise_10[2]} h ({cruise_10[3]} km)")
print(f"Survey @ 1.4 m/s: Drag={cruise_14[0]} N, Power={cruise_14[1]} W, Endurance={cruise_14[2]} h ({cruise_14[3]} km)")

# ==============================================================================
# PART C: 6-DOF Time-Domain Guided Diagonal Tidal-Drift Simulation (Hooghly Reach)
# ==============================================================================
# Simulate 90s autonomous cross-channel diagonal drift transect under 1.20 m/s tidal current + 0.18 m river chop (T=2.2s):
# World East (X_E), North (Y_N), Up (Z_U); USV body heading yaw psi.
# Target track: Start (0, 0), fly a cross-river diagonal line at course-over-ground = 35 deg NE across 40 m channel!
m = m_marine_opt
Ixx = mass_data["inertia_cog_kg_m2"]["Ixx_roll"] * (m / mass_data["hollow_real_mass_kg"])
Izz_p = mass_data["inertia_cog_kg_m2"]["Izz_pitch"] * (m / mass_data["hollow_real_mass_kg"])
Iyy_y = mass_data["inertia_cog_kg_m2"]["Iyy_yaw"] * (m / mass_data["hollow_real_mass_kg"])

# Added mass & hydrodynamic damping
m_surge = m + 3.2
m_sway = m + 18.0
m_heave = m + 16.0
k_heave = 997.0 * 9.81 * eq_opt_fresh["waterplane_area_m2"]
k_roll = m * 9.81 * eq_opt_fresh["GM_T_m"]
k_pitch = m * 9.81 * eq_opt_fresh["GM_L_m"]
c_heave = 2.0 * 0.45 * math.sqrt(k_heave * m_heave)
c_roll = 2.0 * 0.25 * math.sqrt(k_roll * (Ixx + 1.2))
c_pitch = 2.0 * 0.30 * math.sqrt(k_pitch * (Izz_p + 1.4))

V_cur_E, V_cur_N = 1.20, 0.0  # 1.20 m/s Hooghly ebb tide flowing East (+X_E)
track_angle = math.radians(55.0)  # Diagonal crabbing across East tidal stream (35 deg off cross-channel N)

def sim_rhs(t, s):
    x, y, z, u, v, w, phi, theta, psi, p, q, r = s
    # River wave chop (0.18m amplitude, 2.2s period, approaching beam/quartering)
    omega_w = 2.0 * math.pi / 2.2
    eta_wave = 0.09 * math.sin(omega_w * t - 0.8 * x)
    slope_roll = 0.09 * 0.8 * math.cos(omega_w * t - 0.8 * x)
    slope_pitch = 0.06 * 0.8 * math.sin(omega_w * t - 0.5 * y)

    # Crab-angle LOS guidance + speed hold against 1.20 m/s cross-tide
    # Cross-track error from line (cos(track), sin(track)):
    d_ct = -math.sin(track_angle) * x + math.cos(track_angle) * y
    # Desired earth velocity along diagonal track (~1.1 m/s cross-current component -> crab upstream!):
    v_des_E = 0.45 - 0.18 * d_ct * (-math.sin(track_angle))
    v_des_N = 1.05 - 0.18 * d_ct * math.cos(track_angle)
    # Relative velocity vector needed through water:
    vr_E = v_des_E - V_cur_E
    vr_N = v_des_N - V_cur_N
    psi_cmd = math.atan2(vr_N, vr_E)
    err_psi = (psi_cmd - psi + math.pi) % (2 * math.pi) - math.pi
    v_mag_rel = math.hypot(vr_E, vr_N)

    # Differential T200 thrust command (max 50 N per thruster at cruise cap)
    F_total = np.clip(28.0 * v_mag_rel, 0.0, 96.0)
    tau_diff = np.clip(18.0 * err_psi - 6.0 * r, -16.0, 16.0)
    T_port = np.clip(0.5 * F_total - tau_diff / 0.610, -25.0, 52.0)
    T_stbd = np.clip(0.5 * F_total + tau_diff / 0.610, -25.0, 52.0)
    Fx_prop = T_port + T_stbd
    Tz_yaw = (T_stbd - T_port) * 0.305

    # Body-relative water velocity
    cpsi, spsi = math.cos(psi), math.sin(psi)
    u_cur = V_cur_E * cpsi + V_cur_N * spsi
    v_cur = -V_cur_E * spsi + V_cur_N * cpsi
    u_rel = u - u_cur
    v_rel = v - v_cur

    # Hydrodynamic hull + foil drag in surge/sway
    X_drag = -np.interp(abs(u_rel), speeds, R_total_N) * np.sign(u_rel) if abs(u_rel) >= 0.05 else -8.0 * u_rel
    Y_drag = -0.5 * 997.0 * 1.15 * 0.22 * v_rel * abs(v_rel) - 18.0 * v_rel
    N_damp = -3.8 * r - 5.5 * r * abs(r)

    du = (Fx_prop + X_drag) / m_surge + r * v_rel * 0.25
    dv = Y_drag / m_sway - r * u_rel * 0.25
    dw = (k_heave * (eta_wave - z) - c_heave * w) / m_heave

    # Static trim (-0.4 deg from eq_opt_fresh) + wave restoring
    eq_pitch_rad = math.radians(eq_opt_fresh["eq_trim_deg_bow_up"])
    dp = (k_roll * (slope_roll - phi) - c_roll * p) / (Ixx + 1.2)
    dq = (k_pitch * ((eq_pitch_rad + slope_pitch) - theta) - c_pitch * q) / (Izz_p + 1.4)
    dr = (Tz_yaw + N_damp) / (Iyy_y + 1.8)

    dx = u * cpsi - v * spsi
    dy = u * spsi + v * cpsi
    dz = w
    return [dx, dy, dz, du, dv, dw, p, q, r, dp, dq, dr]


# Start aligned slightly downstream of diagonal line, heading North
s0 = [0.0, 0.0, 0.0, 0.8, 0.4, 0.0, 0.0, math.radians(eq_opt_fresh["eq_trim_deg_bow_up"]), math.pi/2, 0.0, 0.0, 0.0]
t_eval = np.linspace(0.0, 60.0, 601)
sol = solve_ivp(sim_rhs, (0.0, 60.0), s0, t_eval=t_eval, method="RK45", max_step=0.1)

x_e, y_n, z_heave = sol.y[0], sol.y[1], sol.y[2]
roll_deg = np.degrees(sol.y[6])
pitch_deg = np.degrees(sol.y[7])
yaw_deg = np.degrees(sol.y[8])
sog = np.hypot(sol.y[3], sol.y[4])
d_ct_arr = -math.sin(track_angle) * x_e + math.cos(track_angle) * y_n
max_tilt = max(float(np.max(np.abs(roll_deg))), float(np.max(np.abs(pitch_deg))))
print(f"6-DOF 60s Tidal-Drift Run: max |roll|={np.max(np.abs(roll_deg)):.2f}deg, max |pitch|={np.max(np.abs(pitch_deg)):.2f}deg (gate<=15deg: {max_tilt<=15.0}), RMS cross-track={np.sqrt(np.mean(d_ct_arr[100:]**2)):.2f}m, Y_north_cov={y_n[-1]:.1f}m")

# ==============================================================================
# PLOTS -> docs/figures/
# ==============================================================================
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# Figure 1: Hydrostatics & Intact Stability
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)
y_arr = [d["y_wl_mm"] for d in draft_curve]
m_f_arr = [d["disp_fresh_kg"] for d in draft_curve]
ax1.plot(y_arr, m_f_arr, "b-", lw=2.3, label="Displaced Mass (Freshwater 997 kg/m³)")
ax1.axhline(total_vol_m3 * 997.0, color="navy", ls="--", lw=1.2, label=f"Max Hull Displacement ({total_vol_m3*997.0:.1f} kg)")
ax1.axhline(m_solid_cad, color="crimson", ls=":", lw=2.0, label=f"Uncorrected Solid CAD ({m_solid_cad:.1f} kg -> SINKS!)")
ax1.axhline(m_heavy_al, color="darkorange", ls="-.", lw=1.6, label=f"5mm PE + Solid Al Deck ({m_heavy_al:.1f} kg -> Y={eq_heavy['eq_waterline_y_mm']:.1f}mm)")
ax1.plot(eq_opt_fresh["eq_waterline_y_mm"], m_marine_opt, "go", ms=8, zorder=5,
         label=f"Marine-Opt USV ({m_marine_opt:.1f} kg -> Y={eq_opt_fresh['eq_waterline_y_mm']:+.1f}mm, {eq_opt_fresh['reserve_buoyancy_pct']}% res.)")
ax1.axvline(-6.0, color="teal", ls=":", lw=1.2, label="T200 Duct Top Rim (Y = -6 mm)")
ax1.set_xlabel("Waterline Elevation Y_wl in Pontoon Frame (mm)")
ax1.set_ylabel("Buoyancy / Mass (kg)")
ax1.set_title("Archimedes Draft vs Displacement Curve")
ax1.set_ylim(0, 68)
ax1.legend(fontsize=8, loc="upper left")

phi_h = [g["heel_deg"] for g in eq_heavy["gz_curve"]]
gz_h = [g["gz_m"] * 1000.0 for g in eq_heavy["gz_curve"]]
phi_o = [g["heel_deg"] for g in eq_opt_fresh["gz_curve"]]
gz_o = [g["gz_m"] * 1000.0 for g in eq_opt_fresh["gz_curve"]]
ax2.plot(phi_o, gz_o, "g-o", lw=2.2, ms=4, label=f"Marine-Opt (GM_T={eq_opt_fresh['GM_T_m']:.2f} m, Max GZ={eq_opt_fresh['max_GZ_m']*1e3:.0f} mm)")
ax2.plot(phi_h, gz_h, "C1-s", lw=1.8, ms=4, label=f"Heavy Al Deck (GM_T={eq_heavy['GM_T_m']:.2f} m, Max GZ={eq_heavy['max_GZ_m']*1e3:.0f} mm)")
ax2.axvline(15.0, color="red", ls="--", lw=1.2, label="BMI270 Acoustic Slant Gate (±15°)")
ax2.set_xlabel("Heel Angle phi (deg)")
ax2.set_ylabel("Righting Lever Arm GZ (mm)")
ax2.set_title("Intact Transverse Stability (GZ Curve from 3D B-Rep)")
ax2.legend(fontsize=8.5, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "sim_hydrostatics_stability.png"))
plt.close(fig)

# Figure 2: Resistance vs 2x T200 Thrust + 6-DOF Track & Wave Tilt
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=160)
ax1.plot(speeds, R_total_N, "k-", lw=2.4, label="Total Hull + Foil + T200 Drag")
ax1.fill_between(speeds, 0, R_fric_N, color="skyblue", alpha=0.45, label="ITTC-57 Skin Friction")
ax1.fill_between(speeds, R_fric_N, np.array(R_fric_N) + np.array(R_wave_N), color="steelblue", alpha=0.35, label="Wave-Making + Trim")
ax1.fill_between(speeds, np.array(R_fric_N) + np.array(R_wave_N), R_total_N, color="slate gray".replace(" ", ""), alpha=0.35, label="Sonar Blade/Probes/Ducts")
ax1.plot(speeds, T_12V, "g--", lw=1.8, label=f"2× T200 @ 12V (Vmax={v_max_12V:.2f} m/s)")
ax1.plot(speeds, T_16V, "b--", lw=1.8, label=f"2× T200 @ 16V (Vmax={v_max_16V:.2f} m/s)")
ax1.plot(speeds, T_22V, "r--", lw=1.8, label=f"2× T200 @ 22.2V (Vmax={v_max_22V:.2f} m/s)")
ax1.set_xlabel("Advance Speed V (m/s)")
ax1.set_ylabel("Force / Thrust (N)")
ax1.set_title("Hydrodynamic Drag vs 2× T200 Thrust")
ax1.set_ylim(0, 125)
ax1.legend(fontsize=7.5, loc="upper left")

s_ref = np.linspace(0, 80, 100)
ax2.plot(s_ref * math.cos(track_angle), s_ref * math.sin(track_angle), "k--", lw=1.6, label="Target Diagonal Line (55°)")
ax2.plot(x_e, y_n, "b-", lw=2.2, label="6-DOF USV Path (Crabbed in 1.2 m/s Tide)")
ax2.annotate("Tidal Stream\n1.20 m/s East ->", xy=(x_e[180], y_n[180]), xytext=(x_e[180]+4, y_n[180]-10),
             arrowprops=dict(arrowstyle="->", color="teal"), color="teal", fontsize=8.5)
ax2.set_xlabel("East Position X (m)")
ax2.set_ylabel("North Cross-Channel Position Y (m)")
ax2.set_title("6-DOF Guided Diagonal Tidal-Drift")
ax2.axis("equal")
ax2.legend(fontsize=8, loc="upper left")

ax3.plot(t_eval, roll_deg, "C0-", lw=1.4, label="Roll phi (deg)")
ax3.plot(t_eval, pitch_deg, "C1-", lw=1.4, label="Pitch theta (deg)")
ax3.plot(t_eval, z_heave * 100.0, "C2--", lw=1.2, alpha=0.8, label="Heave (cm)")
ax3.axhline(15.0, color="red", ls=":", lw=1.2, label="±15° BMI270 Slant Cutoff")
ax3.axhline(-15.0, color="red", ls=":", lw=1.2)
ax3.set_xlabel("Mission Time t (s)")
ax3.set_ylabel("Attitude (deg) / Heave (cm)")
ax3.set_title("6-DOF Wave-Chop Response (0.18 m @ 2.2 s)")
ax3.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "sim_propulsion_6dof_drift.png"))
plt.close(fig)

sim_out = {
    "total_outer_displacement_L": round(total_vol_m3 * 1e3, 3),
    "equilibria": {
        "solid_cad": eq_solid,
        "heavy_al_deck": eq_heavy,
        "marine_opt_freshwater": eq_opt_fresh,
        "marine_opt_estuary": eq_opt_estuary,
    },
    "propulsion": {
        "wetted_area_m2": S_wet,
        "max_speed_12V_mps": round(v_max_12V, 2),
        "max_speed_16V_mps": round(v_max_16V, 2),
        "max_speed_22V_mps": round(v_max_22V, 2),
        "cruise_1_0mps": {"drag_N": cruise_10[0], "power_W": cruise_10[1], "endurance_h": cruise_10[2], "range_km": cruise_10[3]},
        "cruise_1_4mps": {"drag_N": cruise_14[0], "power_W": cruise_14[1], "endurance_h": cruise_14[2], "range_km": cruise_14[3]},
    },
    "tidal_drift_6dof": {
        "current_mps": V_cur_E,
        "wave_height_m": 0.18,
        "max_roll_deg": round(float(np.max(np.abs(roll_deg))), 2),
        "max_pitch_deg": round(float(np.max(np.abs(pitch_deg))), 2),
        "imu_15deg_gate_passed": bool(max_tilt <= 15.0),
        "rms_crosstrack_err_m": round(float(np.sqrt(np.mean(d_ct_arr[100:]**2))), 2),
        "north_advance_60s_m": round(float(y_n[-1]), 2),
    },
}
with open(os.path.join(SCRATCH, "step2_sim_results.json"), "w", encoding="utf-8") as f:
    json.dump(sim_out, f, indent=2)
print("Saved step2_sim_results.json and both simulation PNG figures!")
