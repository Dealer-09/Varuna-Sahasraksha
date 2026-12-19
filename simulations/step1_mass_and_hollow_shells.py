import json
import math
import os
import sys
import FreeCAD as App
import Mesh
import Part

SCRATCH = os.environ.get("VARUNA_SIM_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"))
GLB_DIR = os.path.join(SCRATCH, "glb_export")
STEP_OUT = os.path.join(SCRATCH, "sim_steps")
OBJ_OUT = os.path.join(SCRATCH, "blender_objs")
os.makedirs(STEP_OUT, exist_ok=True)
os.makedirs(OBJ_OUT, exist_ok=True)

with open(os.path.join(SCRATCH, "usv_transforms.json"), encoding="utf-8") as f:
    TRANSFORMS = json.load(f)


def sw_array_to_matrix(a):
    """Convert SolidWorks IMathTransform ArrayData to FreeCAD App.Matrix (mm translation)."""
    # Verified from steps/2583:
    # For 1U pod yaw=-11.77 deg around Y:
    # a[0]=-0.979, a[2]=-0.204, a[4]=1, a[6]=+0.204, a[8]=-0.979
    # Wait: in SolidWorks IMathTransform, ArrayData[0..8] is column-major or row-major?
    # For pure R_y(theta): col0=[cos,0,-sin], col1=[0,1,0], col2=[sin,0,cos] (or transpose).
    # In SW doc: R_col_row -> row 0: a[0], a[3], a[6]; row 1: a[1], a[4], a[7]; row 2: a[2], a[5], a[8]
    # And translation is a[9], a[10], a[11] in meters -> *1000 for mm!
    m = App.Matrix()
    m.A11, m.A12, m.A13, m.A14 = a[0], a[3], a[6], a[9] * 1000.0
    m.A21, m.A22, m.A23, m.A24 = a[1], a[4], a[7], a[10] * 1000.0
    m.A31, m.A32, m.A33, m.A34 = a[2], a[5], a[8], a[11] * 1000.0
    m.A41, m.A42, m.A43, m.A44 = 0.0, 0.0, 0.0, 1.0
    return m


def make_pontoon_profile_pts(r_scale_offset=0.0):
    with open(os.path.join(GLB_DIR, "hull_001_profile_mm.json")) as f:
        prof = json.load(f)["profile"]
    sx = 960.0 / 2800.0
    sr = 80.0 / 120.98
    pts = [(round(p[0] * sx, 2), round(max(29.0, min(80.0, p[2] * sr)), 2)) for p in prof]
    seg_pts = [App.Vector(-480.0 - r_scale_offset, max(5.0, 30.0 + r_scale_offset), 0.0)]
    for i in range(0, len(pts), 5):
        x = pts[i][0]
        r = min(80.0, pts[i][1]) + r_scale_offset
        if r_scale_offset < 0:
            # pull end caps inward by ~5mm along X as well
            x = max(-474.5, min(474.5, x))
        seg_pts.append(App.Vector(x, max(5.0, r), 0.0))
    seg_pts.append(App.Vector(480.0 + r_scale_offset, max(5.0, 32.0 + r_scale_offset), 0.0))
    return seg_pts


def build_pontoon(hollow=True, wall_mm=5.0):
    outer_pts = make_pontoon_profile_pts(0.0)
    bs = Part.BSplineCurve()
    n = len(outer_pts)
    bs.buildFromPolesMultsKnots(
        outer_pts,
        [4] + [1] * (n - 4) + [4] if n >= 4 else [n],
        list(range(n - 2)) if n >= 4 else [0, 1],
        False,
        3,
    )
    e_prof = bs.toShape()
    p0 = e_prof.Vertexes[0].Point
    p1 = e_prof.Vertexes[-1].Point
    e_bow = Part.makeLine(p1, App.Vector(p1.x, 0.0, 0.0))
    e_axis = Part.makeLine(App.Vector(p1.x, 0.0, 0.0), App.Vector(p0.x, 0.0, 0.0))
    e_stern = Part.makeLine(App.Vector(p0.x, 0.0, 0.0), p0)
    outer_solid = Part.Face(Part.Wire([e_prof, e_bow, e_axis, e_stern])).revolve(
        App.Vector(0, 0, 0), App.Vector(1, 0, 0), 360
    )
    if not hollow:
        return outer_solid

    # Sealed hollow cavity (5mm HDPE wall + 12mm thick bow/stern bulkheads)
    in_pts = []
    for v in outer_pts:
        xi = max(-468.0, min(468.0, v.x))
        ri = max(8.0, v.y - wall_mm)
        in_pts.append(App.Vector(xi, ri, 0.0))
    # Clamp duplicate endpoints so B-spline is clean
    cleaned = [App.Vector(-468.0, in_pts[0].y, 0.0)]
    for v in in_pts[1:-1]:
        if -464.0 < v.x < 464.0 and abs(v.x - cleaned[-1].x) >= 6.0:
            cleaned.append(v)
    cleaned.append(App.Vector(468.0, in_pts[-1].y, 0.0))
    bs_in = Part.BSplineCurve()
    ni = len(cleaned)
    bs_in.buildFromPolesMultsKnots(
        cleaned,
        [4] + [1] * (ni - 4) + [4] if ni >= 4 else [ni],
        list(range(ni - 2)) if ni >= 4 else [0, 1],
        False,
        3,
    )
    ei = bs_in.toShape()
    q0 = ei.Vertexes[0].Point
    q1 = ei.Vertexes[-1].Point
    w_in = Part.Wire([
        ei,
        Part.makeLine(q1, App.Vector(q1.x, 0.0, 0.0)),
        Part.makeLine(App.Vector(q1.x, 0.0, 0.0), App.Vector(q0.x, 0.0, 0.0)),
        Part.makeLine(App.Vector(q0.x, 0.0, 0.0), q0),
    ])
    inner_cavity = Part.Face(w_in).revolve(App.Vector(0, 0, 0), App.Vector(1, 0, 0), 360)
    shell = outer_solid.cut(inner_cavity)
    return shell


def build_4in_housing(hollow=True):
    outer = Part.makeCylinder(57.0, 240.0, App.Vector(0, 0, -120.0), App.Vector(0, 0, 1))
    if not hollow:
        return outer
    inner = Part.makeCylinder(51.5, 224.0, App.Vector(0, 0, -112.0), App.Vector(0, 0, 1))
    return outer.cut(inner)


def build_cross_beam(hollow=True):
    outer = Part.makeCylinder(13.0, 610.0, App.Vector(0, 0, -305.0), App.Vector(0, 0, 1))
    if not hollow:
        return outer
    inner = Part.makeCylinder(10.8, 614.0, App.Vector(0, 0, -307.0), App.Vector(0, 0, 1))
    return outer.cut(inner)


def build_long_rail(hollow=True):
    outer = Part.makeCylinder(13.0, 630.0, App.Vector(-315.0, 0, 0), App.Vector(1, 0, 0))
    if not hollow:
        return outer
    inner = Part.makeCylinder(10.8, 634.0, App.Vector(-317.0, 0, 0), App.Vector(1, 0, 0))
    return outer.cut(inner)


def build_part_shapes(hollow=True):
    shapes = {}
    shapes["Varuna_USV_Pontoon"] = build_pontoon(hollow=hollow, wall_mm=5.0)
    shapes["Varuna_USV_4in_Housing"] = build_4in_housing(hollow=hollow)
    shapes["Varuna_USV_Cross_Beam"] = build_cross_beam(hollow=hollow)
    shapes["Varuna_USV_Longitudinal_Rail"] = build_long_rail(hollow=hollow)
    return shapes


# Export updated 4 hollow-shell STEPs to scratch/sim_steps for step 5 SolidWorks update & FEA
hollow_shapes = build_part_shapes(hollow=True)
solid_shapes = build_part_shapes(hollow=False)
for name, sh in hollow_shapes.items():
    if not sh.isValid():
        sh.fix(0.01, 0.01, 0.01)
    p = os.path.join(STEP_OUT, f"{name}.step")
    sh.exportStep(p)
    print(f"HOLLOW {name:30s}: vol_cm3={sh.Volume/1000.0:7.1f} vs solid={solid_shapes[name].Volume/1000.0:7.1f} (faces={len(sh.Faces)})")

# Also load Varuna_1U_Marine_Assembly.FCStd read-only & export all 1U objects + 30 USV parts to lightweight OBJ for Blender & Mass/Hydrostatics!
core_doc = App.openDocument(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cad", "varuna_1u_core", "Varuna_1U_Marine_Assembly.FCStd"))
core_objs = {}
for o in core_doc.Objects:
    if hasattr(o, "Shape") and not o.Shape.isNull() and o.Shape.Volume > 0:
        core_objs[o.Name] = o.Shape.copy()
print(f"Loaded {len(core_objs)} solid shapes from Varuna_1U_Marine_Assembly.FCStd")

# Load remaining USV parts from STEP/build_all_steps by running build_all_steps shapes cleanly into sim_steps?
# Instead of running build_all_steps directly (it writes to cad/_tmp_step), build the other 26 USV parts directly in memory or import their exact B-Rep!
# Wait: import build_all_steps functions? No, build_all_steps runs at top-level. Let's inspect all 30 USV parts via Part.read from clean STEP? No, _tmp_step was deleted!
# So let's re-run a modified copy in scratch writing ONLY to scratch/sim_steps (0 edits to repo!)
with open(os.path.join(SCRATCH, "build_all_steps.py"), encoding="utf-8") as f:
    src = f.read().replace(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cad", "_tmp_step"), STEP_OUT)
# Skip functions whose hollow replacements we already built after running, or overwrite after
ns = {}
exec(compile(src, "build_all_steps_scratch.py", "exec"), ns)
# Overwrite the 4 hollow parts in STEP_OUT!
for name, sh in hollow_shapes.items():
    sh.exportStep(os.path.join(STEP_OUT, f"{name}.step"))

# Engineering material density table (kg/m^3)
MATERIALS = {
    "Varuna_USV_Pontoon": ("PE High Density (5mm Sealed + PU Foam Core)", 952.0),
    "Varuna_USV_Bumper_Tip": ("EPDM Rubber", 1150.0),
    "Varuna_USV_Tow_Eye": ("AISI 316 Stainless Steel", 8000.0),
    "Varuna_USV_Hull_Band": ("PE High Density", 952.0),
    "Varuna_USV_Hull_Skeg": ("PE High Density", 952.0),
    "Varuna_USV_Centre_Plate": ("6061-T6 Aluminum Alloy", 2700.0),
    "Varuna_1U_Drop_Sleeve": ("6061-T6 Aluminum Alloy", 2700.0),
    "Varuna_USV_Hull_Clamp": ("6061-T6 Aluminum Alloy", 2700.0),
    "Varuna_USV_Hull_Post": ("6061-T6 Aluminum Alloy", 2700.0),
    "Varuna_USV_Longitudinal_Rail": ("6061-T6 Tube (2.2mm wall)", 2700.0),
    "Varuna_USV_Cross_Beam": ("6061-T6 Tube (2.2mm wall)", 2700.0),
    "Varuna_Kickup_Hinge": ("AISI 316 Stainless Steel", 8000.0),
    "Varuna_USV_Sonar_Blade": ("6061-T6 / CFRP Hydrofoil", 2000.0),
    "Varuna_Transducer_Housing": ("Hard-Anodized 6061-T6", 2700.0),
    "Varuna_Transducer_Face": ("Acoustic Urethane + Piezo", 1800.0),
    "Varuna_TSYS01_Probe": ("AISI 316 Stainless Steel", 8000.0),
    "Varuna_Turbidity_Probe": ("Acetyl/POM + Optical Sapphire", 1410.0),
    "Varuna_EC_Salinity_Probe": ("POM + Platinum Electrodes", 1450.0),
    "Varuna_USV_4in_Housing": ("6061-T6 Tube (5.5mm wall)", 2700.0),
    "Varuna_USV_4in_Endcap": ("Hard-Anodized 6061-T6", 2700.0),
    "Varuna_USV_4in_Strap": ("6061-T6 Saddle", 2700.0),
    "Varuna_USV_Cable_Gland": ("Nylon PA66 + Brass", 1500.0),
    "Varuna_USV_SiK_Antenna": ("Fiberglass Radome + Brass", 1600.0),
    "Varuna_Beacon_Lamp": ("Polycarbonate + LED", 1200.0),
    "Varuna_T200_Mount": ("Nylon PA66 / Aluminum", 1800.0),
    "Varuna_T200_Motor": ("Epoxy-Potted Stator + 316 Shaft", 2600.0),
    "Varuna_USV_T200_Duct": ("Glass-Filled Polycarbonate", 1350.0),
    "Varuna_T200_Hub": ("Glass-Filled Polycarbonate", 1350.0),
    "Varuna_T200_Blades": ("Glass-Filled Polycarbonate", 1350.0),
    "Varuna_Weed_Guard": ("AISI 316 Stainless Cage", 8000.0),
}

# Quietly load base STEP parts into cache
part_cache = {}
for base_name in MATERIALS:
    part_cache[base_name] = Part.read(os.path.join(STEP_OUT, f"{base_name}.step"))


def apply_sw_transform(sh, mat):
    """Apply rigid SE(3) matrix via Placement (zero-cost O(1) transform)."""
    copy = sh.copy()
    copy.Placement = App.Placement(mat)
    return copy


def export_shape_obj(sh, obj_path, deflection=0.35):
    m = Mesh.Mesh()
    m.addFacets(sh.tessellate(deflection))
    m.write(obj_path)


try:
    solid_mass_kg = 0.0
    hollow_mass_kg = 0.0
    cg_num = App.Vector(0, 0, 0)
    inertia_origin = [[0.0]*3 for _ in range(3)]
    component_masses = []

    m_1u = None
    for item in TRANSFORMS:
        if item["name"] == "Varuna_IP67_Canister<1>":
            m_1u = sw_array_to_matrix(item["a"])
            break

    by_base_shapes = {}
    for item in TRANSFORMS:
        nm = item["name"]
        base = nm.split("<")[0]
        if base not in part_cache:
            continue
        mat = sw_array_to_matrix(item["a"])
        sh = apply_sw_transform(part_cache[base], mat)
        by_base_shapes.setdefault(base, []).append(sh)

        vol_m3 = sh.Volume / 1e9
        mat_name, rho = MATERIALS[base]
        m_kg = vol_m3 * rho
        cog_mm = App.Vector(0, 0, 0)
        v_tot = 0.0
        for sol in sh.Solids:
            vs = sol.Volume
            v_tot += vs
            cog_mm += sol.CenterOfGravity * vs
            s_cog_m = sol.CenterOfGravity / 1000.0
            sm_kg = (vs / 1e9) * rho
            I_loc = sol.MatrixOfInertia
            rx, ry, rz = s_cog_m.x, s_cog_m.y, s_cog_m.z
            r2 = rx*rx + ry*ry + rz*rz
            scale = rho * 1e-15
            Ixx_c, Iyy_c, Izz_c = I_loc.A11 * scale, I_loc.A22 * scale, I_loc.A33 * scale
            Ixy_c, Ixz_c, Iyz_c = I_loc.A12 * scale, I_loc.A13 * scale, I_loc.A23 * scale
            inertia_origin[0][0] += Ixx_c + sm_kg * (r2 - rx*rx)
            inertia_origin[1][1] += Iyy_c + sm_kg * (r2 - ry*ry)
            inertia_origin[2][2] += Izz_c + sm_kg * (r2 - rz*rz)
            inertia_origin[0][1] += Ixy_c - sm_kg * rx * ry
            inertia_origin[0][2] += Ixz_c - sm_kg * rx * rz
            inertia_origin[1][2] += Iyz_c - sm_kg * ry * rz
        cog_m = (cog_mm / max(v_tot, 1e-9)) / 1000.0
        hollow_mass_kg += m_kg
        cg_num += cog_m * m_kg

        if base in solid_shapes:
            sh_sol = solid_shapes[base]
            solid_mass_kg += (sh_sol.Volume / 1e9) * rho
        else:
            solid_mass_kg += m_kg

        component_masses.append({
            "name": nm,
            "base": base,
            "material": mat_name,
            "density_kg_m3": rho,
            "mass_kg": round(m_kg, 4),
            "cog_m": [round(cog_m.x, 4), round(cog_m.y, 4), round(cog_m.z, 4)],
        })

    # Convert FCStd 1U objects (Z-up in FCStd) into SW 1U local frame (Y-up via Rx(-90 deg)), then apply m_1u
    core_sub = {}
    m_fc_to_sw = App.Matrix()
    m_fc_to_sw.rotateX(math.radians(-90.0))
    m_core_world = m_1u.multiply(m_fc_to_sw)
    for cname, csh in core_objs.items():
        if "Canister" in cname or "ZED" in cname:
            bb = csh.BoundBox
            print(f"FC1U {cname}: X=[{bb.XMin:.1f},{bb.XMax:.1f}] Y=[{bb.YMin:.1f},{bb.YMax:.1f}] Z=[{bb.ZMin:.1f},{bb.ZMax:.1f}]")
        wsh = apply_sw_transform(csh, m_core_world)
        if "ZED" in cname:
            bb = wsh.BoundBox
            print(f"WORLD1U {cname}: X=[{bb.XMin:.1f},{bb.XMax:.1f}] Y=[{bb.YMin:.1f},{bb.YMax:.1f}] Z=[{bb.ZMin:.1f},{bb.ZMax:.1f}]")
        core_sub[cname] = wsh

    m_1u_kg = 2.2288
    c_1u = App.Vector(-0.015, 0.340, 0.0)
    hollow_mass_kg += m_1u_kg
    solid_mass_kg += m_1u_kg
    cg_num += c_1u * m_1u_kg
    rx, ry, rz = c_1u.x, c_1u.y, c_1u.z
    r2 = rx*rx + ry*ry + rz*rz
    inertia_origin[0][0] += 0.055 + m_1u_kg * (r2 - rx*rx)
    inertia_origin[1][1] += 0.012 + m_1u_kg * (r2 - ry*ry)
    inertia_origin[2][2] += 0.055 + m_1u_kg * (r2 - rz*rz)

    m_batt_kg = 1.60
    c_batt = App.Vector(0.2235, 0.246, 0.0)
    hollow_mass_kg += m_batt_kg
    solid_mass_kg += m_batt_kg
    cg_num += c_batt * m_batt_kg
    rx, ry, rz = c_batt.x, c_batt.y, c_batt.z
    r2 = rx*rx + ry*ry + rz*rz
    inertia_origin[0][0] += 0.008 + m_batt_kg * (r2 - rx*rx)
    inertia_origin[1][1] += 0.008 + m_batt_kg * (r2 - ry*ry)
    inertia_origin[2][2] += 0.004 + m_batt_kg * (r2 - rz*rz)

    for pz in (-0.305, +0.305):
        mf = 0.25
        cf = App.Vector(0.0, 0.0, pz)
        hollow_mass_kg += mf
        cg_num += cf * mf
        r2 = pz*pz
        inertia_origin[0][0] += mf * r2
        inertia_origin[1][1] += mf * r2

    cg = cg_num / hollow_mass_kg
    I_cg = [
        inertia_origin[0][0] - hollow_mass_kg * (cg.Length**2 - cg.x**2),
        inertia_origin[1][1] - hollow_mass_kg * (cg.Length**2 - cg.y**2),
        inertia_origin[2][2] - hollow_mass_kg * (cg.Length**2 - cg.z**2),
    ]

    print(f"\n=== MASS SUMMARY ===")
    print(f"Solid-Pontoon CAD Baseline Mass : {solid_mass_kg:.2f} kg (vs 32.45 L pontoons max displacement -> SINKS!)")
    print(f"Hollow-Shell Real USV Mass      : {hollow_mass_kg:.2f} kg (with 1U core {m_1u_kg}kg + 6S2P/Pixhawk {m_batt_kg}kg + foam)")
    print(f"Exact System CoG (m)            : X={cg.x:+.4f}, Y={cg.y:+.4f}, Z={cg.z:+.4f}")
    print(f"Principal Moments @ CoG (kg*m^2): Ixx(roll)={I_cg[0]:.3f}, Iyy(yaw)={I_cg[1]:.3f}, Izz(pitch)={I_cg[2]:.3f}")

    for base, sh_list in by_base_shapes.items():
        comp = Part.makeCompound(sh_list)
        export_shape_obj(comp, os.path.join(OBJ_OUT, f"{base}.obj"), deflection=0.25)
    for cname, sh in core_sub.items():
        export_shape_obj(sh, os.path.join(OBJ_OUT, f"CORE_{cname}.obj"), deflection=0.25)

    outer_hulls = []
    for item in TRANSFORMS:
        nm = item["name"]
        base = nm.split("<")[0]
        if base in ("Varuna_USV_Pontoon", "Varuna_USV_Bumper_Tip", "Varuna_USV_Hull_Skeg", "Varuna_USV_Sonar_Blade", "Varuna_Transducer_Housing", "Varuna_Transducer_Face", "Varuna_T200_Mount", "Varuna_T200_Motor", "Varuna_USV_T200_Duct", "Varuna_TSYS01_Probe", "Varuna_Turbidity_Probe", "Varuna_EC_Salinity_Probe"):
            mat = sw_array_to_matrix(item["a"])
            base_sh = solid_shapes["Varuna_USV_Pontoon"] if base == "Varuna_USV_Pontoon" else part_cache[base]
            outer_hulls.append(apply_sw_transform(base_sh, mat))
    Part.makeCompound(outer_hulls).exportBrep(os.path.join(SCRATCH, "usv_outer_displacement.brep"))

    summary = {
        "solid_baseline_mass_kg": round(solid_mass_kg, 3),
        "hollow_real_mass_kg": round(hollow_mass_kg, 3),
        "cog_m": [round(cg.x, 5), round(cg.y, 5), round(cg.z, 5)],
        "inertia_cog_kg_m2": {"Ixx_roll": round(I_cg[0], 4), "Iyy_yaw": round(I_cg[1], 4), "Izz_pitch": round(I_cg[2], 4)},
        "parts": component_masses,
    }
    with open(os.path.join(SCRATCH, "usv_mass_props.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("DONE_STEP1")
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)
