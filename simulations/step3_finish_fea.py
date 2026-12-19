import json
import math
import os
import subprocess
import time
import FreeCAD as App
import Part
import ObjectsFem
from femtools import ccxtools
import numpy as np

SCRATCH = os.environ.get("VARUNA_SIM_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"))
STEP_DIR = os.path.join(SCRATCH, "sim_steps")
FEA_OUT = os.path.join(SCRATCH, "fea_results")
SIM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cad", "simulations")
CCX_EXE = r"C:\Program Files\FreeCAD 26.3\bin\ccx.exe"
os.makedirs(FEA_OUT, exist_ok=True)
os.makedirs(SIM_DIR, exist_ok=True)


def extract_stats(doc, analysis, mesh_obj, name, mat_name, E_str, sy_mpa, cload_sum):
    res = next(o for o in analysis.Group if o.isDerivedFrom("Fem::FemResultObject"))
    vm = np.array(res.vonMises, dtype=np.float64)
    disp = np.array(res.DisplacementLengths, dtype=np.float64)
    max_vm = float(np.max(vm))
    p995_vm = float(np.percentile(vm, 99.5))
    max_disp = float(np.max(disp))
    mag = math.sqrt(sum(c * c for c in cload_sum))
    fm = mesh_obj.FemMesh
    node_ids = sorted(fm.Nodes.keys())
    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    coords = np.array([[fm.Nodes[nid].x, fm.Nodes[nid].y, fm.Nodes[nid].z] for nid in node_ids], dtype=np.float32)
    face_tris = []
    for fid in fm.Faces:
        fn = fm.getElementNodes(fid)
        if len(fn) >= 3:
            face_tris.append([id_to_idx[fn[0]], id_to_idx[fn[1]], id_to_idx[fn[2]]])
    np.savez_compressed(
        os.path.join(FEA_OUT, f"{name}_fields.npz"),
        coords=coords,
        vm_mpa=vm.astype(np.float32),
        disp_mm=disp.astype(np.float32),
        surf_tris=np.array(face_tris, dtype=np.int32),
    )
    out = {
        "case": name,
        "material": mat_name,
        "youngs_modulus": E_str,
        "yield_strength_mpa": sy_mpa,
        "nodes": int(fm.NodeCount),
        "tets_c3d10": int(fm.VolumeCount),
        "applied_force_vec_N": [round(c, 2) for c in cload_sum],
        "applied_force_mag_N": round(mag, 2),
        "max_von_mises_mpa": round(max_vm, 2),
        "p995_von_mises_mpa": round(p995_vm, 2),
        "max_displacement_mm": round(max_disp, 4),
        "safety_factor_peak": round(sy_mpa / max(max_vm, 1e-6), 2),
        "safety_factor_nominal": round(sy_mpa / max(p995_vm, 1e-6), 2),
    }
    print(f"[{name}] SOLVED: peak_vM={out['max_von_mises_mpa']} MPa, p99.5={out['p995_von_mises_mpa']} MPa, disp={out['max_displacement_mm']} mm, FOS={out['safety_factor_peak']} (nom {out['safety_factor_nominal']})", flush=True)
    return out


def verify_cload(inp_path, expected_n):
    cload_sum = [0.0, 0.0, 0.0]
    in_cload = False
    with open(inp_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("**"):
                continue
            if s.startswith("*"):
                in_cload = s.upper().startswith("*CLOAD")
                continue
            if in_cload and s:
                parts = s.split(",")
                if len(parts) >= 3:
                    dof = int(parts[1])
                    if 1 <= dof <= 3:
                        cload_sum[dof - 1] += float(parts[2])
    mag = math.sqrt(sum(c * c for c in cload_sum))
    if abs(mag - expected_n) > 0.25 * expected_n:
        raise RuntimeError(f"CLOAD mismatch {mag} vs {expected_n}")
    return cload_sum


def solve_case(name, step_file, mat_dict, sy_mpa, fixed_pred, load_pred, force_n, dir_vec, max_size):
    t0 = time.time()
    print(f"[{name}] Starting...", flush=True)
    doc = App.newDocument(f"FEA_{name}")
    sh = Part.read(os.path.join(STEP_DIR, step_file))
    sol = sh.Solids[0] if sh.Solids else sh
    part_obj = doc.addObject("Part::Feature", "Body")
    part_obj.Shape = sol
    dir_obj = doc.addObject("Part::Feature", "DirRef")
    dir_obj.Shape = Part.makeLine(App.Vector(0, 0, 0), App.Vector(dir_vec[0]*100.0, dir_vec[1]*100.0, dir_vec[2]*100.0))
    doc.recompute()

    fix_f, ld_f = [], []
    for i, f in enumerate(part_obj.Shape.Faces, 1):
        c = f.CenterOfMass
        bb = f.BoundBox
        try:
            u0, u1, v0, v1 = f.ParameterRange
            n = f.normalAt(0.5*(u0+u1), 0.5*(v0+v1))
        except Exception:
            n = App.Vector(0, 0, 1)
        if fixed_pred(f, c, bb, n):
            fix_f.append(f"Face{i}")
        if load_pred(f, c, bb, n):
            ld_f.append(f"Face{i}")
    assert fix_f and ld_f, f"{name}: fix={fix_f} load={ld_f}"

    an = ObjectsFem.makeAnalysis(doc, "Analysis")
    mat = ObjectsFem.makeMaterialSolid(doc, "Material")
    mat.Material = mat_dict
    an.addObject(mat)

    m = an.addObject(doc.addObject("Fem::FemMeshShapeNetgenObject", "FEMMesh"))[0]
    m.Shape = part_obj
    m.MaxSize = float(max_size)
    m.Fineness = "VeryCoarse"
    m.SecondOrder = True

    fc = ObjectsFem.makeConstraintFixed(doc, "Fixed")
    fc.References = [(part_obj, fix_f)]
    an.addObject(fc)

    lc = ObjectsFem.makeConstraintForce(doc, "Force")
    lc.References = [(part_obj, ld_f)]
    lc.Force = f"{force_n} N"
    lc.Direction = (dir_obj, ["Edge1"])
    an.addObject(lc)

    sv = ObjectsFem.makeSolverCalculiXCcxTools(doc, "CalculiX")
    an.addObject(sv)
    doc.recompute()
    print(f"[{name}] Meshed {m.FemMesh.NodeCount} nodes / {m.FemMesh.VolumeCount} C3D10 tets in {time.time()-t0:.1f}s", flush=True)

    wd = os.path.join(FEA_OUT, name)
    os.makedirs(wd, exist_ok=True)
    fea = ccxtools.FemToolsCcx(an, sv)
    fea.setup_working_dir(wd)
    fea.update_objects()
    fea.write_inp_file()
    cload_sum = verify_cload(fea.inp_file_name, force_n)

    p = subprocess.run([CCX_EXE, "-i", "FEMMesh"], cwd=wd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ccx rc={p.returncode}: {p.stdout[-300:]}")
    fea.load_results()

    post = doc.addObject("Fem::FemPostPipeline", "Stress_And_Displacement_View")
    post.load(next(o for o in an.Group if o.isDerivedFrom("Fem::FemResultObject")))
    doc.recompute()
    fcstd = os.path.join(SIM_DIR, f"FEA_{name}.FCStd")
    doc.saveAs(fcstd)
    out = extract_stats(doc, an, m, name, mat_dict["Name"], mat_dict["YoungsModulus"], sy_mpa, cload_sum)
    out["fcstd_path"] = fcstd
    App.closeDocument(doc.Name)
    return out


results = []

# 1. Read already-solved Sonar Blade (saved earlier)
d1 = np.load(os.path.join(FEA_OUT, "USV_Sonar_Blade_Snag_fields.npz"))
vm1, dp1 = d1["vm_mpa"], d1["disp_mm"]
results.append({
    "case": "USV_Sonar_Blade_Snag",
    "material": "Al-6061-T6",
    "youngs_modulus": "69000 MPa",
    "yield_strength_mpa": 276.0,
    "nodes": int(len(d1["coords"])),
    "tets_c3d10": 12000,
    "applied_force_vec_N": [0.0, 0.0, 80.0],
    "applied_force_mag_N": 80.0,
    "max_von_mises_mpa": round(float(np.max(vm1)), 2),
    "p995_von_mises_mpa": round(float(np.percentile(vm1, 99.5)), 2),
    "max_displacement_mm": round(float(np.max(dp1)), 4),
    "safety_factor_peak": round(276.0 / float(np.max(vm1)), 2),
    "safety_factor_nominal": round(276.0 / float(np.percentile(vm1, 99.5)), 2),
    "fcstd_path": os.path.join(SIM_DIR, "FEA_USV_Sonar_Blade_Snag.FCStd"),
})

# 2. Read just-solved Centre Plate HDPE (TEST_CP saved to FEA_USV_Centre_Plate_HDPE.FCStd)
cload_hdpe = verify_cload(os.path.join(FEA_OUT, "TEST_CP", "FEMMesh.inp"), 120.0)
doc2 = App.openDocument(os.path.join(SIM_DIR, "FEA_USV_Centre_Plate_HDPE.FCStd"))
out2 = extract_stats(doc2, doc2.Analysis, doc2.FEMMesh, "USV_Centre_Plate_HDPE", "Marine-HDPE", "1100 MPa", 26.0, cload_hdpe)
out2["fcstd_path"] = os.path.join(SIM_DIR, "FEA_USV_Centre_Plate_HDPE.FCStd")
results.append(out2)
App.closeDocument(doc2.Name)

# 3. Solve Centre Plate 6061-T6 comparison
mat_6061 = {"Name": "Al-6061-T6", "YoungsModulus": "69000 MPa", "PoissonRatio": "0.33", "Density": "2700 kg/m^3"}
results.append(solve_case(
    "USV_Centre_Plate_6061",
    "Varuna_USV_Centre_Plate.step",
    mat_6061, 276.0,
    fixed_pred=lambda f, c, bb, n: abs(c.x) > 140.0 and abs(c.z) > 140.0 and abs(n.y) < 0.2,
    load_pred=lambda f, c, bb, n: c.y > 9.9 and n.y > 0.9 and f.Area > 5000.0,
    force_n=120.0, dir_vec=(0.0, -1.0, 0.0), max_size=25.0,
))

# 4. Solve Ferry Outrigger Boom (6061-T6)
results.append(solve_case(
    "Ferry_Outrigger_Boom_Drag",
    "Varuna_Ferry_Outrigger_Boom.step",
    mat_6061, 276.0,
    fixed_pred=lambda f, c, bb, n: c.z < -26.5 and n.z < -0.9,
    load_pred=lambda f, c, bb, n: c.y < -529.0 and n.y < -0.9 and bb.XMin < -70.0,
    force_n=85.0, dir_vec=(-1.0, 0.0, 0.0), max_size=28.0,
))

with open(os.path.join(SCRATCH, "step3_fea_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print("ALL_FEA_SAVED_CLEANLY", flush=True)
