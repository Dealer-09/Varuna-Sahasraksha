import json
import os
import FreeCAD as App
import numpy as np

cases = [
    ("USV_Sonar_Blade_Snag", "FEA_USV_Sonar_Blade_Snag.FCStd", "Al-6061-T6", 276.0, 80.0),
    ("USV_Centre_Plate_HDPE", "FEA_USV_Centre_Plate_HDPE.FCStd", "Marine HDPE", 26.0, 120.0),
    ("USV_Centre_Plate_6061", "FEA_USV_Centre_Plate_6061.FCStd", "Al-6061-T6", 276.0, 120.0),
    ("Ferry_Outrigger_Boom_Drag", "FEA_Ferry_Outrigger_Boom_Drag.FCStd", "Al-6061-T6", 276.0, 85.0),
]
out = []
for cid, fn, mat, sy, force in cases:
    p = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cad", "simulations"), fn)
    d = App.openDocument(p)
    res = [o for o in d.Analysis.Group if o.isDerivedFrom("Fem::FemResultObject")][0]
    vm = np.array(res.vonMises, dtype=float)
    dp = np.array(res.DisplacementLengths, dtype=float)
    fm = d.FEMMesh.FemMesh
    vm_max = float(vm.max())
    row = {
        "case": cid, "fcstd": fn, "material": mat, "yield_mpa": sy, "load_N": force,
        "nodes": int(fm.NodeCount), "tets_c3d10": int(fm.VolumeCount),
        "max_von_mises_mpa": round(vm_max, 2),
        "p995_von_mises_mpa": round(float(np.percentile(vm, 99.5)), 2),
        "max_disp_mm": round(float(dp.max()), 4),
        "fos_peak": round(sy / vm_max, 2),
    }
    out.append(row)
    print(f"{cid:26s} | {mat:11s} | vM={row['max_von_mises_mpa']:5.2f} MPa | disp={row['max_disp_mm']:6.4f} mm | FOS={row['fos_peak']:5.2f}", flush=True)
    App.closeDocument(d.Name)

with open(os.path.join(os.environ.get("VARUNA_SIM_WORK_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "work")), "step3_fea_results.json"), "w") as f:
    json.dump(out, f, indent=2)
