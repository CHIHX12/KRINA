#!/usr/bin/env python3
"""End-to-end verification of KRINA-Dock, KRINA-Phys, and KRINA-Select on the bundled demo complex."""
import os
import sys
import time
import tempfile
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "krina"))
sys.path.insert(0, os.path.join(ROOT, "interaction_pattern"))

from scoring import PoseScorer
from selector import PoseSelector


def parse_heavy_center(pdbqt_path):
    xyz = []
    with open(pdbqt_path, errors="replace") as fh:
        for ln in fh:
            if ln.startswith(("ATOM  ", "HETATM")):
                xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    arr = np.asarray(xyz, dtype=np.float64)
    return arr, arr.mean(axis=0)


def split_models(out_pq, out_dir):
    poses, affs = [], []
    cur, aff, idx = None, None, 0
    with open(out_pq, errors="replace") as fh:
        for ln in fh:
            if ln.startswith("MODEL"):
                cur, aff = [], None
            elif ln.startswith("REMARK VINA RESULT:"):
                aff = float(ln.split()[3])
            elif ln.startswith("ENDMDL"):
                if cur:
                    idx += 1
                    pf = os.path.join(out_dir, f"pose_{idx}.pdbqt")
                    with open(pf, "w") as fo:
                        fo.writelines(cur)
                    poses.append(pf)
                    affs.append(aff if aff is not None else 0.0)
                cur = None
            elif cur is not None and ln.startswith(("ATOM  ", "HETATM", "ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF", "REMARK")):
                cur.append(ln)
    return poses, affs


def main():
    rec_pq = os.path.join(ROOT, "examples", "demo_complex", "receptor_7a1l.pdbqt")
    lig_pq = os.path.join(ROOT, "examples", "demo_complex", "ligand_7a1l.pdbqt")
    engine = os.path.join(ROOT, "bin", "krina-engine")
    bin_dir = os.path.join(ROOT, "bin")

    lig_xyz, center = parse_heavy_center(lig_pq)
    print(f"[1/3] Running KRINA-Dock GPU physics engine on demo complex (PDB 7A1L)...")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="krina_demo_") as work:
        out_pq = os.path.join(work, "docked.pdbqt")
        r = subprocess.run(
            [
                engine, "--receptor", rec_pq, "--ligand", lig_pq, "--out", out_pq,
                "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}", "--center_z", f"{center[2]:.3f}",
                "--size_x", "22.0", "--size_y", "22.0", "--size_z", "22.0",
                "--thread", "4000", "--search_depth", "16", "--opencl_binary_path", bin_dir,
            ],
            cwd=bin_dir, capture_output=True, text=True,
        )
        if r.returncode != 0 or not os.path.exists(out_pq):
            raise RuntimeError(f"KRINA-Dock failed (rc={r.returncode}): {r.stderr[:400]}")
        poses, affs = split_models(out_pq, work)
        print(f"      Generated {len(poses)} valid poses in {time.time() - t0:.2f}s (Vina rank-1 = {affs[0]:.2f} kcal/mol)")

        print("[2/3] Scoring poses with KRINA-Phys exact per-residue six-term engine...")
        t1 = time.time()
        scorer = PoseScorer(rec_pq, prefer_gpu=True, site_coords=lig_xyz)
        batch_out = scorer.score_batch(poses, per_residue=True)
        six_totals = [float(t) for t, _ in batch_out]
        per_res = [pr for _, pr in batch_out]
        print(f"      Scored {len(poses)} poses in {1000*(time.time() - t1):.1f} ms (min 6-term = {min(six_totals):.2f} kcal/mol)")

        print("[3/3] Ranking poses on-manifold with KRINA-Select (Geo3D + 3D MBR)...")
        t2 = time.time()
        selector = PoseSelector(require_gpu=True)
        sel = selector.score_v5(
            rec_pq, lig_pq, poses, per_res,
            engine_affinities=affs,
            engine_ranks=list(range(1, len(poses) + 1)),
        )
        best_idx = int(np.argmax(sel["v5_scores"]))
        print(f"      Selected Pose {best_idx + 1} in {1000*(time.time() - t2):.1f} ms | "
              f"Vina = {affs[best_idx]:.2f} kcal/mol | 6-Term = {six_totals[best_idx]:.2f} kcal/mol | "
              f"Confidence = {sel.get('confidence', 'N/A')}")

        # Show top-5 contributing residues for selected pose
        pr_best = per_res[best_idx]
        ranked_res = sorted(
            [(k, v.get("total", sum(x for x in v.values() if isinstance(x, (int, float)))) if isinstance(v, dict) else float(v))
             for k, v in pr_best.items()],
            key=lambda kv: kv[1]
        )[:5]
        print("      Top-5 per-residue contributors (kcal/mol):")
        for rname, rval in ranked_res:
            print(f"        - {rname:12s}: {rval:+.2f}")
    print("\nKRINA end-to-end verification PASSED.")


if __name__ == "__main__":
    main()
