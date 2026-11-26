"""check_odor_path.py - does odor at the ORNs reach the leg MNs, and through which path?
Runs the FlyNet rate network only (no MuJoCo needed). Run from the repo root:
    python test/check_odor_path.py banc_subset_v3 0.1     (2nd arg: kc_sparsity, default 0)
Prints per-stage gains and odor responses, per-leg MN activity, and lesion tests
(cutting KC->MBON should remove most of the MN response if the mushroom body is the path)."""
import sys, types
from pathlib import Path
import numpy as np, pandas as pd
try:
    import mujoco  # noqa: F401
except ImportError:            # network test does not need the physics engine
    sys.modules["mujoco"] = types.ModuleType("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
d = sys.argv[1] if len(sys.argv) > 1 else "banc_subset_v3"
KS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
sys.argv = sys.argv[:1]
import flyWalker as fw

DT = 0.002
STAGES = ["AL_PN", "KC", "MBON", "relay", "DN", "VNC_premotor", "MN_leg"]
sub = pd.read_csv(f"{d}/test_subset.csv")

def run(lesion=None, show=False):
    net = fw.FlyNet(f"{d}/test_subset.csv", f"{d}/test_edges.csv", "neurons.csv", verbose=False, kc_sparsity=KS)
    scales, stuck = net.match_layer_gains(DT)          # gains set on the intact network
    if lesion:
        a, b = lesion
        net.W[np.ix_(net.groups[b], net.groups[a])] = 0
    base, odor, gb, go = net.calibrate(DT)
    if show:
        print("per-stage gain:", {k: round(v, 1) for k, v in scales.items()}, "stuck:", stuck)
        for g in STAGES:
            if g in gb:
                print(f"  {g:13s} {gb[g]:.3f} -> {go[g]:.3f}")
    mn = net.groups["MN_leg"]
    leg = sub.set_index("root_id").loc[net.ids[mn], "leg"].values
    net.set_odor(1.0); net.r[:] = 0
    for _ in range(int(2.0 / DT)):
        net.step(DT)
    legs = {L: round(float(net.r[mn[leg == L]].mean()), 3) for L in sorted(set(leg))}
    return odor - base, legs

print(f"Subset: {d}   kc_sparsity={KS}")
dmn, legs = run(show=True)
print(f"\nintact            MN change {dmn:+.3f}   legs {legs}   (walks if >= 0.05)")
for les in [("KC", "MBON"), ("AL_PN", "DN"), ("MBON", "relay")]:
    dmn, legs = run(les)
    print(f"cut {les[0]:>5}->{les[1]:<6} MN change {dmn:+.3f}   legs {legs}")
