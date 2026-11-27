"""test_learning_ab.py - is dopamine learning odor-SPECIFIC?
Two odors made from disjoint halves of the ORN glomeruli. Punish odor A (DAN pulse, eta>0),
then compare how much the MBON / leg-MN response drops for A vs for the unpunished odor B.
Network only (no MuJoCo). Run from the repo root:
    python test/test_learning_ab.py banc_subset_v2_ach banc_subset_v3
Each subset is run without and with APL-like KC sparsity (kc_sparsity 0 and 0.1)."""
import sys, types
from pathlib import Path
import numpy as np, pandas as pd
try:
    import mujoco  # noqa: F401
except ImportError:
    sys.modules["mujoco"] = types.ModuleType("mujoco")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
dirs = sys.argv[1:] or ["banc_subset_v2_ach", "banc_subset_v3"]
sys.argv = sys.argv[:1]
import flyWalker as fw

DT, ETA, TRAIN_S = 0.002, 3.0, 3.0

def measure(net, sens):
    net.orn_sens = sens; net.r[:] = 0; net.set_odor(1.0); net.set_punish(0.0)
    for _ in range(int(1.0 / DT)):
        net.step(DT)
    r = net.r.copy(); net.set_odor(0.0)
    return r

def run(d, kc_sparsity=0.0, seed=0):
    sub = pd.read_csv(f"{d}/test_subset.csv")
    net = fw.FlyNet(f"{d}/test_subset.csv", f"{d}/test_edges.csv", "neurons.csv", eta=ETA, verbose=False,
                    kc_sparsity=kc_sparsity)
    full = net.orn_sens.copy()
    net.match_layer_gains(DT)                          # gains set with all glomeruli active
    glom = sub.set_index("root_id").loc[net.ids[net.orn], "primary_cell_type"].values
    types_ = np.array(sorted(set(glom))); rng = np.random.default_rng(seed); rng.shuffle(types_)
    A = np.isin(glom, types_[: len(types_) // 2])
    sA, sB = full * A, full * ~A
    kc, mb, mn = net.groups["KC"], net.groups["MBON"], net.groups["MN_leg"]
    W0 = net.W[np.ix_(mb, kc)].copy()
    pre = {o: measure(net, s) for o, s in (("A", sA), ("B", sB))}
    # KC code: how different are the two odors at the KC layer?
    ka, kb = pre["A"][kc], pre["B"][kc]
    corr = float(np.corrcoef(ka, kb)[0, 1])
    act = lambda x: float((x > 0.5 * x.max()).mean()) if x.max() > 0 else 0.0
    # training: odor A + punishment
    net.orn_sens = sA; net.r[:] = 0; net.set_odor(1.0); net.set_punish(1.0)
    for _ in range(int(TRAIN_S / DT)):
        net.step(DT)
    net.set_punish(0.0); net.set_odor(0.0)
    post = {o: measure(net, s) for o, s in (("A", sA), ("B", sB))}
    W1 = net.W[np.ix_(mb, kc)]
    drop = lambda o, idx: 1 - post[o][idx].mean() / max(pre[o][idx].mean(), 1e-9)
    print(f"\n=== {d}   kc_sparsity={kc_sparsity}")
    print(f"  KC->MBON plastic synapses: {int((W0 > 0).sum())}, weight lost in training: "
          f"{1 - W1.sum() / W0.sum():.1%}")
    print(f"  KC code  A vs B correlation {corr:+.2f}   KCs strongly active: A {act(ka):.0%}  B {act(kb):.0%}")
    for name, idx in (("MBON", mb), ("leg MN", mn)):
        print(f"  {name:7s} A {pre['A'][idx].mean():.3f}->{post['A'][idx].mean():.3f} (drop {drop('A', idx):5.1%})"
              f"   B {pre['B'][idx].mean():.3f}->{post['B'][idx].mean():.3f} (drop {drop('B', idx):5.1%})")
    dA, dB = drop("A", mb), drop("B", mb)
    print(f"  specificity (MBON): {(dA - dB) / max(abs(dA) + abs(dB), 1e-9):+.2f}   (1 = only A changed, 0 = A and B changed equally)")

for d in dirs:
    for ks in (0.0, 0.1):
        run(d, ks)
