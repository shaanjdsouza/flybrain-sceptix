import pandas as pd, networkx as nx

n = pd.read_csv("../banc_subset/test_subset.csv")
e = pd.read_csv("../banc_subset/test_edges.csv")
idc = "root_id"   # change if your ID column is named differently
grp = dict(zip(n[idc], n["group"]))

G = nx.from_pandas_edgelist(e, "pre", "post", create_using=nx.DiGraph)
orn = [i for i, g in grp.items() if g == "ORN"]
mn  = [i for i, g in grp.items() if g == "MN_leg"]

reach = set()
for o in orn:
    if o in G:
        reach |= nx.descendants(G, o)
print("MNs reachable from ORNs:", len(reach & set(mn)), "of", len(mn))