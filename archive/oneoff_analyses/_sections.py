import sys, trimesh, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,4,figsize=(18,9))
for r,f in enumerate(["catcher_v2","catcher_v3"]):
    m=trimesh.load(f"assets/catcher/{f}.stl")
    for c,(n,lab,ij) in enumerate([([0,1,0],"XZ (y=0)",(0,2)),([1,0,0],"YZ (x=0)",(1,2))]):
        s=m.section(plane_origin=[0,0,0],plane_normal=n)
        for e in s.discrete: ax[r,c].plot(e[:,ij[0]]*1000,e[:,ij[1]]*1000,"k-",lw=.8)
        ax[r,c].set_aspect("equal"); ax[r,c].set_title(f"{f} {lab}"); ax[r,c].grid(alpha=.3)
    for c,z in zip([2,3],[0.06,0.14]):
        s=m.section(plane_origin=[0,0,z],plane_normal=[0,0,1])
        if s is not None:
            for e in s.discrete: ax[r,c].plot(e[:,0]*1000,e[:,1]*1000,"k-",lw=.8)
        ax[r,c].set_aspect("equal"); ax[r,c].set_title(f"{f} z={z*1000:.0f} mm"); ax[r,c].grid(alpha=.3)
plt.tight_layout(); plt.savefig("runs/_sections.png",dpi=80)
print("ok")
