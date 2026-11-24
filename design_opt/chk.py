import trimesh, numpy as np, inspect
m=trimesh.load('assets/catcher/catcher_v3.stl'); print(m.is_watertight, round(m.volume*1e6,1),'cm3', np.round(m.bounds*1000))
print(inspect.signature(trimesh.creation.revolve), trimesh.__version__)
