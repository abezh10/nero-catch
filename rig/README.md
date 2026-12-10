# rig/

Everything for the physical robot. These tools run in Windows Python, because the webcams and the CAN adapter are
attached to Windows (setup: [`REPRODUCE.md`](../REPRODUCE.md#4-real-arm)).

| Folder | What |
|---|---|
| `cameras/` | Ball detector and camera calibration (lens, then camera poses). Nothing here moves the arm. See [`cameras/README.md`](cameras/README.md) |
| `arm/` | CAN connection to the arm (`nero_link.py`), read-only checks, system-ID tests (`arm_response.py` moves the arm), logs and the fit used by the simulator. See [`arm/README.md`](arm/README.md) |
