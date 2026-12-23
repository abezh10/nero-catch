"""Gallery stills from the rendered webcam frames (runs/camera_data/synth_r3, scripts/cameras/render_scenes.py).

Writes docs/gallery/media/camera_frame_<n>.jpg (whole frames, turned upright: the simulated webcams are mounted on
their side) and camera_crop_<n>.jpg (the ball up close, with its label circle). Run from the repository root.
"""
import json
from pathlib import Path
import cv2

DATA, OUT = Path("runs/camera_data/synth_r3"), Path("docs/gallery/media")
FRAMES = ["frames/002392_1.jpg", "frames/000536_1.jpg", "frames/002062_0.jpg"]
labels = {lab["image"]: lab for lab in map(json.loads, open(DATA / "labels.jsonl"))}
for n, name in enumerate(FRAMES, 1):
    im, lab = cv2.imread(str(DATA / name)), labels[name]
    u, v, r = (int(round(x)) for x in lab["uvr"])
    cv2.imwrite(str(OUT / f"camera_frame_{n}.jpg"), cv2.resize(cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), (360, 640),
                interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
    h = max(4 * r, 60)
    crop = im[max(v - h, 0):v + h, max(u - h, 0):u + h].copy()
    cv2.circle(crop, (u - max(u - h, 0), v - max(v - h, 0)), r, (60, 220, 60), 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"camera_crop_{n}.jpg"), cv2.resize(cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE), (240, 240),
                interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(name, f"ball radius {r} px, blur {lab['blur_px']:.0f} px, visible {lab['visible']:.2f}")
