"""Regenerate HANDAL BOP masks with the toolkit and compare with the release.

For a few released test scenes, only the files needed are fetched from the
category archive with HTTP range requests (scene_gt.json, scene_camera.json,
depth_nerf/, mask/, mask_visib/ and the object model). The toolkit's last
annotation step, scripts/generate_bop_masks.py, is then run unchanged on the
released poses, NeRF depth and mesh, and its full and visible masks are
compared with the released mask/ and mask_visib/ images (IoU per frame).

Pass criterion (fixed before the first run): mean IoU >= 0.95 for both full
and visible masks in every scene checked.
"""
import argparse
import json
import os
import subprocess  # nosec B404 (runs the upstream toolkit script)
import sys

import cv2
import numpy as np

from remote_zip import gdrive_url, list_entries, read_members

# (category, Google Drive id of handal_dataset_<cat>_with_depth.zip, split/scene)
SCENES = [
    ("whisks", "19-YUR5xfvP5DbalrIMALTKlEf7FS_kij", "test/032007"),
    ("power_drills", "1VNmI1qP8oDpXaupYKdJHugHel49x2ccm", "test/001002"),
]
IOU_MIN = 0.95
TOOLKIT = os.environ.get("HANDAL_ROOT", "/opt/handal")
SUBDIRS = ("depth_nerf", "mask", "mask_visib")


def fetch_scene(category, file_id, scene, dest):
    url = gdrive_url(file_id)
    _, entries = list_entries(url)
    prefix = f"handal_dataset_{category}/{scene}/"
    by_name = {e.name: e for e in entries}
    gt = json.loads(next(read_members(url, [by_name[prefix + "scene_gt.json"]]))[1])
    obj_ids = sorted({o["obj_id"] for v in gt.values() for o in v})
    wanted = [e for e in entries if e.name.startswith(prefix) and not e.name.endswith("/")
              and (e.name.endswith(".json") or e.name.split("/")[3] in SUBDIRS)]
    wanted += [by_name[f"handal_dataset_{category}/models/obj_{i:06d}.ply"] for i in obj_ids]
    for ent, data in read_members(url, wanted):
        rel = (ent.name[len(prefix):] if ent.name.startswith(prefix)
               else "models/" + os.path.basename(ent.name))
        path = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fp:
            fp.write(data)
    return sum(e.csize for e in wanted)


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else np.logical_and(a, b).sum() / union


def check_scene(category, file_id, scene, out, tolerance):
    dest = os.path.join(out, f"{category}_{scene.replace('/', '_')}")
    if not os.path.exists(os.path.join(dest, "scene_gt.json")):
        nbytes = fetch_scene(category, file_id, scene, dest)
        print(f"[masks] fetched {nbytes / 1e6:.1f} MB of {category}/{scene}", flush=True)
    # The released scene_camera.json stores 'width'/'height'; the toolkit
    # script expects a 'resolution' entry, so a copy with it is written.
    with open(os.path.join(dest, "scene_camera.json"), encoding="utf-8") as fp:
        cams = json.load(fp)
    for cam in cams.values():
        cam["resolution"] = [cam["width"], cam["height"]]
    cam_fn = os.path.join(dest, "scene_camera_resolution.json")
    with open(cam_fn, "w", encoding="utf-8") as fp:
        json.dump(cams, fp)
    cmd = [sys.executable, os.path.join(TOOLKIT, "scripts", "generate_bop_masks.py"), dest,
           "--mask_types", "visible", "full",
           "--scene_depth_dir", os.path.join(dest, "depth_nerf"),
           "--scene_camera_fn", cam_fn,
           "--scene_mesh_fn_fmt", os.path.join(dest, "models", "obj_{:06d}.ply"),
           "--visible_tolerance", str(tolerance),
           "--full_mask_output_dir", os.path.join(dest, "regen_mask"),
           "--visible_mask_output_dir", os.path.join(dest, "regen_mask_visib")]
    subprocess.run(cmd, check=True)  # nosec B603 (fixed argument list)
    result = {}
    for kind, rel_dir, regen_dir in (("full", "mask", "regen_mask"),
                                     ("visible", "mask_visib", "regen_mask_visib")):
        vals = []
        for name in sorted(os.listdir(os.path.join(dest, regen_dir))):
            ref_fn = os.path.join(dest, rel_dir, name)
            if not os.path.exists(ref_fn):
                continue
            ref = cv2.imread(ref_fn, cv2.IMREAD_GRAYSCALE) > 127
            new = cv2.imread(os.path.join(dest, regen_dir, name), cv2.IMREAD_GRAYSCALE) > 127
            vals.append(iou(ref, new))
        vals = np.array(vals)
        result[kind] = dict(n=len(vals), mean=float(vals.mean()), min=float(vals.min()),
                            median=float(np.median(vals)))
    ok = all(r["mean"] >= IOU_MIN for r in result.values())
    print(f"[masks] {category}/{scene}: "
          + "; ".join(f"{k} masks n={r['n']} mean IoU={r['mean']:.4f} "
                      f"median={r['median']:.4f} min={r['min']:.4f}" for k, r in result.items())
          + f" -> {'ok' if ok else 'BELOW ' + str(IOU_MIN)}", flush=True)
    return dict(category=category, scene=scene, ok=ok, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.environ.get("HANDAL_OUT", "."))
    parser.add_argument("--visible_tolerance", type=float, default=25.0,
                        help="mm, CONFIG_VISIBILITY_TOLERANCE in config/default_config.sh")
    args = parser.parse_args()
    results = [check_scene(c, f, s, args.out, args.visible_tolerance) for c, f, s in SCENES]
    ok = all(r["ok"] for r in results)
    with open(os.path.join(args.out, "mask_check.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(results=results, ok=ok), fp, indent=1)
    print(f"[masks] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
