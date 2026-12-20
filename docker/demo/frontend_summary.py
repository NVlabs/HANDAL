"""Summarise the HANDAL front-end run (frames, poses, masks, initial BOP files).

Also reports, for information, a geometric consistency check between the
COLMAP poses and the object masks: the object mask centroids of all posed
frames are triangulated to one 3D point (least squares over camera rays) and
reprojected; the median reprojection error is printed in pixels.
"""
import json
import os
import sys

import cv2
import numpy as np


def main(scene, n_extracted, pose_ok):
    with open(os.path.join(scene, "transforms_scene.json"), encoding="utf-8") as fp:
        tf = json.load(fp)
    frames = tf["frames"]
    n_posed = len(frames)
    n_images = int(n_extracted)
    n_kept = len([f for f in os.listdir(os.path.join(scene, "images_scene")) if f.endswith(".jpg")])
    n_masked = len(os.listdir(os.path.join(scene, "images_object")))
    with open(os.path.join(scene, "bop_raw", "scene_gt_initial.json"), encoding="utf-8") as fp:
        n_gt = len(json.load(fp))
    with open(os.path.join(scene, "bop_raw", "scene_camera_initial.json"), encoding="utf-8") as fp:
        n_cam = len(json.load(fp))
    fx, fy, cx, cy = tf["fl_x"], tf["fl_y"], tf["cx"], tf["cy"]

    origins, dirs, cents, mats = [], [], [], []
    for fr in frames:
        stem = os.path.splitext(os.path.basename(fr["file_path"]))[0]
        mask = cv2.imread(os.path.join(scene, "masks_object", stem + ".png"), cv2.IMREAD_GRAYSCALE)
        if mask is None or (mask > 0).sum() == 0:
            continue
        mask = cv2.resize(mask, (int(tf["w"]), int(tf["h"])), interpolation=cv2.INTER_NEAREST)
        vs, us = np.nonzero(mask > 0)
        u, v = us.mean(), vs.mean()
        c2w = np.array(fr["transform_matrix"])
        d = c2w[:3, :3] @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
        origins.append(c2w[:3, 3])
        dirs.append(d / np.linalg.norm(d))
        cents.append((u, v))
        mats.append(c2w)
    a_mat, b_vec = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, dirs):
        proj = np.eye(3) - np.outer(d, d)
        a_mat += proj
        b_vec += proj @ o
    point = np.linalg.solve(a_mat, b_vec)
    errs = []
    for c2w, (u, v) in zip(mats, cents):
        pc = np.linalg.inv(c2w) @ np.append(point, 1.0)
        pu, pv = fx * pc[0] / -pc[2] + cx, -fy * pc[1] / -pc[2] + cy
        errs.append(np.hypot(pu - u, pv - v))
    med_err = float(np.median(errs))

    print(f"[frontend] posed {n_posed}/{n_images} frames ({100 * n_posed / n_images:.1f} %, run.sh needs >= 90 %)")
    print(f"[frontend] masked images {n_masked}, initial BOP poses {n_gt}, cameras {n_cam} "
          f"(image {int(tf['w'])}x{int(tf['h'])}, fx={fx:.1f} fy={fy:.1f})")
    print(f"[frontend] info: mask-centroid triangulation over {len(errs)} posed frames: "
          f"median reprojection error {med_err:.1f} px (90th pct {np.percentile(errs, 90):.1f} px)")
    ok = pose_ok == "1" and n_gt == n_posed and n_cam == n_posed and n_masked == n_kept == n_posed
    print(f"[frontend] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
