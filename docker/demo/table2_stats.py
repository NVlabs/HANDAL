"""Recount HANDAL Table II dataset statistics from the released archives.

For each of the 17 category archives (the "with_depth" release on the
authors' Google Drive, the only one that also holds the dynamic RGB-D videos;
the "no_depth" archives contain the static scenes only) only the ZIP central
directory is read (about 10 MB per archive), and instances (models/obj_*.ply), videos (scene folders in train/, test/ and dynamic/)
and annotated frames (rgb/*.jpg) are counted and compared with Table II of
the IROS 2023 paper.

Pass criterion (fixed before the first run): instances and videos equal the
paper's for every category, annotated frames within 1 % of the paper's
(rounded to 0.1k) for every category and in total.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

from remote_zip import gdrive_url, list_entries

# category: (Google Drive id of handal_dataset_<cat>_with_depth.zip,
#            paper Table II instances, videos, frames)
CATEGORIES = {
    "hammers": ("1TA3q6JijumlEtC1eiU7nSUUyOm5UrmQ4", 19, 195, 24.0e3),
    "fixed_joint_pliers": ("1i3YvN3ONcmU_c3I9T1qB2N1fbsurpNw4", 12, 125, 22.9e3),
    "slip_joint_pliers": ("130xOW5g7o_3LGcO1mPglfeUZEUowT0E0", 12, 128, 17.8e3),
    "locking_pliers": ("1CQhHvSxaB3ElxVanljrJcDhJWCaZz2_n", 12, 130, 18.0e3),
    "power_drills": ("1VNmI1qP8oDpXaupYKdJHugHel49x2ccm", 12, 131, 18.4e3),
    "ratchets": ("1UciT0GkUkqGHyNMWp1_FJlsfLatwCkyw", 12, 123, 15.7e3),
    "screwdrivers": ("1tdL81CbNH-pSEqCVZ858dGZ3nWouJbDy", 12, 140, 20.9e3),
    "adjustable_wrenches": ("12aLw8W8Y-TwhpjoPvWXfz5j26HkDLC_J", 13, 142, 18.1e3),
    "combinational_wrenches": ("1VMyETGvnciDo2SisjbpNPULnVx-PjPXH", 12, 133, 17.6e3),
    "ladles": ("1gRv_luYxbTiXM55e3l_5DefpYEtPvVbd", 12, 127, 18.0e3),
    "measuring_cups": ("1GBZQnigGBCSKiYRmIG7bXTTIRZNMipIe", 12, 121, 15.3e3),
    "mugs": ("1gSMIcN0-H-Ophs2B5wjF8GI30aRpQ1Bb", 12, 130, 18.3e3),
    "pots_pans": ("1CJa0mHTbsemSSMsFcjYTyHdI7ntF59bt", 12, 127, 16.1e3),
    "spatulas": ("1Aod0dMaIgnd19N-bs5pJpQVO5Ya8J07X", 12, 131, 20.2e3),
    "strainers": ("1bYP3qevtmjiG3clRiP93mwVBTxyiDQFq", 12, 127, 16.0e3),
    "utensils": ("1ciU8IUx_fxneWQNvTTNAO3v5xoH67kKj", 12, 118, 14.8e3),
    "whisks": ("19-YUR5xfvP5DbalrIMALTKlEf7FS_kij", 12, 125, 15.9e3),
}
PAPER_TOTAL = (212, 2253, 308.1e3)
FRAME_TOL = 0.01


def count_archive(entries):
    models, scenes, frames, splits = set(), set(), 0, defaultdict(int)
    for ent in entries:
        parts = ent.name.split("/")
        if len(parts) == 3 and parts[1] == "models" and parts[2].endswith(".ply"):
            models.add(parts[2])
        elif len(parts) >= 4 and parts[1] in ("train", "test", "dynamic"):
            scenes.add((parts[1], parts[2]))
            if len(parts) == 5 and parts[3] == "rgb" and parts[4].endswith(".jpg"):
                frames += 1
                splits[parts[1]] += 1
    return len(models), len(scenes), frames, dict(splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.environ.get("HANDAL_OUT", "."),
                        help="directory for table2_stats.json")
    parser.add_argument("--categories", nargs="*", default=list(CATEGORIES))
    args = parser.parse_args()

    rows, ok = [], True
    tot = [0, 0, 0]
    print(f"{'category':24s} {'inst':>9s} {'videos':>11s} {'frames (ours / paper)':>24s}  ok")
    for cat in args.categories:
        file_id, p_inst, p_vid, p_frames = CATEGORIES[cat]
        size, entries = list_entries(gdrive_url(file_id))
        n_inst, n_vid, n_frames, splits = count_archive(entries)
        rel = abs(n_frames - p_frames) / p_frames
        row_ok = n_inst == p_inst and n_vid == p_vid and rel <= FRAME_TOL
        ok &= row_ok
        tot = [tot[0] + n_inst, tot[1] + n_vid, tot[2] + n_frames]
        rows.append(dict(category=cat, archive_bytes=size, entries=len(entries),
                         instances=n_inst, videos=n_vid, frames=n_frames,
                         frames_by_split=splits, paper_instances=p_inst,
                         paper_videos=p_vid, paper_frames=p_frames,
                         frame_rel_diff=rel, ok=row_ok))
        print(f"{cat:24s} {n_inst:4d}/{p_inst:<4d} {n_vid:5d}/{p_vid:<5d} "
              f"{n_frames:8d} / {p_frames / 1e3:5.1f}k ({100 * rel:4.2f}%)  "
              f"{'ok' if row_ok else 'MISMATCH'}", flush=True)
    if len(args.categories) == len(CATEGORIES):
        rel = abs(tot[2] - PAPER_TOTAL[2]) / PAPER_TOTAL[2]
        tot_ok = tot[0] == PAPER_TOTAL[0] and tot[1] == PAPER_TOTAL[1] and rel <= FRAME_TOL
        ok &= tot_ok
        print(f"{'TOTAL':24s} {tot[0]:4d}/{PAPER_TOTAL[0]:<4d} {tot[1]:5d}/{PAPER_TOTAL[1]:<5d} "
              f"{tot[2]:8d} / {PAPER_TOTAL[2] / 1e3:5.1f}k ({100 * rel:4.2f}%)  "
              f"{'ok' if tot_ok else 'MISMATCH'}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "table2_stats.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(rows=rows, totals=tot, ok=ok), fp, indent=1)
    print(f"[table2] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
