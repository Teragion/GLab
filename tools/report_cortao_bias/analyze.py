"""Offline statistics for docs/cortao_bias_perf_report.md from the raw AO_BentNormal dumps of the data_<scene> batches.

    python tools/report_cortao_bias/analyze.py [--only cfg,cfg] [scene ...]

--only re-analyses just the named configurations and merges them into the existing stats files.

Per view and configuration, from K = 32 consecutive frames (temporal noise on, TAA off) and a 1024 spp RTAO reference
with the matching bent normal weighting:

  bias    of the K-frame mean ("converged": what a static camera integrates to):
            visibility bias / MAE, bent normal angle to the reference, bend gain
  noise   temporal, per pixel, about the K-frame mean:
            visibility sigma; bent normal RMS angle sigma_B = sqrt(2 (1 - R) K / (K - 1)), R = |mean of unit vectors|
            the same after a 5x5 box blur of every frame (the part a 3x3 spatial filter / TAA neighbourhood cannot hide)
            the same for 8-frame block means (how fast temporal accumulation removes it)
  ambient the two put on one scale: A = V * E(B), E(B) = (1 + B.d) / 2 (hemisphere light of unit contrast) for the six
            axis directions d; temporal sigma and converged MAE of A with (a) both, (b) only V, (c) only B from the test.

Writes out/bias_report/stats/<scene>_<view>.json (numbers) and .npz (maps for figures.py).
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aobn  # noqa: E402
from make_batches import CONFIGS, RAW_CONFIGS, RAY_CONFIGS, SCENES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "out", "bias_report")
STATS = os.path.join(OUT, "stats")

BLUR = 5          # box size of the low-frequency noise measure
BLOCK = 8         # frames per block for the temporal-accumulation measure
AXES = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)

VREF_BINS = np.linspace(0.0, 1.0, 11)
DEPTH_BINS = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 1e9])
ALPHA_BINS = np.array([0.0, 30.0, 50.0, 65.0, 80.0, 90.001])     # angle between N and V, degrees
OCC_CLASSES = {"open": (0.95, 1.01), "mid": (0.6, 0.95), "occluded": (-0.01, 0.6)}

COSINE_BENT = {"g33c", "c16c", "c16cc", "c16c_r32", "g33c_dn0", "c16c_nofilter"}     # configurations compared against the cosine-weighted reference


def normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-6)


def unbiased_var(sum_x, sum_xx, k):
    return np.maximum(sum_xx - sum_x * sum_x / k, 0.0) / (k - 1)


def blur(a):
    return uniform_filter(a, size=(BLUR, BLUR) + (1,) * (a.ndim - 2), mode="nearest")


def binned(values, keys, bins, mask):
    """Mean of values per bin of keys (None for empty bins)."""
    idx = np.digitize(keys[mask], bins) - 1
    v = values[mask]
    out = []
    for i in range(len(bins) - 1):
        sel = idx == i
        out.append(float(v[sel].mean()) if sel.any() else None)
    return out


def analyze_config(frames_iter, k, ref, normal, valid, vref_ambient):
    """frames_iter yields (h, w, 4) arrays. ref = (h, w, 4) reference with the matching bent normal weighting."""
    h, w = valid.shape
    ref_b = normalize(ref[..., :3])
    ref_v = ref[..., 3]
    ref_e = 0.5 * (1.0 + ref_b @ AXES.T)                       # (h, w, 6)

    s_v = np.zeros((h, w)); s_vv = np.zeros((h, w)); s_b = np.zeros((h, w, 3))
    s_lv = np.zeros((h, w)); s_lvv = np.zeros((h, w)); s_lb = np.zeros((h, w, 3)); s_lbb = np.zeros((h, w))
    blocks_v, blocks_b = [], []
    blk_v = np.zeros((h, w)); blk_b = np.zeros((h, w, 3))
    s_a = np.zeros((3, h, w, 6), np.float32); s_aa = np.zeros((3, h, w, 6), np.float32)
    sf_abs_v = 0.0; sf_ang = 0.0

    for i, frame in enumerate(frames_iter):
        b = normalize(frame[..., :3]); v = frame[..., 3]
        s_v += v; s_vv += v * v; s_b += b
        lv = blur(v); lb = blur(b)
        s_lv += lv; s_lvv += lv * lv; s_lb += lb; s_lbb += (lb * lb).sum(-1)
        blk_v += v; blk_b += b
        if (i + 1) % BLOCK == 0:
            blocks_v.append(blk_v / BLOCK); blocks_b.append(normalize(blk_b))
            blk_v = np.zeros((h, w)); blk_b = np.zeros((h, w, 3))
        e = 0.5 * (1.0 + b @ AXES.T)
        for j, a in enumerate((v[..., None] * e, v[..., None] * ref_e, ref_v[..., None] * e)):
            s_a[j] += a; s_aa[j] += a * a
        sf_abs_v += float(np.abs(v - ref_v)[valid].mean())
        sf_ang += float(aobn.angle_deg(b, ref_b)[valid].mean())

    m = valid
    mean_v = s_v / k
    sig_v = np.sqrt(unbiased_var(s_v, s_vv, k))
    mean_b = normalize(s_b)
    resultant = np.linalg.norm(s_b, axis=-1) / k
    sig_b = np.degrees(np.sqrt(np.maximum(2.0 * (1.0 - resultant), 0.0) * k / (k - 1)))     # RMS angle, degrees
    sig_lv = np.sqrt(unbiased_var(s_lv, s_lvv, k))
    sig_lb = np.degrees(np.sqrt(np.maximum(s_lbb - (s_lb * s_lb).sum(-1) / k, 0.0) / (k - 1)))

    # temporal accumulation: sigma of 8-frame block means
    nb = len(blocks_v)
    bv = np.stack(blocks_v); bb = np.stack(blocks_b)
    sig_v_blk = bv.std(0, ddof=1)
    res_blk = np.linalg.norm(bb.sum(0), axis=-1) / nb
    sig_b_blk = np.degrees(np.sqrt(np.maximum(2.0 * (1.0 - res_blk), 0.0) * nb / (nb - 1)))

    dv = mean_v - ref_v
    err_b = aobn.angle_deg(mean_b, ref_b)

    # bend: tangential part of the bent normal relative to the G-buffer normal
    def tangential(x):
        return x - (x * normal).sum(-1, keepdims=True) * normal
    t_test = tangential(mean_b); t_ref = tangential(ref_b)
    bend_gain = float((t_test * t_ref).sum(-1)[m].sum() / max((t_ref * t_ref).sum(-1)[m].sum(), 1e-9))
    bend_test = aobn.angle_deg(mean_b, normal); bend_ref = aobn.angle_deg(ref_b, normal)

    def rms(x, mask=m):
        return float(np.sqrt(np.mean(np.square(x[mask]))))

    # ambient: temporal sigma (RMS over pixels and the 6 light directions) and converged MAE against V_ref * E(B_ref)
    amb_ref = ref_v[..., None] * ref_e
    ambient = {}
    for j, name in enumerate(("both", "v_only", "b_only")):
        var = np.maximum(s_aa[j] - s_a[j] * s_a[j] / k, 0.0) / (k - 1)
        ambient[name] = {
            "sigma": float(np.sqrt(var[m].mean())),
            "mae": float(np.abs(s_a[j] / k - amb_ref)[m].mean()),
            "bias": float((s_a[j] / k - amb_ref)[m].mean()),
        }

    stats = {
        "v": {
            "bias": float(dv[m].mean()), "mae_converged": float(np.abs(dv)[m].mean()), "mae_single": sf_abs_v / k,
            "rmse_converged": rms(dv),
            "sigma": rms(sig_v), "sigma_mean": float(sig_v[m].mean()), "sigma_blur": rms(sig_lv), "sigma_block": rms(sig_v_blk),
        },
        "b": {
            "err_converged": float(err_b[m].mean()), "err_converged_median": float(np.median(err_b[m])),
            "err_converged_p95": float(np.percentile(err_b[m], 95)), "err_single": sf_ang / k,
            "bend_gain": bend_gain, "bend_test": float(bend_test[m].mean()), "bend_ref": float(bend_ref[m].mean()),
            "sigma": rms(sig_b), "sigma_mean": float(sig_b[m].mean()), "sigma_median": float(np.median(sig_b[m])),
            "sigma_p95": float(np.percentile(sig_b[m], 95)),
            "sigma_blur": rms(sig_lb), "sigma_block": rms(sig_b_blk),
        },
        "ambient": ambient,
    }
    maps = {"mean_v": mean_v, "sig_v": sig_v, "mean_b": mean_b, "sig_b": sig_b, "err_b": err_b}
    return stats, maps


def breakdowns(maps, ref, gz, alpha, valid):
    ref_v = ref[..., 3]
    dv = maps["mean_v"] - ref_v
    sq_b = np.square(maps["sig_b"]); sq_v = np.square(maps["sig_v"])
    out = {
        "by_vref": {"bias": binned(dv, ref_v, VREF_BINS, valid),
                    "mean_test": binned(maps["mean_v"], ref_v, VREF_BINS, valid)},
        "by_depth": {"bias": binned(dv, gz, DEPTH_BINS, valid), "mae": binned(np.abs(dv), gz, DEPTH_BINS, valid),
                     "b_err": binned(maps["err_b"], gz, DEPTH_BINS, valid),
                     "b_sigma_sq": binned(sq_b, gz, DEPTH_BINS, valid), "v_sigma_sq": binned(sq_v, gz, DEPTH_BINS, valid)},
        "by_alpha": {"bias": binned(dv, alpha, ALPHA_BINS, valid), "b_err": binned(maps["err_b"], alpha, ALPHA_BINS, valid),
                     "b_sigma_sq": binned(sq_b, alpha, ALPHA_BINS, valid), "v_sigma_sq": binned(sq_v, alpha, ALPHA_BINS, valid)},
        "by_occlusion": {},
    }
    for name, (lo, hi) in OCC_CLASSES.items():
        sel = valid & (ref_v >= lo) & (ref_v < hi)
        if sel.any():
            out["by_occlusion"][name] = {
                "fraction": float(sel.sum() / valid.sum()), "bias": float(dv[sel].mean()),
                "b_err": float(maps["err_b"][sel].mean()), "b_sigma": float(np.sqrt(sq_b[sel].mean())),
                "v_sigma": float(np.sqrt(sq_v[sel].mean()))}
    return out


def fractions(keys, bins, valid):
    idx = np.digitize(keys[valid], bins) - 1
    return [float((idx == i).mean()) for i in range(len(bins) - 1)]


def analyze_view(scene, view, only=None):
    rows = aobn.runs(os.path.join(OUT, "data_" + scene))
    for extra in ("rays_", "raw_"):
        extra_dir = os.path.join(OUT, extra + scene)
        if os.path.exists(os.path.join(extra_dir, "runs.csv")):
            rows.update(aobn.runs(extra_dir))
    json_path = os.path.join(STATS, f"{scene}_{view}.json")
    npz_path = os.path.join(STATS, f"{scene}_{view}.npz")

    def first(name):
        return aobn.load(rows[f"{view}_{name}"]["prefix"] + "_f000.aobn")

    gz_tex = first("gbuf_z")
    normal = gz_tex[..., :3]
    valid = np.linalg.norm(normal, axis=-1) > 0.5
    normal = normalize(normal)
    gz = gz_tex[..., 3]
    alpha = np.degrees(np.arccos(np.clip(np.abs(first("gbuf_nv")[..., 3]), 0.0, 1.0)))
    refs = {"cos": first("ref_cos"), "uni": first("ref_uni")}
    ref2 = first("ref_uni_seed1")

    result = {
        "scene": scene, "view": view, "valid_fraction": float(valid.mean()),
        "bins": {"vref": VREF_BINS.tolist(), "depth": DEPTH_BINS[:-1].tolist() + [None], "alpha": ALPHA_BINS.tolist()},
        "fractions": {"vref": fractions(refs["cos"][..., 3], VREF_BINS, valid), "depth": fractions(gz, DEPTH_BINS, valid),
                      "alpha": fractions(alpha, ALPHA_BINS, valid)},
        "reference": {
            "mean_v": float(refs["cos"][..., 3][valid].mean()),
            # two independent 1024 spp references: angle / sqrt(2) = noise of one of them
            "uni_seed_angle": float(aobn.angle_deg(normalize(refs["uni"][..., :3]), normalize(ref2[..., :3]))[valid].mean()),
            "v_seed_absdiff": float(np.abs(refs["uni"][..., 3] - ref2[..., 3])[valid].mean()),
            "cos_vs_uni_angle": float(aobn.angle_deg(normalize(refs["cos"][..., :3]), normalize(refs["uni"][..., :3]))[valid].mean()),
            "bend_cos": float(aobn.angle_deg(normalize(refs["cos"][..., :3]), normal)[valid].mean()),
            "bend_uni": float(aobn.angle_deg(normalize(refs["uni"][..., :3]), normal)[valid].mean()),
        },
        "configs": {},
    }
    npz = {"valid": valid, "gz": gz.astype(np.float16), "alpha": alpha.astype(np.float16), "normal": normal.astype(np.float16),
           "ref_cos": refs["cos"].astype(np.float16), "ref_uni": refs["uni"].astype(np.float16)}

    if only:
        with open(json_path, encoding="utf-8") as f:
            result = json.load(f)
        with np.load(npz_path) as old:
            npz = {key: old[key] for key in old.files}

    for cfg in CONFIGS + RAY_CONFIGS + RAW_CONFIGS:
        name = cfg["name"]
        if (only and name not in only) or f"{view}_{name}" not in rows:
            continue
        row = rows[f"{view}_{name}"]
        k = row["dump_frames"]
        ref = refs["cos" if name in COSINE_BENT else "uni"]
        frames = (aobn.load(f"{row['prefix']}_f{i:03d}.aobn") for i in range(k))
        stats, maps = analyze_config(frames, k, ref, normal, valid, None)
        stats.update(breakdowns(maps, ref, gz, alpha, valid))
        if name in COSINE_BENT:
            # the technique's cosine-weighted bent normal judged against the uniform-weighted reference
            stats["b"]["err_converged_vs_uni_ref"] = float(
                aobn.angle_deg(maps["mean_b"], normalize(refs["uni"][..., :3]))[valid].mean())
        result["configs"][name] = stats
        for key, value in maps.items():
            npz[f"{name}.{key}"] = value.astype(np.float16)
        print(f"  {name:10s} V bias {stats['v']['bias']:+.4f} MAE {stats['v']['mae_converged']:.4f} sigma {stats['v']['sigma']:.4f} | "
              f"B err {stats['b']['err_converged']:.2f} sigma {stats['b']['sigma']:.2f} blur {stats['b']['sigma_blur']:.2f} "
              f"block {stats['b']['sigma_block']:.2f} gain {stats['b']['bend_gain']:.2f} | amb sigma "
              f"{stats['ambient']['both']['sigma']:.4f} (V {stats['ambient']['v_only']['sigma']:.4f}, B {stats['ambient']['b_only']['sigma']:.4f})",
              flush=True)

    os.makedirs(STATS, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    np.savez_compressed(npz_path, **npz)


def main():
    args = sys.argv[1:]
    only = None
    if args and args[0] == "--only":
        only = set(args[1].split(","))
        args = args[2:]
    for scene in args or list(SCENES):
        for _, view in SCENES[scene][1]:
            print(f"{scene} / {view}", flush=True)
            analyze_view(scene, view, only)


if __name__ == "__main__":
    main()
