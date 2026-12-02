"""XeGTAO bent normal 数值验证（配合 docs/xegtao_bent_normal_notes.md）。

只依赖 numpy。各节的输出对应笔记里的表格：
  1. uniform 单切片公式 vs brute-force 半球积分
  2. 误乘 |n_p| 造成的 bias（无遮挡平面，view-tangent 均匀 phi）
  3. 单切片函数的谐波幅值（解释 2 -> 4 个切片噪点消失）
  4. 切片数 vs 噪点（每帧随机旋转，RMS 角误差）
  5. 一侧 horizon 抬高 eps 时 cosine / uniform 的敏感度

约定：V = (0,0,1) 指向相机；N = (sin a, 0, cos a)；切片方向 o = (cos phi, sin phi, 0) 垂直于 V；
切片内 theta 从 V 量起、朝 +o 为正；h0 <= 0 <= h1。
"""
import numpy as np

S, C = np.sin, np.cos
V = np.array([0.0, 0.0, 1.0])


def nrm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def uni_t(h0, h1, n):
    """uniform: integral of (sin, cos)(theta) * |sin theta| over [h0, h1]."""
    return (h0 + h1) / 2 - (S(2 * h0) + S(2 * h1)) / 4, (S(h0) ** 2 + S(h1) ** 2) / 2


def cos_t(h0, h1, n):
    """cosine (XeGTAO / GTAO paper Algorithm 2), without the |n_p| factor."""
    t0 = (6 * S(h0 - n) - S(3 * h0 - n) + 6 * S(h1 - n) - S(3 * h1 - n) + 16 * S(n) - 3 * (S(h0 + n) + S(h1 + n))) / 12
    t1 = (-C(3 * h0 - n) - C(3 * h1 - n) + 8 * C(n) - 3 * (C(h0 + n) + C(h1 + n))) / 12
    return t0, t1


def normal(alpha_deg):
    a = np.radians(alpha_deg)
    return np.array([S(a), 0.0, C(a)])


def slice_sum(N, phis, weight, use_len, eps_plus=0.0):
    """Sum per-slice bent vectors for an unoccluded plane (optionally lift the +o horizon by eps_plus)."""
    B = np.zeros(3)
    for phi in phis:
        o = np.array([C(phi), S(phi), 0.0])
        ax = nrm(np.cross(o, V))
        np_ = N - ax * (N @ ax)
        L = np.linalg.norm(np_)
        n = np.arctan2(o @ N, V @ N)
        h0, h1 = n - np.pi / 2, max(n + np.pi / 2 - eps_plus, 0.0)
        t0, t1 = weight(h0, h1, n)
        B += (o * t0 + V * t1) * (L if use_len else 1.0)
    return nrm(B)


def ang(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


DENSE = (np.arange(2048) + 0.5) / 2048 * np.pi


def main():
    rng = np.random.default_rng(0)

    print("1) uniform slice formula vs brute force (alpha=50, unoccluded)")
    N = normal(50)
    u = nrm(rng.normal(size=(2_000_000, 3)))
    u = u[u @ N > 0]
    print("   brute force :", np.round(nrm(u.mean(0)), 4))
    print("   slice sum   :", np.round(slice_sum(N, DENSE, uni_t, False), 4), " N:", np.round(N, 4))

    print("\n2) bias from multiplying |n_p| (deg between bent and N)")
    print("   alpha | cos*|np| | uni*|np| (wrong) | uni (right)")
    for al in [20, 40, 60, 75]:
        N = normal(al)
        r = [ang(slice_sum(N, DENSE, cos_t, True), N),
             ang(slice_sum(N, DENSE, uni_t, True), N),
             ang(slice_sum(N, DENSE, uni_t, False), N)]
        print(f"   {al:5d} | {r[0]:8.3f} | {r[1]:16.3f} | {r[2]:11.3f}")

    print("\n3) harmonic magnitudes of the per-slice function (component along tilt, period pi)")
    M = 1024
    ph = (np.arange(M) + 0.5) / M * np.pi
    for al in [40, 65, 80]:
        N = normal(al)
        o = np.stack([C(ph), S(ph), 0 * ph], -1)
        n = np.arctan2(o @ N, N @ V)
        ax = nrm(np.cross(o, V))
        L = np.linalg.norm(N - ax * (ax @ N)[:, None], axis=1)
        for name, f, w in [("uni", uni_t, 1.0), ("cos", cos_t, L)]:
            t0, _ = f(n - np.pi / 2, n + np.pi / 2, n)
            spec = np.abs(np.fft.rfft(o[:, 0] * t0 * w)) / M
            print(f"   a={al} {name}: " + " ".join(f"{v:.4f}" for v in spec[:6]))

    print("\n4) RMS bent error (deg), random slice rotation per frame, unoccluded plane")
    print("   alpha | slices | uniform | cosine")
    for al in [40, 65, 80]:
        N = normal(al)
        for ns in [2, 3, 4]:
            eu, ec = [], []
            for _ in range(300):
                phis = (np.arange(ns) + rng.random()) / ns * np.pi
                eu.append(ang(slice_sum(N, phis, uni_t, False), N))
                ec.append(ang(slice_sum(N, phis, cos_t, True), N))
            print(f"   {al:5d} | {ns:6d} | {np.sqrt(np.mean(np.square(eu))):7.2f} | {np.sqrt(np.mean(np.square(ec))):6.2f}")

    print("\n5) sensitivity to lifting only the +o horizon by eps (deg between bent and N)")
    for al in [30, 60, 80]:
        N = normal(al)
        for e in [1, 3]:
            ep = np.radians(e)
            print(f"   alpha={al} eps={e}: cos {ang(slice_sum(N, DENSE, cos_t, True, ep), N):.3f}"
                  f"   uni {ang(slice_sum(N, DENSE, uni_t, False, ep), N):.3f}")


if __name__ == "__main__":
    main()
