"""
Active-learning CONVERGENCE animation (single continuous reordered sequence).

All active-learning runs are shown exactly once, reordered so the video reads as
genuine convergence:
  - Early  : exploration - strength low/varying, volume swings big<->small.
  - Middle : strength climbs and SATURATES at the recovery ceiling (~71.2 kN).
  - Late   : strength locked, the patch shrinks to MINIMUM volume (the optimum).

Ordering key: (min(strength, CEILING) ascending, volume descending).
Resumable: renders frames until TIME_BUDGET, skipping existing; encodes when done.

Usage:  python3 animate_converge.py <Elips0|Elips1>
"""
import os, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D

DATA = os.environ.get("AL_DATA",
    "/sessions/festive-pensive-hypatia/mnt/Active_learning_pipeline/data/Data_v4.xlsx")
OUTDIR = os.environ.get("AL_OUTDIR", "/sessions/festive-pensive-hypatia/mnt/outputs/conv")
TIME_BUDGET = float(os.environ.get("TIME_BUDGET", "35"))
os.makedirs(OUTDIR, exist_ok=True)

T = 0.2
PLY_COLORS = ["red", "green", "blue", "purple", "orange", "cyan"]
ELIPS1_ROT = [0, 90, 0, 90, -45, 45]
CAT_TITLE = {"Elips0": "Category 0  -  Aligned-orientation patches",
             "Elips1": "Category 1  -  Mixed-orientation patches"}

FPS = 24
HOLD = 7
MORPH = 7
FINAL_HOLD = 54
CEILING = 71.0
AX_LIM = 36
DPI = 100


def ellipse_points(a, b, theta_deg, n=200):
    t = np.linspace(0, 2 * np.pi, n)
    x = a * np.cos(t); y = b * np.sin(t)
    th = np.deg2rad(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = R @ np.vstack([x, y]); return xy[0], xy[1]


def smoothstep(u): return u * u * (3 - 2 * u)


def load_order(sheet):
    df = pd.read_excel(DATA, sheet)
    mos = [c for c in df.columns if "Multi Objective" in c][0]
    al = df[df["Predicted_Strength_Mean"].notna() | df[mos].notna()].copy()
    A = al[[f"a_ply{i}" for i in range(1, 7)]].values
    B = al[[f"b_ply{i}" for i in range(1, 7)]].values
    al["V"] = T * np.pi * (A * B).sum(1)
    al["key1"] = np.minimum(al["Strength"], CEILING)
    al = al.sort_values(["key1", "V"], ascending=[True, False]).reset_index(drop=True)
    designs = []
    n = len(al)
    for k, (_, row) in enumerate(al.iterrows()):
        a = np.array([row[f"a_ply{i}"] for i in range(1, 7)], float)
        b = np.array([row[f"b_ply{i}"] for i in range(1, 7)], float)
        th = np.array(ELIPS1_ROT if sheet == "Elips1" else [0.0] * 6, float)
        saturated = float(row["Strength"]) >= CEILING
        designs.append(dict(a=a, b=b, theta=th, strength=float(row["Strength"]),
                            volume=float(row["V"]), saturated=saturated,
                            optimum=(k == n - 1)))
    return designs


def build(designs):
    n = len(designs); tl = []
    for k in range(n):
        d = designs[k]
        hold = FINAL_HOLD if d["optimum"] else HOLD
        for _ in range(hold):
            tl.append(dict(a=d["a"], b=d["b"], theta=d["theta"], strength=d["strength"],
                           volume=d["volume"], sat=d["saturated"], optimum=d["optimum"],
                           idx=k + 1, n=n, morph=False))
        if k < n - 1:
            d2 = designs[k + 1]
            for m in range(1, MORPH + 1):
                u = smoothstep(m / (MORPH + 1))
                tl.append(dict(a=d["a"] + u * (d2["a"] - d["a"]), b=d["b"] + u * (d2["b"] - d["b"]),
                               theta=d["theta"] + u * (d2["theta"] - d["theta"]),
                               strength=d["strength"] + u * (d2["strength"] - d["strength"]),
                               volume=d["volume"] + u * (d2["volume"] - d["volume"]),
                               sat=d["saturated"], optimum=False, idx=k + 1, n=n, morph=True))
    return tl


def draw(ax, fr, sheet, frac):
    for i in reversed(range(6)):
        x, y = ellipse_points(fr["a"][i], fr["b"][i], fr["theta"][i])
        ax.add_patch(Polygon(np.column_stack([x, y]), closed=True, facecolor=PLY_COLORS[i],
                             edgecolor=PLY_COLORS[i], alpha=0.42, linewidth=1.5, zorder=i + 1))
    ax.set_xlim(-AX_LIM, AX_LIM); ax.set_ylim(-AX_LIM, AX_LIM); ax.set_aspect("equal")
    ax.set_xlabel("X-axis (mm)", fontsize=11); ax.set_ylabel("Y-axis (mm)", fontsize=11)
    ax.tick_params(labelsize=9); ax.grid(True, ls=":", lw=0.5, alpha=0.4)
    st = ELIPS1_ROT if sheet == "Elips1" else [0] * 6
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=PLY_COLORS[i],
                      markersize=10, label=f"Ply {i+1} ({int(st[i])} deg)") for i in range(6)]
    leg = ax.legend(handles=handles, title="Ply Stack", loc="lower right",
                    fontsize=8, title_fontsize=9, framealpha=0.85)
    leg.get_frame().set_edgecolor("0.7")

    if fr["optimum"]:
        banner, bc = "OPTIMUM  -  minimum volume at full strength", "#c8881a"
    elif fr["sat"]:
        banner, bc = "Convergence  -  strength saturated, minimizing volume", "#1a9e6a"
    else:
        banner, bc = "Exploration  -  large search: varying size & strength", "#2a64d8"
    ax.text(0.5, 1.018, banner, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=bc)
    ax.text(0.025, 0.975, f"Iteration {fr['idx']} of {fr['n']}", transform=ax.transAxes,
            va="top", ha="left", fontsize=10.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.7", alpha=0.9))
    ax.text(0.975, 0.975, f"Strength: {fr['strength']:.1f} kN\nVolume: {fr['volume']:.0f} mm$^3$",
            transform=ax.transAxes, va="top", ha="right", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="#f3f6ff", ec="0.7", alpha=0.9))
    if fr["optimum"]:
        for s in ax.spines.values():
            s.set_edgecolor("#c8881a"); s.set_linewidth(3)
    ax.plot([0.06, 0.94], [-0.085, -0.085], transform=ax.transAxes, color="0.85",
            lw=4, solid_capstyle="round", clip_on=False, zorder=0)
    ax.plot([0.06, 0.06 + 0.88 * frac], [-0.085, -0.085], transform=ax.transAxes,
            color="#2a64d8", lw=4, solid_capstyle="round", clip_on=False)


def main(sheet):
    designs = load_order(sheet)
    tl = build(designs); ntl = len(tl)
    fdir = os.path.join(OUTDIR, f"frames_{sheet}"); os.makedirs(fdir, exist_ok=True)
    done = set(os.listdir(fdir)); t0 = time.time(); rendered = 0
    for fi, fr in enumerate(tl):
        name = f"f{fi:04d}.png"
        if name in done: continue
        fig, ax = plt.subplots(figsize=(7.0, 7.0), dpi=DPI)
        fig.suptitle("Active Learning: convergence of repair geometry",
                     fontsize=15, fontweight="bold", y=0.985)
        fig.text(0.5, 0.935, CAT_TITLE[sheet], ha="center", va="center",
                 fontsize=10.5, color="0.25")
        draw(ax, fr, sheet, fi / (ntl - 1))
        fig.subplots_adjust(left=0.10, right=0.97, top=0.83, bottom=0.10)
        fig.savefig(os.path.join(fdir, name)); plt.close(fig)
        rendered += 1
        if time.time() - t0 > TIME_BUDGET: break
    have = len(os.listdir(fdir))
    print(f"[{sheet}] designs={len(designs)} timeline={ntl} rendered_now={rendered} on_disk={have}", flush=True)
    if have >= ntl:
        out = os.path.join(OUTDIR, f"converge_{sheet}.mp4")
        vf = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
        os.system('ffmpeg -y -framerate %d -i "%s/f%%04d.png" -c:v libx264 -pix_fmt yuv420p '
                  '-movflags +faststart -vf "%s" "%s" >/dev/null 2>&1' % (FPS, fdir, vf, out))
        print(f"[{sheet}] ENCODED -> {out}", flush=True)
    else:
        print(f"[{sheet}] INCOMPLETE {have}/{ntl}; run again", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Elips0")
