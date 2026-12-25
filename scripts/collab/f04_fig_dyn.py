"""F04 figure 1: confirmation results for H2, H3 (fresh synthetic instances) and H4, H5 (reserved scenario bank)."""
import glob as _glob, os, pathlib, json
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

apply_figure_style(sizes=(9, 8, 7))
OUT = pathlib.Path("research/finalization/F04_CONFIRMATION/figures"); OUT.mkdir(parents=True, exist_ok=True)
E_ = pd.read_csv("research/finalization/F04_CONFIRMATION/F04_dyn_ER_long.csv")
P = pd.read_csv("research/finalization/F04_CONFIRMATION/F04_dyn_policy_long.csv")
res = json.loads(pathlib.Path("research/finalization/F04_CONFIRMATION/F04_RESULTS.json").read_text())
FOCAL, GREY = "#1f5fa8", "#9a9a9a"
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.1, 1.2, 0.9]))
ax = axs[0]
s = E_.groupby(["seed", "regime"]).ER_star_max.mean().reset_index()
REG = ["scarcity", "transition", "access"]
for i, r in enumerate(REG):
    v = s[s.regime == r].ER_star_max.values
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=5, color=GREY, alpha=0.5, linewidths=0)
    ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=FOCAL, lw=1.8)
ax.axhline(1.0, color="#555555", lw=0.6, ls="--")
ax.set_xticks(range(3), ["scarc.", "trans.", "access"])
ax.set_ylabel("expansion regret ER, %")
ax.set_title("Regret of today's optimum")
ax.margins(0.04)
panel_letter(ax, "a", dx=-0.25)
ax = axs[1]
order = ["P5", "P4", "P2m", "P2", "MYO", "P6", "P1"]
names = {"P5": "rolling\nhorizon", "P4": "future-\ncompat.", "P2m": "myopic,\nmatched", "P2": "myopic\nSABIO", "MYO": "myopic\nexact", "P6": "capacity-\nfirst", "P1": "single-\nmachine"}
g = P.groupby(["seed", "policy"]).gap_EX.mean().unstack()
m = [g[k].mean() for k in order]
cols = [FOCAL if k in ("P4", "P2m") else GREY for k in order]
ax.bar(range(len(order)), m, color=cols, width=0.65)
ax.set_xticks(range(len(order)), order)
ax.set_ylabel("gap to exact EX policy, %")
ax.set_title("Adaptive policies vs exact")
panel_letter(ax, "b", dx=-0.2)
ax = axs[2]
a = P[P.policy == "P4"].groupby("seed").exp_cum.mean(); b = P[P.policy == "P2m"].groupby("seed").exp_cum.mean()
rel = (a / b - 1) * 100
h6 = res["dyn"]["H6"]
ax.hist(rel, bins=40, color=FOCAL)
ax.set_xlabel("P4 vs matched P2m, %")
ax.set_ylabel("seeds")
ax.set_title(f"Anticipation adds {h6['mean_rel_pct']:.2f} %")
panel_letter(ax, "c", dx=-0.3)
fig.tight_layout()
path = OUT / "F04_fig2_dynamic.png"
fig.savefig(path)
scratch = pathlib.Path(".cache"); scratch.mkdir(exist_ok=True)
found = render_check(fig, final_width_in=7.2, min_pt=7)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(path).info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open(path).size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target 7.2 in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open(path); w = 720
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open(path).crop(box).save(scratch / f"crop_{letter}.png")
