"""Draw the README figures: flow.png (the main flow of a run) and architecture.png (who talks to whom).

Usage (any Python with matplotlib >= 3.6; Times New Roman installed, STIXGeneral, bundled with matplotlib, draws
the circled digits):

    python3 docs/images/make_figures.py

Both PNGs are written next to this script at 300 dpi. Coordinates are in inches from the bottom-left corner.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Office "lighter 80%" fills; one fill per actor, the same in both figures.
AGENT = "#D2E2FB"   # a module agent: a headless Claude Code session
CODE = "#D5D3ED"    # fixed code: the flow engine, a code module
USER = "#FFF3C0"    # you decide
DATA = "#CEE5CC"    # files: the workspace, the progress pages
JOB = "#FFE3F1"     # background jobs on the GPUs
REGION = "#EDEDED"  # a region holding several boxes
REGION_EDGE = "#E7E6E6"

TITLE, SUB, NOTE = 14, 12, 12
ARROW_LW = 2.25

plt.rcParams.update({"font.family": ["Times New Roman", "STIXGeneral"], "text.color": "black",
                     "savefig.dpi": 300})


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fill, title, sub=None, size=TITLE):
    """A rounded box with its lower-left corner at (x, y); a title line and an optional second line."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fill, ec="black",
                                lw=0.9, zorder=2))
    cx, cy = x + w / 2.0, y + h / 2.0
    if sub is None:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=size, zorder=3)
    else:
        ax.text(cx, cy + 0.15, title, ha="center", va="center", fontsize=size, zorder=3)
        ax.text(cx, cy - 0.18, sub, ha="center", va="center", fontsize=SUB, zorder=3, linespacing=1.1)


def region(ax, x, y, w, h, title):
    """A light gray area holding several boxes, its title as plain text at the top."""
    ax.add_patch(Rectangle((x, y), w, h, fc=REGION, ec=REGION_EDGE, lw=0.9, zorder=1))
    ax.text(x + w / 2.0, y + h - 0.25, title, ha="center", va="center", fontsize=TITLE, zorder=3)


def diamond(ax, cx, cy, w, h, fill, text):
    pts = [(cx, cy + h / 2.0), (cx + w / 2.0, cy), (cx, cy - h / 2.0), (cx - w / 2.0, cy)]
    ax.add_patch(Polygon(pts, closed=True, fc=fill, ec="black", lw=0.9, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=TITLE, zorder=3, linespacing=1.05)


def arrow(ax, *pts, both=False):
    """A black elbow connector through `pts` with a triangle head at the end (and at the start with both)."""
    style = "<|-|>" if both else "-|>"
    ax.add_patch(FancyArrowPatch(path=Path(pts), arrowstyle="%s,head_length=0.55,head_width=0.28" % style,
                                 mutation_scale=18, lw=ARROW_LW, color="black", shrinkA=0, shrinkB=0,
                                 joinstyle="miter", capstyle="butt", zorder=4))


def note(ax, x, y, text, ha="center", va="center", size=NOTE):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, zorder=5, linespacing=1.1)


def legend(ax, x, y, items, dy=0.42):
    for i, (fill, label) in enumerate(items):
        yy = y - i * dy
        ax.add_patch(FancyBboxPatch((x, yy - 0.13), 0.42, 0.26, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fill, ec="black", lw=0.9, zorder=2))
        note(ax, x + 0.56, yy, label, ha="left")


def flow_figure(path):
    """The loop ① to ⑤, the top-level check, the stop check, the plan and the milestone; filled by who decides."""
    w, h = 12.4, 5.0
    fig, ax = canvas(w, h)
    bw, bh, top = 1.62, 0.9, 3.95  # top row: boxes of bw x bh with their lower edge at `top`
    lefts = [0.15 + i * 2.07 for i in range(6)]
    row = [("Task intake", "you confirm", USER), ("① Data", "quality gate", AGENT),
           ("② Train & tune", "train gate", AGENT), ("③ Compare", "report only", CODE),
           ("④ Deliver", "reproduction check", AGENT), ("⑤ Judge & decide", "evalset scores", AGENT)]
    for x, (title, sub, fill) in zip(lefts, row):
        box(ax, x, top, bw, bh, fill, title, sub)
    for a, b in zip(lefts, lefts[1:]):
        arrow(ax, (a + bw, top + bh / 2.0), (b, top + bh / 2.0))

    mid = 2.4                       # the row of the two checks and the plan
    cx_check = lefts[5] + bw / 2.0   # under ⑤
    diamond(ax, cx_check, mid, 1.75, 1.15, CODE, "Promote\nor keep?")
    arrow(ax, (cx_check, top), (cx_check, mid + 1.15 / 2.0))
    cx_stop = lefts[4] + bw / 2.0 - 0.3
    diamond(ax, cx_stop, mid, 1.45, 1.15, CODE, "Stop?")
    arrow(ax, (cx_check - 1.75 / 2.0, mid), (cx_stop + 1.45 / 2.0, mid))

    plan_x, plan_w = lefts[2] + 0.1, 2.0
    box(ax, plan_x, mid - bh / 2.0, plan_w, bh, USER, "Approve the plan", "written by ⑤")
    arrow(ax, (cx_stop - 1.45 / 2.0, mid), (plan_x + plan_w, mid))
    note(ax, cx_stop - 1.45 / 2.0 - 0.3, mid + 0.2, "no")
    cx_data = lefts[1] + bw / 2.0
    arrow(ax, (plan_x, mid), (cx_data, mid), (cx_data, top))
    note(ax, cx_data - 0.15, mid + 0.75, "Next round enters\nat ①, ② or ④,\nas the plan names", ha="right")

    low = 0.3                       # the bottom row: milestone and stop
    ms_w = 2.1
    box(ax, cx_stop - ms_w / 2.0, low, ms_w, bh, USER, "Milestone release", "sealed testset, if you agree")
    arrow(ax, (cx_stop, mid - 1.15 / 2.0), (cx_stop, low + bh))
    note(ax, cx_stop + 0.2, mid - 0.95, "yes", ha="left")
    end_x = cx_check - 0.8
    box(ax, end_x, low, 1.6, bh, CODE, "Stop & deliver", "run report")
    arrow(ax, (cx_stop + ms_w / 2.0, low + bh / 2.0), (end_x, low + bh / 2.0))

    legend(ax, 0.2, 1.2, [(AGENT, "Agent (Claude Code session)"), (CODE, "Fixed code in rsi run"),
                           (USER, "You decide")])
    fig.savefig(path, dpi=300)
    plt.close(fig)


def architecture_figure(path):
    """You and the operator, the flow engine, the module agents, the workspace and the GPU jobs."""
    w, h = 11.0, 5.5
    fig, ax = canvas(w, h)
    # Column A: you, the operator skill, the progress pages.
    box(ax, 0.2, 4.2, 2.3, 0.9, USER, "You", "request, answers")
    box(ax, 0.2, 2.45, 2.3, 0.9, AGENT, "Operator skill", "optional session")
    box(ax, 0.2, 0.3, 2.3, 1.0, DATA, "Progress pages", "dashboard, run report")
    arrow(ax, (1.35, 4.2), (1.35, 3.35), both=True)
    # Column B: the flow engine and the workspace.
    region(ax, 3.4, 2.05, 4.0, 3.3, "Flow engine (rsi run)")
    inner = [(3.55, 3.75, "next_action", "picks the next step"), (5.55, 3.75, "Briefs", "inputs, budget, goal"),
             (3.55, 2.2, "Registration", "validate, recompute"), (5.55, 2.2, "Rules", "gates, promotion, stop")]
    for x, y, title, sub in inner:
        box(ax, x, y, 1.7, 0.95, CODE, title, sub, size=13)
    box(ax, 3.4, 0.3, 4.0, 1.0, DATA, "Workspace", "STATE.json, registry.jsonl, artifacts/, work/")
    arrow(ax, (2.5, 2.9), (3.4, 2.9))
    note(ax, 2.95, 3.25, "rsi run\nrsi answer", size=11)
    arrow(ax, (5.4, 2.05), (5.4, 1.3), both=True)
    note(ax, 5.55, 1.67, "register, read state", ha="left", size=11)
    arrow(ax, (3.4, 0.8), (2.5, 0.8))
    note(ax, 2.95, 1.05, "rewrite", size=11)
    # Column C: the modules and the GPU jobs.
    region(ax, 8.4, 2.05, 2.4, 3.3, "Modules")
    mods = [("① rsi-data", AGENT), ("② rsi-train", AGENT), ("③ rsi-compare", CODE), ("④ rsi-deliver", AGENT),
            ("⑤ rsi-judge", AGENT)]
    for i, (name, fill) in enumerate(mods):
        box(ax, 8.55, 4.45 - i * 0.55, 2.1, 0.44, fill, name, size=13)
    arrow(ax, (7.4, 4.3), (8.4, 4.3))
    note(ax, 7.9, 4.52, "brief", size=11)
    arrow(ax, (8.4, 3.0), (7.4, 3.0))
    note(ax, 7.9, 3.22, "hand-back", size=11)
    box(ax, 8.4, 0.3, 2.4, 1.0, JOB, "GPU long jobs", "training, inference")
    arrow(ax, (9.6, 2.05), (9.6, 1.3))
    note(ax, 9.75, 1.67, "start in the\nbackground", ha="left", size=11)
    arrow(ax, (8.4, 0.8), (7.4, 0.8))
    note(ax, 7.9, 1.17, "completion\nmarker", size=11)
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    flow_figure(os.path.join(HERE, "flow.png"))
    architecture_figure(os.path.join(HERE, "architecture.png"))
