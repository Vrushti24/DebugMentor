"""
Generates a professional architecture diagram as PNG for the technical report.
Run: python -m evaluation.architecture_diagram
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

OUTPUT = "evaluation/plots/architecture_diagram.png"

# ── Colour palette ─────────────────────────────────────────────────────────────
C = {
    "orch":      "#6A1B9A",   # deep purple  — orchestrator
    "agent":     "#1565C0",   # deep blue    — agents
    "rl":        "#0D47A1",   # darker blue  — RL algorithms
    "tool":      "#2E7D32",   # deep green   — tools
    "sim":       "#E65100",   # deep orange  — simulator
    "bg":        "#F5F5F5",
    "white":     "#FFFFFF",
    "arrow":     "#424242",
    "text":      "#FFFFFF",
    "text_dark": "#212121",
    "border":    "#BDBDBD",
}


def box(ax, x, y, w, h, label, sublabel="", color="#1565C0",
        fontsize=9, sublabel_size=7.5):
    """Draw a rounded rectangle with label and optional sublabel."""
    patch = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.02",
        facecolor=color, edgecolor="white", linewidth=1.5, zorder=3
    )
    ax.add_patch(patch)
    if sublabel:
        ax.text(x, y + h*0.12, label, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=C["text"], zorder=4)
        ax.text(x, y - h*0.22, sublabel, ha="center", va="center",
                fontsize=sublabel_size, color="#CFD8DC", zorder=4,
                style="italic")
    else:
        ax.text(x, y, label, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=C["text"], zorder=4)


def inner_box(ax, x, y, w, h, label, color="#0D47A1"):
    """Inner algorithm box (lighter style)."""
    patch = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.015",
        facecolor=color, edgecolor="#90CAF9", linewidth=1.0, zorder=4,
        alpha=0.92
    )
    ax.add_patch(patch)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=C["text"], zorder=5)


def arrow(ax, x1, y1, x2, y2, label="", color="#424242", style="->",
          lw=1.4, connectionstyle="arc3,rad=0.0"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style, color=color,
            lw=lw, connectionstyle=connectionstyle
        ),
        zorder=2
    )
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.02, my, label, ha="left", va="center",
                fontsize=7, color=color, style="italic", zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])

    # ── Title ──────────────────────────────────────────────────────────────────
    ax.text(7, 9.65, "DebugMentor — System Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color=C["text_dark"])
    ax.text(7, 9.35, "Reinforcement Learning for Agentic Interview Coaching",
            ha="center", va="center", fontsize=9.5, color="#757575", style="italic")

    # ── Orchestrator (top centre) ──────────────────────────────────────────────
    box(ax, 7.0, 8.35, 6.2, 1.1,
        "ORCHESTRATOR",
        "Master controller · Mode switching · Error fallback · Decision logging",
        color=C["orch"], fontsize=10.5)

    # ── Interview Agent (left) ─────────────────────────────────────────────────
    box(ax, 3.1, 6.0, 4.6, 1.55,
        "INTERVIEW AGENT",
        "Question selection via policy gradient",
        color=C["agent"], fontsize=9.5)
    inner_box(ax, 3.1, 5.72, 3.6, 0.58,
              "REINFORCE  ·  PolicyNet: Linear(7→64→32→15)\n"
              "Baseline subtraction · Entropy bonus · Adam lr=3e-4",
              color=C["rl"])

    # ── Debug Coach Agent (right) ──────────────────────────────────────────────
    box(ax, 10.9, 6.0, 4.6, 1.55,
        "DEBUG COACH AGENT",
        "Strategy selection via contextual bandit",
        color=C["agent"], fontsize=9.5)
    inner_box(ax, 10.9, 5.72, 3.7, 0.58,
              "Thompson Sampling  (default)  |  UCB1  (ablation)\n"
              "45 context buckets · Beta(α,β) posteriors · 5 arms",
              color=C["rl"])

    # ── Tools row ─────────────────────────────────────────────────────────────
    # Question Bank
    box(ax, 2.2, 3.6, 3.6, 1.1,
        "QUESTION BANK",
        "Built-in tool · 45 Qs · 5 topics × 3 difficulties",
        color=C["tool"], fontsize=8.5)

    # Performance Tracker
    box(ax, 7.0, 3.6, 3.6, 1.1,
        "PERFORMANCE TRACKER",
        "Built-in tool · Skill vector · Laplace smoothing",
        color=C["tool"], fontsize=8.5)

    # Hint Generator
    box(ax, 11.8, 3.6, 3.6, 1.1,
        "HINT GENERATOR",
        "Custom tool · Socratic hints · Strategy prompts",
        color=C["tool"], fontsize=8.5)

    # ── Learner Simulator (bottom) ─────────────────────────────────────────────
    box(ax, 7.0, 1.45, 6.5, 1.1,
        "LEARNER SIMULATOR",
        "beginner  |  intermediate  |  advanced   ·   Calibrated solve probabilities · Learning effect",
        color=C["sim"], fontsize=9)

    # ── Arrows ────────────────────────────────────────────────────────────────
    # Orchestrator → Interview Agent
    arrow(ax, 5.3, 7.8, 4.2, 6.78, "interview\nmode",
          color="#CE93D8", connectionstyle="arc3,rad=0.0")
    # Orchestrator → Debug Coach Agent
    arrow(ax, 8.7, 7.8, 9.8, 6.78, "debug\nmode",
          color="#CE93D8", connectionstyle="arc3,rad=0.0")

    # Interview Agent → Question Bank
    arrow(ax, 2.8, 5.23, 2.4, 4.15, "get question", color="#81C784")
    # Interview Agent → Performance Tracker (state read)
    arrow(ax, 4.0, 5.23, 6.0, 4.15, "", color="#81C784")
    ax.text(5.2, 4.85, "read state", ha="center", fontsize=7, color="#81C784", style="italic")

    # Debug Coach Agent → Hint Generator
    arrow(ax, 11.2, 5.23, 11.5, 4.15, "coaching\nprompt", color="#81C784")
    # Debug Coach → Performance Tracker
    arrow(ax, 10.0, 5.23, 8.0, 4.15, "", color="#81C784")
    ax.text(8.85, 4.85, "update", ha="center", fontsize=7, color="#81C784", style="italic")

    # Performance Tracker ↑ Orchestrator (state feedback)
    arrow(ax, 7.0, 4.15, 7.0, 7.8, "skill\nvector",
          color="#CE93D8", connectionstyle="arc3,rad=0.25")

    # All tools → Learner Simulator
    arrow(ax, 2.2, 3.05, 4.8, 2.0, "", color=C["sim"])
    arrow(ax, 7.0, 3.05, 7.0, 2.0, "", color=C["sim"])
    arrow(ax, 11.8, 3.05, 9.2, 2.0, "", color=C["sim"])
    ax.text(7.0, 2.52, "interact", ha="center", fontsize=7,
            color=C["sim"], style="italic")

    # ── Reward flow annotation ─────────────────────────────────────────────────
    ax.annotate(
        "", xy=(3.1, 5.23), xytext=(3.1, 2.0),
        arrowprops=dict(arrowstyle="->", color="#FFB74D", lw=1.2,
                        connectionstyle="arc3,rad=-0.35"),
        zorder=2
    )
    ax.text(1.3, 3.6, "reward\nsignal", ha="center", fontsize=7,
            color="#FFB74D", style="italic")

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(color=C["orch"],  label="Orchestrator"),
        mpatches.Patch(color=C["agent"], label="RL Agents"),
        mpatches.Patch(color=C["rl"],    label="RL Algorithms"),
        mpatches.Patch(color=C["tool"],  label="Tools"),
        mpatches.Patch(color=C["sim"],   label="Learner Simulator"),
    ]
    ax.legend(handles=legend_items, loc="lower left",
              fontsize=8, framealpha=0.85,
              bbox_to_anchor=(0.01, 0.01),
              title="Component Type", title_fontsize=8)

    # ── Episode flow label ─────────────────────────────────────────────────────
    ax.text(0.25, 5.0,
            "Episode\nLoop\n↓ ↑",
            ha="center", va="center", fontsize=7.5,
            color="#9E9E9E", style="italic")

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUTPUT, dpi=180, bbox_inches="tight", facecolor=C["bg"])
    plt.close(fig)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
