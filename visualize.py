"""Starter plots: the source robot trajectories and a four-step bracket motion."""

import argparse
from pathlib import Path

import numpy as np

from demo import source_setup
from locomotion_helpers import integrate_twist, lie_bracket, se2_matrix, se2_pose


def sample_motion(start, velocity, duration, samples=80):
    """Sample an exact constant-body-twist trajectory; returns poses (N,3)."""
    return np.array([
        se2_pose(integrate_twist(start, velocity, t)).ravel()
        for t in np.linspace(0, duration, samples)
    ])


def draw_frame(ax, pose, color, length=0.15):
    """Draw the body's x axis (solid) and y axis (faint)."""
    x, y, theta = pose
    for angle, alpha in ((theta, 1), (theta + np.pi / 2, 0.35)):
        ax.annotate("", xy=(x + length * np.cos(angle), y + length * np.sin(angle)),
                    xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color=color, alpha=alpha))


def build_figure(duration=1.0, step=np.pi / 4, samples=80):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    g_r, g_s, xi_r, xi_s = source_setup()
    ax = axes[0]
    for name, g, xi, color in (("R", g_r, xi_r, "tab:blue"),
                                ("S", g_s, xi_s, "tab:orange")):
        poses = sample_motion(g, xi, duration, samples)
        ax.plot(poses[:, 0], poses[:, 1], color=color, label=f"Robot {name}")
        ax.scatter(*poses[0, :2], color=color, marker="o", s=35)
        ax.scatter(*poses[-1, :2], color=color, marker="s", s=35)
        for pose in poses[np.linspace(0, samples - 1, 5, dtype=int)]:
            draw_frame(ax, pose, color, length=0.22)
    ax.set_title(f"Original setup: {duration:g} s of body motion\nCircle = start; square = end")

    ax = axes[1]
    g = se2_matrix(0, 0, 0)
    draw_frame(ax, se2_pose(g).ravel(), "black")
    ax.scatter(0, 0, color="black", s=25, label="Start")
    controls = [("1: forward", (1, 0, 0)), ("2: rotate", (0, 0, 1)),
                ("3: backward", (-1, 0, 0)), ("4: unrotate", (0, 0, -1))]
    for (label, xi), color in zip(controls, ("tab:blue", "tab:orange", "tab:red", "tab:purple")):
        poses = sample_motion(g, xi, step, samples)
        ax.plot(poses[:, 0], poses[:, 1], color=color, lw=2, label=label)
        # Pure rotation has a fixed origin; a small arc makes it visible.
        if xi[2]:
            angle = poses[0, 2] + np.linspace(0, xi[2] * step, samples)
            radius = 0.12
            arc_x = poses[0, 0] + radius * np.cos(angle)
            arc_y = poses[0, 1] + radius * np.sin(angle)
            ax.plot(arc_x, arc_y, color=color, lw=2)
            ax.annotate("", xy=(arc_x[-1], arc_y[-1]),
                        xytext=(arc_x[-2], arc_y[-2]),
                        arrowprops=dict(arrowstyle="->", color=color))
        g = integrate_twist(g, xi, step)
        draw_frame(ax, se2_pose(g).ravel(), color)
    bracket = lie_bracket((1, 0, 0), (0, 0, 1)).ravel()
    predicted = step**2 * bracket
    ax.plot([0, predicted[0]], [0, predicted[1]], "k--", alpha=0.6,
            label="Leading bracket term")
    final = se2_pose(g).ravel()
    ax.scatter(*final[:2], color="tab:purple", marker="s", zorder=4, label="Final pose")
    ax.set_title(f"Forward / rotate / backward / unrotate\nStep = {step:.3g}; try --step 0.1")
    for ax in axes:
        ax.set(xlabel="World x", ylabel="World y", aspect="equal")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
        ax.margins(0.2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=1.0, help="Robot motion duration.")
    parser.add_argument("--step", type=float, default=np.pi / 4, help="Bracket loop segment duration.")
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--save", type=Path, help="Save a figure, e.g. output/locomotion.png.")
    parser.add_argument("--no-show", action="store_true", help="Render without opening a window.")
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    if not np.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be finite and positive")
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = build_figure(args.duration, args.step, args.samples)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=160)
        print(f"Saved {args.save}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
