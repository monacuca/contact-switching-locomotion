"""Contact-switching displacement and a trajectory over repeated gait cycles."""

import numpy as np
import locomotion_helpers as lh


def A1(alpha, r):
    """First local connection as a 2D column; alpha is in radians."""
    return lh._matrix([[-r * np.sin(alpha)], [r * np.cos(alpha)]])


def A2(alpha, r):
    """Second local connection, opposite to the first."""
    return lh._matrix([[r * np.sin(alpha)], [-r * np.cos(alpha)]])


# Net displacement for a single gait cycle
def z(alpha, r):
    """Net body displacement for one cycle: (0, -4*r*sin(alpha))."""
    integral_A1 = lh._matrix([[0], [2 * r * np.sin(alpha)]])
    integral_A2 = lh._matrix([[0], [-2 * r * np.sin(alpha)]])
    return -(integral_A1 - integral_A2)

def apply_displacement_to_pose(g, alpha, r):
    """Apply one cycle's displacement in the body's current frame."""
    dis = z(alpha, r)
    displacement_matrix = lh.se2_matrix(dis[0, 0], dis[1, 0], 0)
    return g @ displacement_matrix


def trajectory(t, alpha, r, g_initial=None):
    """Return poses (x, y, theta) at runs 0 through t, including the start.

    t counts complete gait cycles; alpha and r stay fixed across these runs.
    """
    g = lh.se2_matrix(0, 0, 0) if g_initial is None else g_initial
    poses = [lh.se2_pose(g).ravel()]

    # Repeat the same update used for the first two runs, keeping every pose.
    for _ in range(t):
        g = apply_displacement_to_pose(g, alpha, r)
        poses.append(lh.se2_pose(g).ravel())

    return np.array(poses)


def gait_arcs(alpha, r, samples=80):
    """Return the two radius-r arcs of one cycle in the starting body frame."""
    # First contact: integrate -A1(phi, r) as phi goes from -alpha to alpha.
    # These are the exact antiderivatives, sampled for drawing a smooth arc.
    phi = np.linspace(-alpha, alpha, samples)
    arc_A1 = np.column_stack((
        r * (np.cos(alpha) - np.cos(phi)),
        -r * (np.sin(phi) + np.sin(alpha)),
    ))

    # Switch contacts and return from alpha to -alpha, integrating -A2.
    # Start this second arc at the end of the first so the path is continuous.
    phi = np.linspace(alpha, -alpha, samples)
    arc_A2 = np.column_stack((
        r * (np.cos(phi) - np.cos(alpha)),
        r * (np.sin(phi) - np.sin(alpha)),
    ))
    arc_A2 += arc_A1[-1]
    return arc_A1, arc_A2


def plot_trajectory(t, alpha, r):
    """Return separate figures for the trajectory and cumulative displacement."""
    from fractions import Fraction

    import matplotlib.pyplot as plt

    poses = trajectory(t, alpha, r)
    runs = np.arange(t + 1)
    # Measure displacement relative to the initial position, including run 0.
    displacement = poses[:, :2] - poses[0, :2]

    # Display common angles as fractions of pi using Matplotlib's math text.
    ratio = alpha / np.pi
    fraction = Fraction(float(ratio)).limit_denominator(100)
    numerator, denominator = fraction.numerator, fraction.denominator
    if not np.isclose(float(fraction), ratio, rtol=1e-10, atol=1e-12):
        alpha_label = rf"{ratio:.3g}\pi"
    elif numerator == 0:
        alpha_label = "0"
    else:
        sign = "-" if numerator < 0 else ""
        term = r"\pi" if abs(numerator) == 1 else rf"{abs(numerator)}\pi"
        alpha_label = sign + (term if denominator == 1 else rf"\frac{{{term}}}{{{denominator}}}")

    # Separate figures let each plot be exported as its own image.
    path_fig, path_ax = plt.subplots(figsize=(5, 5), layout="constrained")
    displacement_fig, displacement_ax = plt.subplots(figsize=(5, 5), layout="constrained")
    for fig in (path_fig, displacement_fig):
        fig.suptitle(rf"Contact switching: t={t}, r={r:g}, $\alpha={alpha_label}$")

    def direction_arrow(start, end, color):
        """Draw a small arrow pointing forward along a plotted segment."""
        path_ax.annotate("", xy=end, xytext=start, zorder=4,
                         arrowprops=dict(arrowstyle="->", color=color,
                                         lw=1.5, mutation_scale=10,
                                         shrinkA=0, shrinkB=0))

    # Place the same pair of body-frame arcs at the start of each cycle.
    arc_A1, arc_A2 = gait_arcs(alpha, r)
    for cycle, pose in enumerate(poses[:-1]):
        g = lh.se2_matrix(*pose)
        for arc, color, label in ((arc_A1, "red", "Leg 1"), (arc_A2, "blue", "Leg 2")):
            world_arc = arc @ g[:2, :2].T + pose[:2]
            path_ax.plot(world_arc[:, 0], world_arc[:, 1], color=color,
                         label=label if cycle == 0 else None)
            # A short segment near the arc's midpoint shows traversal direction.
            direction_arrow(world_arc[int(0.45 * len(world_arc))],
                            world_arc[int(0.55 * len(world_arc))], color)

    # Connect completed cycles to show their net displacement alongside the arcs.
    path_ax.plot(poses[:, 0], poses[:, 1], color="black", linestyle="--",
                 linewidth=1.5, label=r"$g_b$ (traj)")
    for start, end in zip(poses[:-1, :2], poses[1:, :2]):
        # Point from each cycle endpoint toward the next, along the net motion.
        step = end - start
        direction_arrow(start + 0.45 * step, start + 0.55 * step, "black")
    path_ax.scatter(poses[:, 0], poses[:, 1], color="black", s=15,
                    zorder=3, label=r"$g_b$")
    path_ax.scatter(*poses[0, :2], color="green", zorder=3, label=r"$g_b(t=0)$")
    path_ax.scatter(*poses[-1, :2], color="black", marker="s",
                    zorder=3, label=rf"$g_b(t={t})$")
    path_ax.set(title=rf"Trajectory of $g_b$ (after $t={t}$ cycles)", xlabel="World x", ylabel="World y")
    # Fix the viewing window while keeping the radius-r arcs circular.
    path_ax.set(xlim=(-4, 4), ylim=(-30, 1))
    path_ax.set_aspect("equal", adjustable="box")

    displacement_ax.plot(runs, displacement[:, 0], "o-", markersize=4, label="x displacement")
    displacement_ax.plot(runs, displacement[:, 1], "o-", markersize=4, label="y displacement")
    displacement_ax.set(title="Cumulative displacement", xlabel="Run number", ylabel="Displacement")

    for ax in (path_ax, displacement_ax):
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)

    return path_fig, displacement_fig


def export_parameter_sweep(t):
    """Save both plots for each of the nine requested (alpha, r) pairs."""
    from pathlib import Path
    from zipfile import ZIP_DEFLATED, ZipFile

    import matplotlib.pyplot as plt

    alphas = {"pi_2": np.pi / 2, "pi_4": np.pi / 4, "pi_8": np.pi / 8}
    radii = (0.5, 1, 2)
    output_dir = Path(__file__).resolve().parent / "output" / "parameter_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the same scale for every pair, including the largest displacement.
    # For t=5, alpha=pi/2, r=2, the final y position is -40.
    ymin = -4 * t * max(radii) * max(np.sin(alpha) for alpha in alphas.values())
    files = []
    for alpha_name, alpha in alphas.items():
        for r in radii:
            figures = plot_trajectory(t, alpha, r)
            for fig, name in zip(figures, ("trajectory", "displacement")):
                fig.axes[0].set_ylim(ymin, 1)
                radius_name = f"{r:g}".replace(".", "p")
                output = output_dir / f"alpha_{alpha_name}_r_{radius_name}_{name}.png"
                fig.savefig(output, dpi=150)
                files.append(output)
                plt.close(fig)

    # Bundle this run's images so the entire sweep is easy to download.
    archive_path = output_dir.parent / "parameter_sweep.zip"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for output in files:
            archive.write(output, arcname=output.name)
    print(f"Saved {len(files)} plots to {output_dir}")
    print(f"Saved archive: {archive_path}")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="Export all nine parameter combinations.")
    args = parser.parse_args()

    # Change these three parameters to explore different numbers of cycles,
    # shape amplitudes (radians), and radii.
    t = 5
    alpha = np.pi / 4
    r = 2

    if args.sweep:
        export_parameter_sweep(t)
    else:
        figures = plot_trajectory(t, alpha, r)

        # Export each plot separately, including when running without a desktop GUI.
        output_dir = Path(__file__).resolve().parent / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        for fig, name in zip(figures, ("trajectory", "displacement")):
            output = output_dir / f"contact_switching_{name}.png"
            fig.savefig(output, dpi=150)
            print(f"Saved plot: {output}")

        # Agg renders images but cannot open a window. Only call show() when
        # the canvas has a desktop GUI backend, such as Tk or Qt.
        if figures[0].canvas.required_interactive_framework is not None:
            plt.show()
        else:
            print("No desktop GUI backend available; open the saved PNGs to view the plots.")
        for fig in figures:
            plt.close(fig)
