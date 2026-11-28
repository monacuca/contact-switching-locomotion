"""Contact-switching displacement and a trajectory over repeated gait cycles."""

import numpy as np
import locomotion_helpers as lh
from scipy.integrate import quad_vec

def A1(alpha, r):
    """First local connection as a 2D column; alpha is in radians."""
    return lh._matrix([[-r * np.sin(alpha)], [r * np.cos(alpha)]])


def A2(alpha, r):
    """Second local connection, opposite to the first."""
    return lh._matrix([[-r * np.sin(alpha + np.pi)], [r * np.cos(alpha + np.pi)]])


# Net displacement for a single gait cycle
# def z(alpha, r):
#     """Net body displacement for one cycle: (0, -4*r*sin(alpha))."""
#     integral_A1 = lh._matrix([[0], [2 * r * np.sin(alpha)]])
#     integral_A2 = lh._matrix([[0], [-2 * r * np.sin(alpha)]])
#     return -(integral_A1 - integral_A2)

#Updated integration implementation - no change in results
def z(alpha, r):
    integral_A1, error1 = quad_vec(A1, -alpha, alpha, args=(r,))
    integral_A2, error2 = quad_vec(A2, -alpha, alpha, args=(r,))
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


def plot_trajectory(t, alpha, r, *, include_displacement=True, ylim=(-30, 1), xlim=(-4, 4)):
    """Return a trajectory figure and, optionally, a cumulative-displacement figure."""
    from fractions import Fraction

    import matplotlib.pyplot as plt

    poses = trajectory(t, alpha, r)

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
    figures = [path_fig]
    if include_displacement:
        displacement_fig, displacement_ax = plt.subplots(figsize=(5, 5), layout="constrained")
        figures.append(displacement_fig)
    for fig in figures:
        fig.suptitle(rf"Contact switching: t={t}, r={r:g}, $\alpha={alpha_label}$")

    def direction_arrow(start, end, color):
        """Draw a small arrow pointing forward along a plotted segment."""
        path_ax.annotate("", xy=end, xytext=start, zorder=4,
                         arrowprops=dict(arrowstyle="->", color=color,
                                         lw=0.7, mutation_scale=7,
                                         shrinkA=0, shrinkB=0))

    # Place the same pair of body-frame arcs at the start of each cycle.
    arc_A1, arc_A2 = gait_arcs(alpha, r)
    # Circle centers are the fixed contact points about which the body swings.
    # Both pivots are expressed relative to the start of the complete cycle.
    pivot_A1 = np.array([r * np.cos(alpha), -r * np.sin(alpha)])
    pivot_A2 = np.array([-r * np.cos(alpha), -3 * r * np.sin(alpha)])
    swings = ((arc_A1, pivot_A1, "red", r"$g_b$ (leg 1 swing)"),
              (arc_A2, pivot_A2, "blue", r"$g_b$ (leg 2 swing)"))
    for cycle, pose in enumerate(poses[:-1]):
        g = lh.se2_matrix(*pose)
        # The contact switch lies between the full-cycle endpoints, where
        # the first arc ends and the second begins. Draw a smaller body dot.
        body_position = g[:2, :2] @ arc_A1[-1] + pose[:2]
        path_ax.scatter(*body_position, color="black", s=7, zorder=5,
                        label=r"$g_b$ (half cycle)" if cycle == 0 else None)
        for leg, (arc, pivot, color, label) in enumerate(swings, start=1):
            world_arc = arc @ g[:2, :2].T + pose[:2]
            path_ax.plot(world_arc[:, 0], world_arc[:, 1], color=color,
                         linestyle="--", linewidth=0.8,
                         label=label if cycle == 0 else None)

            # Connect both ends of the swing to its pivot. The two radius-r
            # legs form the zigzag through the large and small body markers.
            world_pivot = g[:2, :2] @ pivot + pose[:2]
            leg_lines = np.array([world_arc[0], world_pivot, world_arc[-1]])
            path_ax.plot(leg_lines[:, 0], leg_lines[:, 1],
                         color=color, linewidth=0.7, marker="o", markersize=3,
                         markevery=[1], alpha=0.35, zorder=1.5,
                         label=rf"Leg {leg} pivot ($r$)" if cycle == 0 else None)

            # Mark the angle between the two leg positions at this pivot.
            # A1 sweeps counterclockwise and A2 clockwise, each through 2*alpha.
            start_radius = world_arc[0] - world_pivot
            start_angle = np.arctan2(start_radius[1], start_radius[0])
            sweep_angle = 2 * alpha if leg == 1 else -2 * alpha
            angles = np.linspace(start_angle, start_angle + sweep_angle, 40)
            angle_arc = world_pivot + 0.18 * abs(r) * np.column_stack((
                np.cos(angles), np.sin(angles),
            ))
            path_ax.plot(angle_arc[:, 0], angle_arc[:, 1],
                         color=color, linewidth=0.6, alpha=0.6)
            # A short segment near the arc's midpoint shows traversal direction.
            direction_arrow(world_arc[int(0.45 * len(world_arc))],
                            world_arc[int(0.55 * len(world_arc))], color)

    path_ax.scatter(poses[:, 0], poses[:, 1], color="black", s=15,
                    zorder=3, label=r"$g_b$")
    path_ax.scatter(*poses[0, :2], color="green", zorder=3, label=r"$g_b(t=0)$")
    path_ax.scatter(*poses[-1, :2], color="black", marker="s",
                    zorder=3, label=rf"$g_b(t={t})$")
    path_ax.set(title=rf"Trajectory of $g_b$ (after $t={t}$ cycles)", xlabel="World x", ylabel="World y")
    # Fix the viewing window while keeping the radius-r arcs circular.
    path_ax.set(xlim=xlim, ylim=ylim)
    path_ax.set_aspect("equal", adjustable="box")

    if include_displacement:
        runs = np.arange(t + 1)
        displacement = poses[:, :2] - poses[0, :2]
        displacement_ax.plot(runs, displacement[:, 0], "o-", markersize=4, label="x displacement")
        displacement_ax.plot(runs, displacement[:, 1], "o-", markersize=4, label="y displacement")
        displacement_ax.set(title="Cumulative displacement", xlabel="Run number", ylabel="Displacement")

    for fig in figures:
        ax = fig.axes[0]
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)

    return tuple(figures)


def plot_single_cycle(alpha, r=1):
    """Show one cycle with its two alpha half-angles and each swing's arc length."""
    fig, = plot_trajectory(1, alpha, r, include_displacement=False)
    fig.set_size_inches(8, 5.5)
    ax = fig.axes[0]
    ax.set(title=r"One cycle of $g_b$", xlim=(-1.7 * r, 1.7 * r),
           ylim=(-4 * r * np.sin(alpha) - 0.3 * r, 0.3 * r))

    arc_A1, arc_A2 = gait_arcs(alpha, r)
    swings = ((arc_A1, np.array([r * np.cos(alpha), -r * np.sin(alpha)]), "red", 1),
              (arc_A2, np.array([-r * np.cos(alpha), -3 * r * np.sin(alpha)]), "blue", -1))
    for leg, (arc, pivot, color, direction) in enumerate(swings, start=1):
        start_radius = arc[0] - pivot
        start_angle = np.arctan2(start_radius[1], start_radius[0])
        middle_angle = start_angle + direction * alpha
        bisector = np.array([np.cos(middle_angle), np.sin(middle_angle)])

        # The middle radius splits the full 2*alpha swing into two alpha angles.
        middle_body = pivot + r * bisector
        ax.plot([pivot[0], middle_body[0]], [pivot[1], middle_body[1]],
                color=color, linewidth=0.6, linestyle=":", alpha=0.45)
        for fraction in (0.25, 0.75):
            angle = start_angle + direction * 2 * alpha * fraction
            position = pivot + 0.32 * r * np.array([np.cos(angle), np.sin(angle)])
            ax.text(*position, r"$\alpha$", color=color, fontsize=9,
                    ha="center", va="center")

        # Match a short arc label on the curve to its formula in the legend.
        position = pivot + 1.12 * r * bisector
        ax.text(*position, rf"$L_{leg}$", color=color, fontsize=10,
                ha="right" if leg == 1 else "left", va="center")
        for line in ax.lines:
            if line.get_label() == rf"$g_b$ (leg {leg} swing)":
                line.set_label(rf"Leg {leg} arc: $L_{leg}=2r\alpha={2 * r * alpha:.3g}$")

    # These are distances along the circular paths, rather than net translation.
    fig.supxlabel(rf"Cycle arc length: $L_1+L_2=4r\alpha={4 * r * alpha:.3g}$",
                  fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=9)
    return fig


def export_single_cycles():
    """Export one radius-1 cycle for each requested shape amplitude."""
    from pathlib import Path

    import matplotlib.pyplot as plt

    output_dir = Path(__file__).resolve().parent / "output" / "single_cycles"
    output_dir.mkdir(parents=True, exist_ok=True)
    for denominator in (2, 4, 8):
        fig = plot_single_cycle(np.pi / denominator, r=1)
        output = output_dir / f"alpha_pi_{denominator}_single_cycle.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
    print(f"Saved 3 single-cycle plots to {output_dir}")


def export_parameter_sweep(t):
    """Save nine trajectories and one comparison of final displacement magnitudes."""
    from pathlib import Path

    import matplotlib.pyplot as plt

    alphas = {"pi_2": np.pi / 2, "pi_4": np.pi / 4, "pi_8": np.pi / 8}
    radii = (0.5, 1, 2)
    output_dir = Path(__file__).resolve().parent / "output" / "parameter_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the same scale for every pair, including the largest displacement.
    # For t=5, alpha=pi/2, r=2, the final y position is -40.
    ymin = -4 * t * max(radii) * max(np.sin(alpha) for alpha in alphas.values())
    final_displacements = np.zeros((len(alphas), len(radii)))
    for alpha_index, (alpha_name, alpha) in enumerate(alphas.items()):
        for radius_index, r in enumerate(radii):
            fig, = plot_trajectory(t, alpha, r, include_displacement=False)
            fig.axes[0].set(ylim=(ymin, 1), xlim=(-5, 5), xticks=(-5, 0, 5))
            radius_name = f"{r:g}".replace(".", "p")
            prefix = f"alpha_{alpha_name}_r_{radius_name}"
            fig.savefig(output_dir / f"{prefix}_trajectory.png", dpi=150)
            plt.close(fig)

            # Displacement is the start-to-finish distance, not arc length.
            poses = trajectory(t, alpha, r)
            final_displacements[alpha_index, radius_index] = np.linalg.norm(
                poses[-1, :2] - poses[0, :2]
            )
            # Remove the old per-pair displacement export that this replaces.
            (output_dir / f"{prefix}_displacement.png").unlink(missing_ok=True)

    # Compare all nine final results in one grouped bar chart.
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    groups = np.arange(len(alphas))
    width = 0.24
    for radius_index, r in enumerate(radii):
        bars = ax.bar(groups + (radius_index - 1) * width,
                      final_displacements[:, radius_index], width,
                      label=rf"$r={r:g}$")
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set(title=rf"Final total displacement after $t={t}$ cycles",
           xlabel=r"Shape amplitude $\alpha$",
           ylabel=rf"Displacement $\|g_b(t={t}) - g_b(t=0)\|$",
           xticks=groups,
           xticklabels=[r"$\pi/2$", r"$\pi/4$", r"$\pi/8$"])
    ax.margins(y=0.15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    summary = output_dir / "final_total_displacement.png"
    fig.savefig(summary, dpi=150)
    plt.close(fig)
    print(f"Saved 9 trajectory plots to {output_dir}")
    print(f"Saved displacement comparison: {summary}")
    export_single_cycles()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="Export all nine parameter combinations.")
    parser.add_argument("--single-cycles", action="store_true", help="Export three annotated radius-1 cycles.")
    args = parser.parse_args()

    # Change these three parameters to explore different numbers of cycles,
    # shape amplitudes (radians), and radii.
    t = 5
    alpha = np.pi / 4
    r = 2

    if args.sweep:
        export_parameter_sweep(t)
    elif args.single_cycles:
        export_single_cycles()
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
