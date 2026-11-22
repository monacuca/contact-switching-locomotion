"""Plot optimal alpha and maximum effectiveness versus T_alpha / T_beta."""

import numpy as np
import contact_switching as cs

#Outdated
def get_optimal_alpha(r, T_alpha, T_beta, sample):
    max_alpha = np.pi/2

    max_e = None
    max_a = None
    max_r = None
    for a in np.arange(0, max_alpha + sample, sample):
        z_ac =  cs.z(a, r)
        T = 2*(T_alpha + T_beta)
        ratio = (T_alpha)/(T_beta)
        eff =  np.abs(z_ac[1])/T
        if max_e is None or eff > max_e:
            max_e = eff
            max_a = a
            max_r = ratio

    return max_e[0], max_a, max_r

#Outdated
def plot_optimal_alpha(T_alpha, T_beta, r, sample):
    """Plot the maximizing alpha on y and maximum effectiveness on x."""
    import matplotlib.pyplot as plt

    max_e, max_a, _ = get_optimal_alpha(r=r, T_alpha=T_alpha, T_beta=T_beta, sample=sample)
    fig, ax = plt.subplots()
    ax.scatter([max_e], [max_a], s=70)
    ax.annotate(f"({max_e:.4g}, {max_a:.4g})", (max_e, max_a),
                xytext=(8, 8), textcoords="offset points")
    ax.set(xlabel="Maximum effectiveness",
           ylabel=r"Optimal $\alpha$ (rad)",
           title="Alpha at maximum effectiveness")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    return fig, ax


def optimize_alphas(angles, ratios, r=1.0, motor_rate =  0.5 * 2 * np.pi):
    angles = np.asarray(angles, dtype=float)
    ratios = np.asarray(ratios, dtype=float)

    maxes = []
    T_alpha_ref = (np.pi/2)/motor_rate
    for ratio in ratios:
        best = None
        T_beta = T_alpha_ref/ratio
        for alpha in angles:
            T_alpha = 2.0* alpha/motor_rate
            z_ac =  cs.z(alpha, r)
            T = 2*(T_alpha + T_beta)
            eff_y = float(np.abs(z_ac[1, 0])/T)
            if best is None or eff_y > best[0]:
                best = [eff_y, alpha, ratio]
        maxes.append(best)
    return np.asarray(maxes)


def plot_optimal_alpha_vs_ratio(angles, ratios, r=1.0, motor_rate= 0.5 * 2 * np.pi):
    """Plot the alpha and efficiency returned by optimize_alphas versus ratio."""
    import matplotlib.pyplot as plt

    results = optimize_alphas(angles, ratios, r=r, motor_rate=motor_rate)
    results = results[np.argsort(results[:, 2])]
    efficiencies, optimal_alphas, optimal_ratios = results.T

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    axes[0].plot(optimal_ratios, optimal_alphas, color="tab:blue")
    axes[0].set(ylabel=r"Optimal $\alpha$ (rad)")
    axes[1].plot(optimal_ratios, efficiencies, color="tab:orange")
    axes[1].set(xlabel=r"Time ratio $T_\alpha / T_\beta$",
                ylabel="Maximum efficiency")
    for ax in axes:
        ax.grid(True, linestyle=":", alpha=0.5)
    fig.suptitle(rf"$r={r:g}$, motor_rate={motor_rate:g}")
    fig.tight_layout()
    return fig, axes

def plot_optimal_trajectory(angles, ratio, r=1.0, motor_rate=0.5*2*np.pi, cycles=5):
    results = optimize_alphas(angles, ratio, r=r, motor_rate=motor_rate)
    results = results[np.argsort(results[:, 2])]
    efficiency, optimal_alpha, optimal_ratio = results.T
    fig, = cs.plot_trajectory(cycles, optimal_alpha[0], r, include_displacement=False, ylim=(-20,1))

    return fig, efficiency, optimal_ratio, optimal_alpha

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimal-alpha", action="store_true",
                        help="Plot optimal alpha against maximum effectiveness using the values in code.")
    parser.add_argument("--optimal-trajectory", action="store_true",
                        help="Plot optimal trajectory for a given time ratio.")
    args = parser.parse_args()

    # Edit these values for the single-point plot or the ratio sweep.
    motor_rate = 0.5 * 2 * np.pi
    angles =  np.linspace(0.001, np.pi/2, 1000)
    ratios =  np.linspace(0.5, 5, 1000)
    T_alpha, T_beta, r, sample = 0.5, 0.5/5, 1.0, 0.001
    T_betas = np.linspace(0.01, 1.0, 100)
    if args.optimal_alpha:
        fig, ax = plot_optimal_alpha(T_alpha, T_beta, r, sample)
        filename = "optimal_alpha.png"
    elif args.optimal_trajectory:
        ratio = np.array([0.8])
        fig, efficiency, optimal_ratio, optimal_alpha = plot_optimal_trajectory(angles, ratio, r=r, motor_rate=motor_rate)
        filename = "optimal_trajectory.png"
        print(f"Ratio: {optimal_ratio[0]:.4g}, Optimal Alpha: {optimal_alpha[0]:.4g}, Maximum Efficiency: {efficiency[0]:.4g}")
    else:
        fig, axes = plot_optimal_alpha_vs_ratio(angles, ratios, r=r, motor_rate=motor_rate)
        filename = "optimal_alpha_vs_time_ratio.png"
    output = Path(__file__).resolve().parent / "output" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"Saved plot: {output}")
    if fig.canvas.required_interactive_framework is not None:
        plt.show()
    plt.close(fig)
