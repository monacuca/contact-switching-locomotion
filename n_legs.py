import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import Literal
from scipy.integrate import quad_vec
import locomotion_helpers as lh


@dataclass(frozen=True)
class Subgait:
    name_A1: str
    name_A2: str
    direction: Literal["+", "-"]
    start: float
    sweep: float

    def __post_init__(self):
        if self.direction not in ("+", "-"):
            raise ValueError("Subgait direction must be '+' or '-'.")
        if not np.isfinite(self.start) or not np.isfinite(self.sweep):
            raise ValueError("Subgait start and sweep must be finite.")

    @property
    def coefficient(self):
        return 1 if self.direction == "+" else -1

    @property
    def bounds(self):
        return self.start * np.pi, (self.sweep) * np.pi

    def __str__(self):
        return (f"({self.name_A1}, {self.name_A2}) "
                f"[direction={self.direction}, start={self.start:g}π, "
                f"sweep={self.sweep:+g}π]")


def A(r, shift):
    def A_alpha(alpha):
        return lh._matrix([[-r * np.sin(alpha + shift)], [r * np.cos(alpha + shift)]])
    return A_alpha

def z(alpha_n, alpha_p, r, A1, A2):
    """Integrate a subgait between its ordered angle endpoints in radians."""
    # A(r, shift) already binds r; each returned connection takes only alpha.
    integral_A1, error1 = quad_vec(A1, alpha_n, alpha_p)
    integral_A2, error2 = quad_vec(A2, alpha_n, alpha_p)
    return -(integral_A1 - integral_A2)

def apply_displacement_to_pose(g, alpha_n, alpha_p, r, A1, A2, coefficient=1):
    """Apply a signed cycle displacement in the body's current frame."""
    dis = coefficient * z(alpha_n, alpha_p, r, A1, A2)
    displacement_matrix = lh.se2_matrix(dis[0, 0], dis[1, 0], 0)
    return g @ displacement_matrix

def plot_displacement(subgaits, connections, r):
    """Plot an ordered sequence of named Subgait objects."""
    for subgait in subgaits:
        for name in (subgait.name_A1, subgait.name_A2):
            if name not in connections:
                raise ValueError(f"Unknown connection: {name}")
    print("Subgait sequence: " + " -> ".join(str(subgait) for subgait in subgaits))
    g = lh.se2_matrix(0, 0, 0)
    positions = [g]
    for subgait in subgaits:
        alpha_n, alpha_p = subgait.bounds
        A1 = connections[subgait.name_A1]
        A2 = connections[subgait.name_A2]
        g = apply_displacement_to_pose(g, alpha_n, alpha_p, r, A1, A2,
                                       coefficient=subgait.coefficient)
        positions.append(g)

    fig, ax = plt.subplots()
    for i in range(len(positions)-1):
        x = [positions[i][0, 2], positions[i+1][0, 2]]
        y = [positions[i][1, 2], positions[i+1][1, 2]]
        ax.plot(x, y, marker='o')
    ax.set_aspect('equal')
    ax.set_xlabel('X position')
    ax.set_ylabel('Y position')
    ax.set_title('Trajectory of Subgaits')
    plt.grid()
    output = Path(__file__).resolve().parent / "output" / "n_legs_trajectory.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"Saved plot: {output}")
    if fig.canvas.required_interactive_framework is not None:
        plt.show()
    else:
        print("No desktop GUI backend available; open the saved PNG to view the plot.")
    plt.close(fig)

if __name__ == "__main__":
    r=1.0
    n_legs = 3
    phase_shift = 2*np.pi/n_legs
    connections = {f"A{i + 1}": A(r, phase_shift*i) for i in range(n_legs)}

    # Subgait(name_A1, name_A2, direction, start, sweep).
    # Start and signed sweep are multiples of pi. Direction is an independent
    # coefficient: +phi12(-pi/4, pi/4) - phi23(pi/4, pi/2) + phi31(-pi/2, -pi/4).
    # Entries can be reordered, repeated, added, or removed independently.
    # alphas_n=[-np.pi/4, np.pi/2, -np.pi/4]
    # alphas_p=[np.pi/4, np.pi/4, -np.pi/2]
    subgaits = [
        Subgait("A1", "A2", "+", -1/4, 1/4),
        Subgait("A2", "A3", "-", 1/4, 1/2),
        Subgait("A3", "A1", "-", -1/2,-1/4),
    ]
    plot_displacement(subgaits, connections, r)
