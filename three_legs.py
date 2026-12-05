import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad_vec
import locomotion_helpers as lh

def A1(alpha, r):
    return lh._matrix([[-r * np.sin(alpha)], [r * np.cos(alpha)]])

def A2(alpha, r):
    return lh._matrix([[-r * np.sin(alpha+(2*np.pi/3))], [r * np.cos(alpha+(2*np.pi/3))]])

def A3(alpha, r):
    return lh._matrix([[-r * np.sin(alpha+(4*np.pi/3))], [r * np.cos(alpha+(4*np.pi/3))]])

def z(alpha_n, alpha_p, r, A1, A2):
    integral_A1, error1 = quad_vec(A1, alpha_n, alpha_p, args=(r,))
    integral_A2, error2 = quad_vec(A2, alpha_n, alpha_p, args=(r,))
    return -(integral_A1 - integral_A2)

def apply_displacement_to_pose(g, alpha_n, alpha_p, r, A1, A2):
    """Apply one cycle's displacement in the body's current frame."""
    dis = z(alpha_n, alpha_p, r, A1, A2)
    displacement_matrix = lh.se2_matrix(dis[0, 0], dis[1, 0], 0)
    return g @ displacement_matrix

def plot_displacement(alphas_n, alphas_p, r, subgaits):
    """Plot the displacement of a series of subgaits."""
    g = lh.se2_matrix(0, 0, 0)
    positions = [g]
    for alpha_n, alpha_p, A1, A2 in zip(alphas_n, alphas_p, subgaits[::2], subgaits[1::2]):
        g = apply_displacement_to_pose(g, alpha_n, alpha_p, r, A1, A2)
        positions.append(g)

    fig, ax = plt.subplots()
    colors = ('orange', 'red', 'blue')
    for i in range(len(positions)-1):
        x = [positions[i][0, 2], positions[i+1][0, 2]]
        y = [positions[i][1, 2], positions[i+1][1, 2]]
        ax.plot(x, y, marker='o', color=colors[i % len(colors)])
    ax.set_aspect('equal')
    ax.set_xlabel('X position')
    ax.set_ylabel('Y position')
    ax.set_title('Trajectory of Subgaits')
    plt.grid()
    plt.show()

if __name__ == "__main__":
    r=1.0
    #NOTE: results match if sign is flipped on last subgait (31)
    alphas_n=[-np.pi/4, np.pi/2, -np.pi/4]
    alphas_p=[np.pi/4, np.pi/4, -np.pi/2]
    subgaits=[A1, A2, A2, A3, A3, A1]
    plot_displacement(alphas_n, alphas_p, r, subgaits)
