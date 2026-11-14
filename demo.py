"""Run the source exercise numerically, or use --symbolic for exact results."""

import argparse

import numpy as np

from locomotion_helpers import (
    adjoint, exp, forward_kinematics, integrate_twist, inverse, lie_bracket,
    lifted_adjoint, little_adjoint, pose_velocity, relative_transform,
    se2_matrix, se2_pose, se2_velocity, transform_point,
)


def source_setup(symbolic=False):
    """Original poses and body velocities, with explicit frame names."""
    if symbolic:
        from locomotion_helpers import _sp
        sp = _sp()
        pi, half, offset = sp.pi, sp.Rational(1, 2), sp.Rational(3, 8)
    else:
        pi, half, offset = np.pi, 0.5, 0.375
    g_world_r = se2_matrix(1, 1, pi / 4)
    g_r_b = se2_matrix(half, -offset, 0)
    g_b_s = se2_matrix(3, -2, -pi / 2)
    g_world_s = forward_kinematics(g_world_r, g_r_b, g_b_s)
    return (g_world_r, g_world_s,
            se2_velocity(1, 0, 2, symbolic=symbolic),
            se2_velocity(1, 0, -pi / 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbolic", action="store_true", help="Use optional SymPy.")
    args = parser.parse_args()
    if args.symbolic:
        from locomotion_helpers import _sp
        try:
            sp = _sp()
        except ImportError as error:
            parser.error(str(error))
        pi = sp.pi
    else:
        pi = np.pi
        np.set_printoptions(precision=6, suppress=True)

    def show(label, value):
        print(f"\n{label}")
        if args.symbolic:
            sp.pprint(sp.simplify(value))
        else:
            print(value)

    g_r, g_s, xi_r, xi_s = source_setup(args.symbolic)
    show("Robot S pose from the original transform chain (x,y,theta):", se2_pose(g_s))
    show("Robot R pose after 1 second:", se2_pose(integrate_twist(g_r, xi_r)))
    show("Robot S pose after 1 second:", se2_pose(integrate_twist(g_s, xi_s)))
    h = se2_matrix(1, 0, pi / 6)
    show("Group adjoint: g_R @ h @ inverse(g_R):", adjoint(g_r, h))
    show("Lifted adjoint: velocity transformation Ad_g_R:", lifted_adjoint(g_r))
    xi_world = lifted_adjoint(g_r) @ xi_r
    show("Robot R spatial velocity = Ad_g_R @ xi_body:", xi_world)
    show("Recover body velocity = Ad_(g_R^-1) @ xi_world:",
         lifted_adjoint(inverse(g_r)) @ xi_world)
    show("Robot R origin's world pose rate (x_dot,y_dot,theta_dot):",
         pose_velocity(g_r, xi_r))
    show("Lie algebra operator ad_xi_R:", little_adjoint(xi_r))
    # Brackets require twists in one frame. Treat the source's two numerical
    # control vectors as generators in a shared abstract frame here.
    show("Bracket of the source control vectors [xi_R,xi_S]:", lie_bracket(xi_r, xi_s))
    show("S relative to R:", relative_transform(g_r, g_s))
    show("World position of R's local point (1,0):", transform_point(g_r, (1, 0)))

    step = pi / 4
    loop = forward_kinematics(exp(step, 0, 0), exp(0, 0, step),
                              exp(-step, 0, 0), exp(0, 0, -step))
    show("Four-step motion's final pose:", se2_pose(loop))
    show("[forward,rotation] (small-loop displacement / step^2):",
         lie_bracket(se2_velocity(1, 0, 0, symbolic=args.symbolic),
                     se2_velocity(0, 0, 1, symbolic=args.symbolic)))


if __name__ == "__main__":
    main()
