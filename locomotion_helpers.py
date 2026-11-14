"""NumPy helpers for SE(2), with twist columns ordered (vx, vy, omega)."""

import numpy as np


def _matrix(value):
    return np.asarray(value, dtype=float)


def _twist(value):
    vector = _matrix(value)
    if vector.shape in ((3,), (1, 3)):
        vector = vector.reshape(3, 1)
    if vector.shape != (3, 1):
        raise ValueError("A twist must contain (vx, vy, omega).")
    return vector


def _transform(value):
    matrix = _matrix(value)
    if matrix.shape != (3, 3):
        raise ValueError("An SE(2) transform must be a 3 x 3 matrix.")
    return matrix


def se2_matrix(x, y, theta):
    """Create [R(theta), (x,y); 0,1], with theta in radians."""
    c, s = np.cos(theta), np.sin(theta)
    return _matrix([[c, -s, x], [s, c, y], [0, 0, 1]])


def se2_pose(matrix):
    """Extract a column (x, y, theta), with theta on atan2's principal branch."""
    matrix = _transform(matrix)
    return _matrix([[matrix[0, 2]], [matrix[1, 2]],
                    [np.arctan2(matrix[1, 0], matrix[0, 0])]])


def se2_velocity(vx, vy, w):
    """Create a twist column in (vx, vy, omega) order."""
    return _matrix([[vx], [vy], [w]])


def hat(velocity):
    """Map a twist vector to its se(2) matrix."""
    velocity = _twist(velocity)
    vx, vy, w = (velocity[i, 0] for i in range(3))
    return _matrix([[0, -w, vx], [w, 0, vy], [0, 0, 0]])


def vee(matrix):
    """Extract a twist from a matrix assumed to be in se(2)."""
    matrix = _transform(matrix)
    return se2_velocity(matrix[0, 2], matrix[1, 2], matrix[1, 0])


def exp(vx, vy, w):
    """Return exp(hat(vx,vy,w)), including zero and near-zero rotation.

    Inputs are integrated twist components. For velocity over dt, use
    exp(dt*vx, dt*vy, dt*w), or integrate_twist(). Use sinc
    to handle zero rotation and avoid cancellation in (1-cos(w))/w.
    """
    # NumPy uses normalized sinc(x)=sin(pi*x)/(pi*x).
    a = np.sinc(w / np.pi)
    b = w * np.sinc(w / (2 * np.pi))**2 / 2
    c, s = np.cos(w), np.sin(w)
    return _matrix([[c, -s, a * vx - b * vy],
                    [s, c, b * vx + a * vy], [0, 0, 1]])


def inverse(g):
    """Invert an SE(2) transform using R inverse = R transpose."""
    g = _transform(g)
    result = np.eye(3)
    result[:2, :2] = g[:2, :2].T
    result[:2, 2:3] = -g[:2, :2].T @ g[:2, 2:3]
    return result


def adjoint(g, h):
    """Group adjoint (conjugation): h -> g*h*g^-1, with g,h in SE(2)."""
    g, h = _transform(g), _transform(h)
    return g @ h @ inverse(g)


def lifted_adjoint(g):
    """Return the velocity map Ad_g, satisfying hat(Ad_g*xi)=g*hat(xi)*g^-1.

    For a body pose g in world coordinates, xi_spatial = Ad_g @ xi_body.
    A spatial twist's linear part need not equal the world velocity of the
    body's origin; use pose_velocity() for the latter.
    """
    g = _transform(g)
    return _matrix([[g[0, 0], g[0, 1], g[1, 2]],
                    [g[1, 0], g[1, 1], -g[0, 2]],
                    [0, 0, 1]])


def little_adjoint(velocity):
    """Lie algebra operator ad_xi, satisfying ad_xi @ eta = [xi,eta]."""
    velocity = _twist(velocity)
    vx, vy, w = (velocity[i, 0] for i in range(3))
    return _matrix([[0, -w, vy], [w, 0, -vx], [0, 0, 0]])


def lie_bracket(g, h):
    """Bracket of two twists expressed in one frame, using the source's sign."""
    return little_adjoint(g) @ _twist(h)


def forward_kinematics(*transforms):
    """Compose g_world_A @ g_A_B @ ...; an empty chain is identity."""
    result = np.eye(3)
    for transform in transforms:
        result = result @ _transform(transform)
    return result


def relative_transform(g_world_a, g_world_b):
    """Return g_a_b, mapping coordinates in frame B into frame A."""
    return inverse(g_world_a) @ _transform(g_world_b)


def transform_point(g, point):
    """Transform a local 2D point into the parent frame, returning a column."""
    point = _matrix(point)
    if point.shape in ((2,), (1, 2)):
        point = point.reshape(2, 1)
    if point.shape != (2, 1):
        raise ValueError("A point must contain (x, y).")
    g = _transform(g)
    return g[:2, :2] @ point + g[:2, 2:3]


def pose_velocity(g, body_velocity):
    """Convert body twist to (x_dot,y_dot,theta_dot) of the body's origin."""
    g = _transform(g)
    conversion = np.eye(3)
    conversion[:2, :2] = g[:2, :2]
    return conversion @ _twist(body_velocity)


def integrate_twist(g, velocity, dt=1, *, frame="body"):
    """Advance under a constant twist: body g@exp(dt*xi), spatial exp(dt*xi)@g."""
    if frame not in ("body", "spatial"):
        raise ValueError("frame must be 'body' or 'spatial'.")
    g, velocity = _transform(g), _twist(velocity)
    increment = exp(*(velocity[i, 0] * dt for i in range(3)))
    return g @ increment if frame == "body" else increment @ g

