from dataclasses import dataclass, replace

import numpy as np

import n_legs as gait


def leg_index(name):
    return int(name[1:]) - 1


def sample_angles(start, end):
    # Limit rendering density, never the integration bounds passed to n_legs.
    count = max(32, int(min(2000, abs(end - start) * 24 / np.pi)) + 1)
    return np.linspace(start, end, count)


@dataclass
class Configuration:
    body: np.ndarray
    feet: np.ndarray
    pivot: np.ndarray | None = None
    preview: np.ndarray | None = None


class GaitKinematics:
    def __init__(self, radius=1.0, num_legs=3):
        self.repetitions = 1
        self.subgaits = []
        self.initial_angle = 0.0
        self._reset_draft()
        self.configure(radius, num_legs)
        self.rebuild()

    def configure(self, radius, num_legs, initial_angle=None):
        self.radius, self.num_legs = radius, num_legs
        if initial_angle is not None:
            self.initial_angle = initial_angle
        self.phases = np.arange(num_legs)*2*np.pi/num_legs
        self.connections = {f'A{i+1}': gait.A(radius, phase)
                            for i, phase in enumerate(self.phases)}

    @property
    def current_bounds(self):
        if self._draft is not None:
            return self._draft.bounds
        end = self.angle+self.sweep
        return (self.angle, end) if self.direction == '+' else (end, self.angle)

    @property
    def draft_angle(self):
        if self._draft is not None:
            return self._draft.bounds[0 if self.direction == '+' else 1]
        return self.angle

    def arc(self, position, leg, start, end):
        return self._arc(position, leg, sample_angles(start, end))

    def _arc(self, position, leg, angles):
        phase = self.phases[leg]
        return position+self.radius*np.column_stack((
            np.cos(angles[0]+phase)-np.cos(angles+phase),
            np.sin(angles[0]+phase)-np.sin(angles+phase)))

    def rebuild(self):
        # Apply complete two-connection subgaits using n_legs' displacement.

        # The arcs sample the outward and return sweeps for playback. Each pair
        # returns to its starting alpha; the next repeat uses the same bounds.
        # Keep the editing pose at the first repetition's endpoint.

        pose, angle = np.eye(3), self.initial_angle
        initial_contact = leg_index(self.subgaits[0].name_A1) if self.subgaits else 0
        points = [np.zeros((1, 2))]
        angles = [[angle]]
        contacts = [[initial_contact]]

        def append_motion(position, leg, start, end):
            """Append one sweep, or an in-place angle reset (leg = -1)."""
            theta = sample_angles(start, end)
            path = (self._arc(position, leg, theta) if leg >= 0
                    else np.repeat(position[None, :], len(theta), axis=0))
            points.append(path[1:])
            angles.append(theta[1:])
            contacts.append(np.full(len(theta)-1, leg))
            return path[-1]

        for cycle in range(self.repetitions):
            for subgait in self.subgaits:
                alpha_n, alpha_p = subgait.bounds
                start, end = ((alpha_n, alpha_p) if subgait.direction == '+'
                              else (alpha_p, alpha_n))
                first_leg = leg_index(subgait.name_A1)
                second_leg = leg_index(subgait.name_A2)
                if not np.isclose(angle, start, rtol=0, atol=1e-12):
                    # Independent loops may use different parameter ranges.
                    # Animate the angle reset in place: n_legs defines no
                    # displacement or planted contact between these loops.
                    append_motion(pose[:2, 2], -1, angle, start)
                outward_end = append_motion(pose[:2, 2], first_leg, start, end)
                append_motion(outward_end, second_leg, end, start)
                pose = gait.apply_displacement_to_pose(
                    pose, alpha_n, alpha_p, self.radius,
                    self.connections[subgait.name_A1], self.connections[subgait.name_A2],
                    coefficient=subgait.coefficient)
                points[-1][-1] = pose[:2, 2]
                angle = start
            if cycle == 0:
                self.pose, self.angle = pose.copy(), angle
        self.trajectory = np.vstack(points)
        self.playback_angles = np.concatenate(angles)
        self.playback_contacts = np.concatenate(contacts)
        self.trajectory_end = pose[:2, 2].copy()

    def next_frame(self, index, speed):
        # Advance a playback tick, always showing the endpoint before stopping.
        last = len(self.trajectory) - 1
        return last + 1 if int(index) == last else min(index + speed, last)

    def _reset_draft(self, contact=None):
        self.contact = contact
        self.sweep = 0.0
        self.direction = '+'
        self._draft = None

    def clear(self):
        self.subgaits.clear()
        self._reset_draft()
        self.rebuild()

    def undo(self):
        removed = self.subgaits.pop() if self.subgaits else None
        self._reset_draft(leg_index(removed.name_A1) if removed else None)
        self.rebuild()
        return removed

    def set_initial_angle(self, angle):
        if self.subgaits or not np.isfinite(angle):
            raise ValueError('Set a finite starting angle before recording subgaits.')
        self.initial_angle = angle
        self.rebuild()

    def update_subgait(self, index, **changes):
        # Replace a stored Subgait, using its native fields (multiples of pi).
        if not 0 <= index < len(self.subgaits):
            raise ValueError('Select an existing subgait.')
        updated = replace(self.subgaits[index], **changes)
        self._validate_subgait(updated)
        self.subgaits[index] = updated
        self.rebuild()

    def delete_subgait(self, index):
        # Remove a stored pair and rebuild all subsequent displacements.
        if not 0 <= index < len(self.subgaits):
            raise ValueError('Select an existing subgait.')
        self.subgaits.pop(index)
        self._reset_draft(leg_index(self.subgaits[-1].name_A2) if self.subgaits else 0)
        self.rebuild()

    def _validate_subgait(self, subgait):
        if any(name not in self.connections for name in (subgait.name_A1, subgait.name_A2)):
            raise ValueError('Choose existing leg connections.')
        if not np.all(np.isfinite(subgait.bounds)):
            raise ValueError('Use finite integration endpoints.')

    def draft_subgait(self, return_leg):
        # Represent the current drag preview as the same type as saved rows.
        if self._draft is not None:
            return replace(self._draft, name_A2=f'A{return_leg+1}')
        alpha_n, alpha_p = self.current_bounds
        leg = self.contact if self.contact is not None else 0
        return gait.Subgait(f'A{leg+1}', f'A{return_leg+1}', self.direction,
                            alpha_n/np.pi, alpha_p/np.pi)

    def set_draft(self, **fields):
        subgait = gait.Subgait(**fields)
        self._validate_subgait(subgait)
        alpha_n, alpha_p = subgait.bounds
        self.contact = leg_index(subgait.name_A1)
        self.direction = subgait.direction
        self.sweep = subgait.coefficient*(alpha_p-alpha_n)
        self._draft = subgait
        return subgait

    def add_subgait(self, **fields):
        # Append a validated pair directly, without requiring a mouse drag.
        subgait = gait.Subgait(**fields)
        self._validate_subgait(subgait)
        self.subgaits.append(subgait)
        self._reset_draft(leg_index(subgait.name_A2))
        self.rebuild()
        return subgait

    def choose_leg(self, leg):
        recorded = self.contact is not None and abs(self.sweep) >= 1e-8
        if recorded:
            subgait = self.draft_subgait(leg)
            self._validate_subgait(subgait)
            self.subgaits.append(subgait)
            self.rebuild()
        self._reset_draft(leg)
        return recorded

    def begin_drag(self, point):
        self.drag_pivot = self.configuration().pivot
        vector = np.asarray(point)-self.drag_pivot
        self.last_angle = np.arctan2(vector[1], vector[0])

    def drag_to(self, point):
        vector = np.asarray(point)-self.drag_pivot
        if np.linalg.norm(vector) < self.radius*1e-6:
            return False
        angle = np.arctan2(vector[1], vector[0])
        delta = np.arctan2(np.sin(angle-self.last_angle), np.cos(angle-self.last_angle))
        start = self.draft_angle
        self.sweep += delta
        end = start+self.sweep
        alpha_n, alpha_p = (start, end) if self.direction == '+' else (end, start)
        leg = f'A{self.contact+1}'
        self._draft = gait.Subgait(leg, leg, self.direction, alpha_n/np.pi, alpha_p/np.pi)
        self.last_angle = angle
        return True

    def configuration(self, frame=None, include_draft=True):
        # Calculate geometry for the pending motion or a recorded frame.
        pivot, preview = None, None
        if frame is not None:
            body = self.trajectory[frame].copy()
            display_angle = self.playback_angles[frame]
            contact = self.playback_contacts[frame]
            if contact >= 0:
                phase = self.phases[contact]+display_angle
                pivot = body+self.radius*np.array([np.cos(phase), np.sin(phase)])
        else:
            body = self.pose[:2, 2].copy()
            display_angle = self.draft_angle+self.sweep if include_draft else self.angle
            if include_draft and self.contact is not None:
                phase = self.phases[self.contact]+self.draft_angle
                pivot = body+self.radius*np.array([np.cos(phase), np.sin(phase)])
                preview = self.arc(body, self.contact, self.draft_angle, display_angle)
                body = preview[-1]
        angles = self.phases+display_angle
        feet = body+self.radius*np.column_stack((np.cos(angles), np.sin(angles)))
        return Configuration(body, feet, pivot, preview)
