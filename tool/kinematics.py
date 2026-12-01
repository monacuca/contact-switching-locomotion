from dataclasses import dataclass, replace

import numpy as np

import n_legs as gait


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
        self.contact = None
        self.sweep = 0.0
        self.direction = '+'
        self._draft = None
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
        # Limit rendering density, never the bounds passed to n_legs.
        samples = max(32, int(min(2000, abs(end-start)*24/np.pi))+1)
        theta = np.linspace(start, end, samples)
        phase = self.phases[leg]
        return position+self.radius*np.column_stack((
            np.cos(start+phase)-np.cos(theta+phase),
            np.sin(start+phase)-np.sin(theta+phase)))

    def rebuild(self):
        """Apply complete two-connection subgaits using n_legs' displacement.

        The arcs sample the outward and return sweeps for playback. Each pair
        returns to its starting alpha; the next repeat uses the same bounds.
        Keep the editing pose at the first repetition's endpoint.
        """
        pose, angle = np.eye(3), self.initial_angle
        points = [np.zeros((1, 2))]
        angles = [np.array([angle])]
        initial_contact = int(self.subgaits[0].name_A1[1:])-1 if self.subgaits else 0
        contacts = [np.array([initial_contact])]
        first_cycle_poses = [pose.copy()]
        for cycle in range(self.repetitions):
            for subgait in self.subgaits:
                alpha_n, alpha_p = subgait.bounds
                start, end = ((alpha_n, alpha_p) if subgait.direction == '+'
                              else (alpha_p, alpha_n))
                first_leg = int(subgait.name_A1[1:])-1
                second_leg = int(subgait.name_A2[1:])-1
                if not np.isclose(angle, start, rtol=0, atol=1e-12):
                    # Independent loops may use different parameter ranges.
                    # Animate the angle reset in place: n_legs defines no
                    # displacement or planted contact between these loops.
                    samples = max(32, int(min(2000, abs(start-angle)*24/np.pi))+1)
                    points.append(np.repeat(pose[:2, 2][None, :], samples-1, axis=0))
                    angles.append(np.linspace(angle, start, samples)[1:])
                    contacts.append(np.full(samples-1, -1))
                outward = self.arc(pose[:2, 2], first_leg, start, end)
                returning = self.arc(outward[-1], second_leg, end, start)
                pose = gait.apply_displacement_to_pose(
                    pose, alpha_n, alpha_p, self.radius,
                    self.connections[subgait.name_A1], self.connections[subgait.name_A2],
                    coefficient=subgait.coefficient)
                returning[-1] = pose[:2, 2]
                for arc, leg, a, b in ((outward, first_leg, start, end),
                                       (returning, second_leg, end, start)):
                    points.append(arc[1:])
                    angles.append(np.linspace(a, b, len(arc))[1:])
                    contacts.append(np.full(len(arc)-1, leg))
                angle = start
                if cycle == 0:
                    first_cycle_poses.append(pose.copy())
            if cycle == 0:
                self.pose, self.angle = pose.copy(), angle
        self.trajectory = np.vstack(points)
        self.playback_angles = np.concatenate(angles)
        self.playback_contacts = np.concatenate(contacts)
        self.trajectory_end = pose[:2, 2].copy()
        self.subgait_poses = np.array(first_cycle_poses)

    def clear(self):
        self.subgaits.clear()
        self.contact = None
        self.sweep = 0.0
        self.direction = '+'
        self._draft = None
        self.rebuild()

    def undo(self):
        removed = self.subgaits.pop() if self.subgaits else None
        self.contact = int(removed.name_A1[1:])-1 if removed else None
        self.sweep = 0.0
        self.direction = '+'
        self._draft = None
        self.rebuild()
        return removed

    def set_bound(self, end, upper):
        """Edit either native integration endpoint without sorting it."""
        leg = self.contact if self.contact is not None else 0
        draft = self.draft_subgait(leg)
        field = 'start' if upper else 'sweep'
        self.set_draft(**vars(replace(draft, **{field: end/np.pi})))

    def set_initial_angle(self, angle):
        if self.subgaits or not np.isfinite(angle):
            raise ValueError('Set a finite starting angle before recording subgaits.')
        self.initial_angle = angle
        self.rebuild()

    def update_subgait(self, index, **changes):
        """Replace a stored Subgait, using its native fields (multiples of pi)."""
        if not 0 <= index < len(self.subgaits):
            raise ValueError('Select an existing subgait.')
        updated = replace(self.subgaits[index], **changes)
        self._validate_subgait(updated)
        self.subgaits[index] = updated
        self.rebuild()

    def delete_subgait(self, index):
        """Remove a stored pair and rebuild all subsequent displacements."""
        if not 0 <= index < len(self.subgaits):
            raise ValueError('Select an existing subgait.')
        self.subgaits.pop(index)
        self.contact = int(self.subgaits[-1].name_A2[1:])-1 if self.subgaits else 0
        self.sweep = 0.0
        self.direction = '+'
        self._draft = None
        self.rebuild()

    def _validate_subgait(self, subgait):
        if any(name not in self.connections for name in (subgait.name_A1, subgait.name_A2)):
            raise ValueError('Choose existing leg connections.')
        if not np.all(np.isfinite(subgait.bounds)):
            raise ValueError('Use finite integration endpoints.')

    def _draft_from_fields(self, **fields):
        subgait = gait.Subgait(**fields)
        self._validate_subgait(subgait)
        return subgait

    def draft_subgait(self, return_leg):
        """Represent the current drag preview as the same type as saved rows."""
        if self._draft is not None:
            return replace(self._draft, name_A2=f'A{return_leg+1}')
        alpha_n, alpha_p = self.current_bounds
        leg = self.contact if self.contact is not None else 0
        return gait.Subgait(f'A{leg+1}', f'A{return_leg+1}', self.direction,
                            alpha_n/np.pi, alpha_p/np.pi)

    def set_draft(self, **fields):
        subgait = self._draft_from_fields(**fields)
        alpha_n, alpha_p = subgait.bounds
        self.contact = int(subgait.name_A1[1:])-1
        self.direction = subgait.direction
        self.sweep = subgait.coefficient*(alpha_p-alpha_n)
        self._draft = subgait
        return subgait

    def add_subgait(self, **fields):
        """Append a validated pair directly, without requiring a mouse drag."""
        subgait = self._draft_from_fields(**fields)
        self.subgaits.append(subgait)
        self.contact = int(subgait.name_A2[1:])-1
        self.direction = '+'
        self.sweep = 0.0
        self._draft = None
        self.rebuild()
        return subgait

    def change_direction(self):
        draft = self.draft_subgait(self.contact if self.contact is not None else 0)
        self.set_draft(**vars(replace(draft, direction='-' if draft.direction == '+' else '+')))

    def choose_leg(self, leg):
        recorded = self.contact is not None and abs(self.sweep) >= 1e-8
        if recorded:
            upper, lower = self.current_bounds
            subgait = gait.Subgait(
                f'A{self.contact+1}', f'A{leg+1}', self.direction,
                upper/np.pi, lower/np.pi)
            self._validate_subgait(subgait)
            self.subgaits.append(subgait)
            self.rebuild()
        self.contact = leg
        self.sweep = 0.0
        self.direction = '+'
        self._draft = None
        return recorded

    def finish_gait(self):
        """Save the active motion and hand contact back to the first leg.

        Repetition and playback must include the last preview even when the
        user has not selected another leg to record it yet.
        """
        if self.contact is None or abs(self.sweep) < 1e-8:
            return False
        first_leg = int(self.subgaits[0].name_A1[1:])-1 if self.subgaits else self.contact
        return self.choose_leg(first_leg)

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
        """Calculate geometry for the pending motion or a recorded frame."""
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
