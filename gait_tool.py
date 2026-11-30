from fractions import Fraction
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
from scipy.integrate import quad_vec

import n_legs as gait
import locomotion_helpers as lh


def angle_label(angle):
    value = angle/np.pi
    fraction = Fraction(float(value)).limit_denominator(24)
    if abs(value-float(fraction)) < 1e-3:
        return '0' if fraction == 0 else f'{fraction}π'
    return f'{value:.3f}π'


class GaitTool:
    def __init__(self):
        self.fig = plt.figure(figsize=(12, 8))
        self.fig.canvas.manager.set_window_title('Gait tool')
        self.ax = self.fig.add_axes([.06, .12, .67, .72])
        self.side = self.fig.add_axes([.76, .43, .23, .39])
        self.side.axis('off')
        self.status = self.fig.text(.07, .045, 'Choose r and number of legs, then press Start.', fontsize=10)
        self.radius_box = TextBox(self.fig.add_axes([.10, .90, .10, .05]), 'r ', initial='1')
        self.legs_box = TextBox(self.fig.add_axes([.35, .90, .10, .05]), 'Number of legs ', initial='3')
        self.start_button = Button(self.fig.add_axes([.51, .90, .12, .05]), 'Start')
        self.fig.text(.76, .405, 'Current motion · ×π · Enter applies', fontsize=9)
        self.alpha_plus_box = TextBox(self.fig.add_axes([.86, .35, .12, .045]), 'α+ ', initial='0')
        self.alpha_minus_box = TextBox(self.fig.add_axes([.86, .29, .12, .045]), 'α− ', initial='0')
        self.direction_button = Button(self.fig.add_axes([.76, .23, .22, .045]), '+ clockwise')
        self.repeat_box = TextBox(self.fig.add_axes([.86, .17, .10, .045]), 'Repeats ', initial='1')
        self.undo_button = Button(self.fig.add_axes([.76, .105, .10, .045]), 'Undo')
        self.clear_button = Button(self.fig.add_axes([.88, .105, .10, .045]), 'Clear')
        self.animate_button = Button(self.fig.add_axes([.76, .05, .22, .045]), 'Animate')
        self.start_button.on_clicked(self.start)
        self.undo_button.on_clicked(self.undo)
        self.clear_button.on_clicked(self.clear)
        self.animate_button.on_clicked(self.animate)
        self.repeat_box.on_submit(self.change_repetitions)
        self.alpha_plus_box.on_submit(lambda text: self.change_bound(text, upper=True))
        self.alpha_minus_box.on_submit(lambda text: self.change_bound(text, upper=False))
        self.direction_button.on_clicked(self.change_direction)
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('scroll_event', self.scroll_subgaits)
        self.fig.canvas.mpl_connect('close_event', lambda event: self.stop_animation(redraw=False))
        self.animation_timer = None
        self.animation_index = 0
        self.ready = False
        self.dragging = False
        self.repetitions = 1
        self.radius, self.num_legs = 1.0, 3
        self.subgaits = []
        self.side_offset = 0
        self.pose = np.eye(3)
        self.angle = 0.0
        self.contact = None
        self.sweep = 0.0
        self.direction = '+'
        self.bound_text = {}
        self.trajectory = np.zeros((1, 2))
        self.trajectory_end = np.zeros(2)
        self.body = np.zeros(2)
        self.feet = np.empty((0, 2))
        self.ax.set_aspect('equal')
        self.ax.set(xlim=(-2, 2), ylim=(-2, 2), xlabel='x', ylabel='y')
        self.sync_angle_controls()
        self.fig.canvas.draw_idle()

    def start(self, event=None):
        try:
            radius = float(self.radius_box.text)
            legs = int(self.legs_box.text)
            if not np.isfinite(radius) or radius <= 0 or legs < 1:
                raise ValueError
        except ValueError:
            self.status.set_text('r must be positive; number of legs must be a positive integer.')
            self.fig.canvas.draw_idle()
            return
        self.radius, self.num_legs = radius, legs
        self.phases = np.arange(legs)*2*np.pi/legs
        self.connections = {f'A{i+1}': gait.A(radius, phase) for i, phase in enumerate(self.phases)}
        self.ready = True
        self.clear()

    def arc(self, position, leg, start, end):
        theta = np.linspace(start, end, max(32, int(abs(end-start)*24/np.pi)+1))
        phase = self.phases[leg]
        return position+self.radius*np.column_stack((
            np.cos(start+phase)-np.cos(theta+phase),
            np.sin(start+phase)-np.sin(theta+phase)))

    def fit_view(self, points):
        """Keep a roomy 2D grid, including when the legs lie on one line."""
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower+upper)/2
        span = np.maximum(upper-lower+2.6*self.radius, 4*self.radius)
        # Match the plot's available space while keeping equal x/y scales.
        plot_size = self.ax.get_position(original=True).size*self.fig.get_size_inches()
        span = max(span/plot_size)*plot_size
        self.ax.set(xlim=(center[0]-span[0]/2, center[0]+span[0]/2),
                    ylim=(center[1]-span[1]/2, center[1]+span[1]/2))

    def rebuild(self):
        """Integrate only the drawn contact arcs, carrying angle across repeats.

        n_legs.z describes a complete out-and-back pair. Contact selection here
        is a handoff, so integrate its existing A_i connection without a return.
        """
        pose, angle = np.eye(3), 0.0
        points = [np.zeros((1, 2))]
        angles = [np.zeros(1)]
        initial_contact = int(self.subgaits[0].name_A1[1:])-1 if self.subgaits else 0
        contacts = [np.array([initial_contact])]
        for cycle in range(self.repetitions):
            for subgait in self.subgaits:
                upper, lower = subgait.bounds
                next_angle = angle+subgait.coefficient*(lower-upper)
                leg = int(subgait.name_A1[1:])-1
                arc = self.arc(pose[:2, 2], leg, angle, next_angle)
                integral, _ = quad_vec(self.connections[subgait.name_A1],
                                       max(angle, next_angle), min(angle, next_angle))
                displacement = -subgait.coefficient*integral
                pose = pose @ lh.se2_matrix(displacement[0, 0], displacement[1, 0], 0)
                arc[-1] = pose[:2, 2]
                points.append(arc[1:])
                angles.append(np.linspace(angle, next_angle, len(arc))[1:])
                contacts.append(np.full(len(arc)-1, leg))
                angle = next_angle
            if cycle == 0:
                self.pose, self.angle = pose.copy(), angle
        self.trajectory = np.vstack(points)
        self.playback_angles = np.concatenate(angles)
        self.playback_contacts = np.concatenate(contacts)
        self.trajectory_end = pose[:2, 2].copy()

    def clear(self, event=None):
        if not self.ready:
            return
        self.stop_animation(redraw=False)
        self.subgaits.clear()
        self.side_offset = 0
        self.contact = None
        self.sweep = 0.0
        self.direction = '+'
        self.dragging = False
        self.rebuild()
        self.status.set_text('Click a leg, then drag the dark body around that contact.')
        self.draw(fit=True)

    def undo(self, event=None):
        if not self.ready:
            return
        self.stop_animation(redraw=False)
        removed = self.subgaits.pop() if self.subgaits else None
        self.contact = int(removed.name_A1[1:])-1 if removed else None
        self.sweep = 0.0
        self.direction = '+'
        self.dragging = False
        self.rebuild()
        self.status.set_text('Last subgait removed.' if removed else 'Selection cleared.')
        self.draw()

    def change_repetitions(self, text):
        try:
            count = int(text)
            if not 1 <= count <= 200:
                raise ValueError
        except ValueError:
            self.status.set_text('Repetitions must be an integer from 1 to 200.')
            self.repeat_box.eventson = False
            self.repeat_box.set_val(str(self.repetitions))
            self.repeat_box.eventson = True
            self.fig.canvas.draw_idle()
            return
        self.stop_animation(redraw=False)
        self.repetitions = count
        if self.ready:
            self.rebuild()
            self.draw(fit=True)

    def sync_angle_controls(self):
        enabled = self.contact is not None and self.animation_timer is None
        for upper, box in ((True, self.alpha_plus_box), (False, self.alpha_minus_box)):
            value = (max if upper else min)(self.angle, self.angle+self.sweep)
            self.bound_text[upper] = f'{value/np.pi:.10g}'
            box.eventson = False
            box.set_val(self.bound_text[upper])
            box.eventson = True
            is_start = upper == (self.direction == '+')
            box.set_active(enabled and not is_start)
            box.label.set_text(('α+' if upper else 'α−')+(' (start) ' if is_start else ' '))
            box.color = '0.9' if is_start else '0.95'
            box.ax.set_facecolor(box.color)
        self.direction_button.label.set_text('+ clockwise' if self.direction == '+' else '− counterclockwise')
        self.direction_button.set_active(enabled)

    def change_bound(self, text, upper):
        box = self.alpha_plus_box if upper else self.alpha_minus_box
        # Ignore unchanged submissions so a displayed decimal never rounds a drag.
        if not box.active or text.strip() == self.bound_text[upper]:
            self.sync_angle_controls()
            return
        try:
            end = float(Fraction(text.strip()))*np.pi
            sweep = end-self.angle
            if (not np.isfinite(sweep) or abs(sweep) > 100*np.pi or
                    (upper and sweep < 0) or (not upper and sweep > 0)):
                raise ValueError
        except (ValueError, ZeroDivisionError, OverflowError):
            self.sync_angle_controls()
            self.status.set_text('Use a fraction or decimal; α+ ≥ α−. Maximum motion: 100π. Enter applies.')
            self.fig.canvas.draw_idle()
            return
        self.sweep = sweep
        self.dragging = False
        self.status.set_text('Angle updated. Click the next leg to save the motion.')
        self.draw()

    def change_direction(self, event=None):
        if not self.direction_button.active:
            return
        self.direction = '-' if self.direction == '+' else '+'
        self.sweep = abs(self.sweep)*(1 if self.direction == '-' else -1)
        self.dragging = False
        self.status.set_text('Direction changed around the same planted leg. Enter applies to angle fields.')
        self.draw()

    def choose_leg(self, leg):
        if self.contact is not None and abs(self.sweep) >= 1e-8:
            end = self.angle+self.sweep
            self.subgaits.append(gait.Subgait(
                f'A{self.contact+1}', f'A{leg+1}', self.direction,
                max(self.angle, end)/np.pi, min(self.angle, end)/np.pi))
            self.side_offset = max(0, len(self.subgaits)-6)
            self.rebuild()
        self.contact = leg
        self.sweep = 0.0
        self.direction = '+'
        self.dragging = False
        self.status.set_text(f'A{leg+1} planted. Drag the body or edit the angle. The starting bound stays fixed.')
        self.draw()

    def animate(self, event=None):
        if self.animation_timer is not None:
            self.stop_animation()
            return
        if not self.subgaits:
            self.status.set_text('Record motion first: drag the body, then select the next leg.')
            self.fig.canvas.draw_idle()
            return
        self.dragging = False
        self.edit_limits = self.ax.get_xlim(), self.ax.get_ylim()
        self.fit_view(self.trajectory)
        self.animation_timer = self.fig.canvas.new_timer(interval=40)
        self.animation_timer.add_callback(self.play_frame)
        self.animation_index = 0
        self.animate_button.label.set_text('Stop')
        self.repeat_box.set_active(False)
        self.sync_angle_controls()
        self.status.set_text('Animating recorded motion. Click Stop to return to editing.')
        self.play_frame()
        self.animation_timer.start()

    def play_frame(self):
        if self.animation_timer is None:
            return False
        if self.animation_index >= len(self.trajectory):
            self.stop_animation(message='Animation finished. Continue editing.')
            return False
        self.draw(frame=self.animation_index)
        self.animation_index += 1
        return True

    def stop_animation(self, redraw=True, message='Animation stopped. Continue editing.'):
        if self.animation_timer is None:
            return
        self.animation_timer.stop()
        self.animation_timer = None
        self.animate_button.label.set_text('Animate')
        self.repeat_box.set_active(True)
        self.ax.set_xlim(self.edit_limits[0])
        self.ax.set_ylim(self.edit_limits[1])
        if redraw:
            self.status.set_text(message)
            self.draw()

    def on_press(self, event):
        if (not self.ready or self.animation_timer is not None or
                event.inaxes is not self.ax or event.button != 1):
            return
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            return
        point = np.array([event.x, event.y])
        foot_distances = np.linalg.norm(self.ax.transData.transform(self.feet)-point, axis=1)
        body_distance = np.linalg.norm(self.ax.transData.transform(self.body)-point)
        leg = int(np.argmin(foot_distances))
        if foot_distances[leg] <= 14 and foot_distances[leg] < body_distance:
            self.choose_leg(leg)
        elif self.contact is not None and body_distance <= 14:
            self.dragging = True
            vector = np.array([event.xdata, event.ydata])-self.pivot
            self.last_angle = np.arctan2(vector[1], vector[0])

    def on_motion(self, event):
        if not self.dragging:
            return
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            self.dragging = False
            return
        point = (np.array([event.xdata, event.ydata]) if event.inaxes is self.ax
                 else self.ax.transData.inverted().transform([event.x, event.y]))
        vector = point-self.pivot
        if np.linalg.norm(vector) < self.radius*1e-6:
            return
        angle = np.arctan2(vector[1], vector[0])
        delta = np.arctan2(np.sin(angle-self.last_angle), np.cos(angle-self.last_angle))
        self.sweep += delta
        if abs(self.sweep) >= 1e-8:
            self.direction = '+' if self.sweep < 0 else '-'
        self.last_angle = angle
        direction = 'Clockwise (+)' if self.sweep < 0 else 'Counterclockwise (−)'
        self.status.set_text(f'{direction}, end {angle_label(self.angle+self.sweep)}. Release, then click the next leg.')
        self.draw()

    def on_release(self, event):
        if self.dragging:
            self.dragging = False
            self.draw()

    def draw(self, fit=False, frame=None):
        limits = self.ax.get_xlim(), self.ax.get_ylim()
        self.ax.clear()
        self.ax.set(aspect='equal', xlabel='x', ylabel='y')
        self.ax.grid(True, alpha=.2)
        self.ax.plot(*self.trajectory.T, color='0.6', linewidth=1)
        if frame is not None:
            self.body = self.trajectory[frame].copy()
            display_angle = self.playback_angles[frame]
            phase = self.phases[self.playback_contacts[frame]]+display_angle
            self.pivot = self.body+self.radius*np.array([np.cos(phase), np.sin(phase)])
            self.ax.plot(*self.pivot, 'o', color='tab:red', markersize=9)
        else:
            self.body = self.pose[:2, 2].copy()
            display_angle = self.angle+self.sweep
            if self.contact is not None:
                phase = self.phases[self.contact]+self.angle
                self.pivot = self.body+self.radius*np.array([np.cos(phase), np.sin(phase)])
                preview = self.arc(self.body, self.contact, self.angle, display_angle)
                self.ax.plot(*preview.T, '--', color='tab:red', linewidth=1.5)
                self.body = preview[-1]
                self.ax.plot(*self.pivot, 'o', color='tab:red', markersize=9)
        angles = self.phases+display_angle
        self.feet = self.body+self.radius*np.column_stack((np.cos(angles), np.sin(angles)))
        for i, foot in enumerate(self.feet):
            color = plt.get_cmap('tab10')(i % 10)
            self.ax.plot([self.body[0], foot[0]], [self.body[1], foot[1]], color=color)
            self.ax.plot(*foot, 'o', color=color, markersize=7)
            self.ax.annotate(f'A{i+1}', foot, xytext=(7, 7), textcoords='offset points')
        self.ax.plot(*self.body, 'o', color='#172b42', markersize=11)
        if frame is not None or self.dragging or not fit:
            if frame is None and not self.dragging:
                limits = list(limits)
                for axis in range(2):
                    lower, upper = limits[axis]
                    width = upper-lower
                    if (self.feet[:, axis].min() < lower+.05*width or
                            self.feet[:, axis].max() > upper-.05*width):
                        limits[axis] = (self.body[axis]-width/2, self.body[axis]+width/2)
            self.ax.set_xlim(limits[0])
            self.ax.set_ylim(limits[1])
        else:
            self.fit_view(self.ax.dataLim.get_points())
        self.draw_subgaits()
        self.ax.set_title(f'{self.repetitions} repetition(s) · end ({self.trajectory_end[0]:.3f}, {self.trajectory_end[1]:.3f})')
        if frame is None:
            self.sync_angle_controls()
        self.fig.canvas.draw_idle()

    def draw_subgaits(self):
        self.side_offset = min(self.side_offset, max(0, len(self.subgaits)-6))
        lines = ['Subgaits · α+ ≥ α−', '+ clockwise · − counterclockwise', '']
        if len(self.subgaits) > 6:
            lines.append(f'{self.side_offset+1}–{self.side_offset+6} of {len(self.subgaits)} · scroll')
        for i in range(self.side_offset, min(self.side_offset+6, len(self.subgaits))):
            subgait = self.subgaits[i]
            upper, lower = subgait.bounds
            lines.extend((f'{i+1}. {subgait.name_A1} → {subgait.name_A2}   direction {subgait.direction}',
                          f'   α+={angle_label(upper)}   α−={angle_label(lower)}'))
        self.side.clear()
        self.side.axis('off')
        self.side.text(0, 1, '\n'.join(lines), va='top', fontsize=9, linespacing=1.45)

    def scroll_subgaits(self, event):
        if event.inaxes is not self.side:
            return
        self.side_offset = int(np.clip(self.side_offset-event.step, 0, max(0, len(self.subgaits)-6)))
        self.draw_subgaits()
        self.fig.canvas.draw_idle()


def window_error(error):
    print('Cannot open the gait window. On Ubuntu, install Tk with:\n'
          '  sudo apt install python3-tk\n'
          'Then run .venv/bin/python gait_tool.py from a desktop session.\n'
          f'Details: {error}', file=sys.stderr)
    return 1


def main():
    try:
        import tkinter
    except ImportError as error:
        return window_error(error)
    try:
        import matplotlib
        matplotlib.use('TkAgg')
        app = GaitTool()
        plt.show()
        return 0
    except (ImportError, RuntimeError, tkinter.TclError) as error:
        return window_error(error)


if __name__ == '__main__':
    sys.exit(main())
