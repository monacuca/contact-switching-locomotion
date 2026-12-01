"""Matplotlib controls, rendering, and animation for the gait editor."""

from fractions import Fraction
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import FormatStrFormatter
from matplotlib.widgets import Button, Slider, TextBox

from .kinematics import GaitKinematics


def decimal(value):
    return f'{0 if abs(value) < .005 else value:.2f}'


def angle_label(angle):
    return f'{decimal(angle/np.pi)}π'


class GaitTool:
    def __init__(self):
        self.fig = plt.figure(figsize=(14, 9), facecolor='white')
        self.fig.canvas.manager.set_window_title('Gait tool')
        self._bound_changed_during_press = False
        self.dirty_fields = set()
        # Run before TextBox handlers, which may submit a field on focus loss.
        self.fig.canvas.mpl_connect('button_press_event', self.begin_pointer_press)
        self.ax = self.fig.add_axes([.05, .13, .57, .70])
        self.side = self.fig.add_axes([.68, .45, .30, .38])
        self.side.axis('off')
        self.status = self.fig.text(.05, .035, 'Set the robot size and Start alpha, then press Start.', fontsize=10)
        self.radius_box = TextBox(self.fig.add_axes([.09, .93, .06, .045]), 'Radius ', initial='1.00')
        self.legs_box = TextBox(self.fig.add_axes([.29, .93, .06, .045]), 'Number of legs ', initial='3')
        self.start_alpha_box = TextBox(self.fig.add_axes([.55, .93, .08, .045]), 'Start alpha ×π ', initial='0.00')
        self.start_button = Button(self.fig.add_axes([.72, .93, .12, .045]), 'Start')
        self.fig.text(.68, .86, 'Subgaits', fontsize=14, weight='bold')
        self.new_subgait_button = Button(self.fig.add_axes([.84, .85, .14, .045]), '+ New subgait', color='#e5eef8')
        self.editor_heading = self.fig.text(.68, .42, 'Draft subgait · angles ×π', fontsize=11, weight='bold')
        self.edit_from_box = TextBox(self.fig.add_axes([.75, .355, .08, .045]), 'From leg ', initial='A1')
        self.edit_to_box = TextBox(self.fig.add_axes([.90, .355, .08, .045]), 'Return leg ', initial='A2')
        self.edit_upper_box = TextBox(self.fig.add_axes([.75, .29, .08, .045]), 'αn ', initial='0.00')
        self.edit_lower_box = TextBox(self.fig.add_axes([.90, .29, .08, .045]), 'αp ', initial='0.00')
        self.edit_direction_button = Button(self.fig.add_axes([.68, .225, .12, .045]), 'Coefficient +')
        self.apply_subgait_button = Button(self.fig.add_axes([.81, .225, .10, .045]), 'Add subgait', color='#e5eef8')
        self.delete_subgait_button = Button(self.fig.add_axes([.92, .225, .06, .045]), 'Delete', color='#fbe8e8')
        self.undo_button = Button(self.fig.add_axes([.68, .15, .08, .045]), 'Undo')
        self.clear_button = Button(self.fig.add_axes([.77, .15, .08, .045]), 'Clear')
        self.repeat_box = TextBox(self.fig.add_axes([.93, .15, .05, .045]), 'Repeats ', initial='1')
        self.animate_button = Button(self.fig.add_axes([.68, .08, .30, .045]), 'Animate')
        self.speed_slider = Slider(self.fig.add_axes([.75, .035, .20, .02]),
                                   'Speed', .25, 8, valinit=1, valstep=.25,
                                   valfmt='%1.2f×')
        self.start_button.on_clicked(self.start)
        self.new_subgait_button.on_clicked(self.new_subgait)
        self.undo_button.on_clicked(self.undo)
        self.clear_button.on_clicked(self.clear)
        self.animate_button.on_clicked(self.animate)
        self.repeat_box.on_submit(self.change_repetitions)
        self.start_alpha_box.on_submit(self.change_start_alpha)
        self.field_keys = {self.radius_box: 'radius', self.start_alpha_box: 'initial'}
        self.field_keys.update(zip(self.editor_boxes, ('name_A1', 'name_A2', 'start', 'sweep')))
        self.observed_text = {key: box.text for box, key in self.field_keys.items()}
        for box, key in self.field_keys.items():
            box.on_text_change(lambda text, key=key: self.mark_text_changed(key, text))
        for box, key in zip(self.editor_boxes, ('name_A1', 'name_A2', 'start', 'sweep')):
            box.on_submit(self.preview_editor)
        self.edit_direction_button.on_clicked(self.change_edit_direction)
        self.apply_subgait_button.on_clicked(self.apply_subgait)
        self.delete_subgait_button.on_clicked(self.delete_subgait)
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('scroll_event', self.scroll_subgaits)
        self.fig.canvas.mpl_connect('close_event', lambda event: self.stop_animation(redraw=False))
        self.animation_timer = None
        self.animation_index = 0
        self.ready = False
        self.dragging = False
        self.model = GaitKinematics()
        self.radius_text = '1.00'
        self.start_alpha_text = '0.00'
        self.side_offset = 0
        self.visible_subgaits = 5
        self.selected_subgait = None  # None selects the draft row.
        self.draft_return_leg = 1
        self.edit_direction = '+'
        self.editor_values = {}
        self.editor_text = {}
        self.body = np.zeros(2)
        self.feet = np.empty((0, 2))
        self.ax.set(aspect='equal', xlim=(-2, 2), ylim=(-2, 2), xlabel='x', ylabel='y')
        self._load_editor()
        self._format_axes()
        self.draw_subgaits()
        self.sync_controls()
        self.fig.canvas.draw_idle()

    @property
    def editor_boxes(self):
        return self.edit_from_box, self.edit_to_box, self.edit_upper_box, self.edit_lower_box

    def mark_text_changed(self, key, text):
        # Matplotlib also emits change on Enter/arrows without a text edit.
        if text != self.observed_text[key]:
            self.dirty_fields.add(key)
        self.observed_text[key] = text

    def _set_text(self, box, text):
        enabled = box.eventson
        box.eventson = False
        box.set_val(text)
        box.cursor.set_visible(box.capturekeystrokes)
        box.eventson = enabled
        if box in self.field_keys:
            self.observed_text[self.field_keys[box]] = str(text)

    def _format_axes(self):
        self.ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        self.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        self.ax.format_coord = lambda x, y: f'x={decimal(x)}, y={decimal(y)}'

    def start(self, event=None):
        try:
            radius = (self.model.radius if 'radius' not in self.dirty_fields and self.radius_box.text.strip() == self.radius_text
                      else float(self.radius_box.text))
            legs = int(self.legs_box.text)
            initial = (self.model.initial_angle if 'initial' not in self.dirty_fields and self.start_alpha_box.text.strip() == self.start_alpha_text
                       else float(Fraction(self.start_alpha_box.text.strip()))*np.pi)
            if not np.isfinite(radius) or radius <= 0 or legs < 1 or not np.isfinite(initial):
                raise ValueError
        except (ValueError, ZeroDivisionError, OverflowError):
            self.status.set_text('Use a positive radius, a positive integer leg count, and a finite Start alpha.')
            self.fig.canvas.draw_idle()
            return
        self.model.configure(radius, legs, initial)
        self.radius_text = decimal(radius)
        self._set_text(self.radius_box, self.radius_text)
        self.dirty_fields.discard('radius')
        self.ready = True
        self.clear()

    def fit_view(self, points):
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower+upper)/2
        span = np.maximum(upper-lower+2.6*self.model.radius, 4*self.model.radius)
        plot_size = self.ax.get_position(original=True).size*self.fig.get_size_inches()
        span = max(span/plot_size)*plot_size
        self.ax.set(xlim=(center[0]-span[0]/2, center[0]+span[0]/2),
                    ylim=(center[1]-span[1]/2, center[1]+span[1]/2))

    def clear(self, event=None):
        if not self.ready:
            return
        self.stop_animation(redraw=False)
        self.model.clear()
        self.model.choose_leg(0)
        self.draft_return_leg = 1 % self.model.num_legs
        self.side_offset = 0
        self.selected_subgait = None
        self.dragging = False
        self._load_editor()
        self.status.set_text('Edit the draft row and click Add subgait, or drag the body around its planted leg.')
        self.draw(fit=True)

    def undo(self, event=None):
        if not self.ready:
            return
        self.stop_animation(redraw=False)
        removed = self.model.undo()
        if self.model.contact is None:
            self.model.choose_leg(0)
        self.draft_return_leg = (int(removed.name_A2[1:])-1 if removed
                                 else (self.model.contact+1) % self.model.num_legs)
        if self.selected_subgait is not None and self.selected_subgait >= len(self.model.subgaits):
            self.selected_subgait = None
        self.dragging = False
        self._load_editor()
        self.status.set_text('Last subgait removed.' if removed else 'Draft cleared.')
        self.draw(fit=True)

    def sync_controls(self):
        enabled = self.ready and self.animation_timer is None
        for box in self.editor_boxes:
            box.set_active(enabled)
        for box in self.editor_boxes:
            box.color = '#f5f7fa' if box.active else '#e8ebef'
            box.ax.set_facecolor(box.color)
        self.edit_direction_button.set_active(enabled)
        self.apply_subgait_button.set_active(enabled)
        self.new_subgait_button.set_active(enabled)
        self.edit_direction_button.label.set_text(f'Coefficient {self.edit_direction}')
        is_draft = self.selected_subgait is None
        self.delete_subgait_button.set_active(enabled and not is_draft)
        self.delete_subgait_button.ax.set_facecolor('#fbe8e8' if enabled and not is_draft else '#e8ebef')
        self.delete_subgait_button.label.set_color('black' if enabled and not is_draft else '#888888')
        self.apply_subgait_button.label.set_text('Add subgait' if is_draft else 'Save changes')
        self.editor_heading.set_text('Draft subgait · angles ×π' if is_draft
                                     else f'Subgait {self.selected_subgait+1} · angles ×π')
        self.start_alpha_text = decimal(self.model.initial_angle/np.pi)
        self._set_text(self.start_alpha_box, self.start_alpha_text)
        self.dirty_fields.discard('initial')
        self.start_alpha_box.set_active(not self.model.subgaits and self.animation_timer is None)
        self.start_alpha_box.color = '#f5f7fa' if self.start_alpha_box.active else '#e8ebef'
        self.start_alpha_box.ax.set_facecolor(self.start_alpha_box.color)

    def change_start_alpha(self, text):
        if not self.start_alpha_box.active or (text.strip() == self.start_alpha_text and 'initial' not in self.dirty_fields):
            return
        self._bound_changed_during_press = True
        try:
            self.model.set_initial_angle(float(Fraction(text.strip()))*np.pi)
        except (ValueError, ZeroDivisionError, OverflowError):
            self.sync_controls()
            self.status.set_text('Start alpha must be a finite fraction or decimal in multiples of π.')
            self.fig.canvas.draw_idle()
            return
        self.dragging = False
        self._load_editor()
        self.status.set_text('Starting pose updated. Edit the draft to define its motion.')
        if self.ready:
            self.draw(fit=True)
        else:
            self.sync_controls()
            self.fig.canvas.draw_idle()

    def _load_editor(self):
        subgait = (self.model.draft_subgait(self.draft_return_leg) if self.selected_subgait is None
                   else self.model.subgaits[self.selected_subgait])
        self.edit_direction = subgait.direction
        self.editor_values = dict(start=subgait.start, sweep=subgait.sweep)
        self.editor_text = dict(name_A1=subgait.name_A1, name_A2=subgait.name_A2,
                                start=decimal(subgait.start), sweep=decimal(subgait.sweep))
        for box, key in zip(self.editor_boxes, ('name_A1', 'name_A2', 'start', 'sweep')):
            self._set_text(box, self.editor_text[key])
        self.dirty_fields.difference_update(('name_A1', 'name_A2', 'start', 'sweep'))

    def _editor_fields(self):
        fields = dict(name_A1=self.edit_from_box.text.strip().upper(),
                      name_A2=self.edit_to_box.text.strip().upper(), direction=self.edit_direction)
        for key, box in (('start', self.edit_upper_box), ('sweep', self.edit_lower_box)):
            text = box.text.strip()
            # Rounded display values must not alter untouched stored precision.
            fields[key] = (self.editor_values[key] if key not in self.dirty_fields and text == self.editor_text[key]
                           else float(Fraction(text)))
        return fields

    def _scroll_to_row(self, index):
        if index < self.side_offset:
            self.side_offset = index
        elif index >= self.side_offset+self.visible_subgaits:
            self.side_offset = index-self.visible_subgaits+1

    def new_subgait(self, event=None):
        if not self.ready:
            return
        self.select_subgait(len(self.model.subgaits))

    def select_subgait(self, index):
        if not 0 <= index <= len(self.model.subgaits):
            return
        self.stop_animation(redraw=False)
        self.dragging = False
        self.selected_subgait = None if index == len(self.model.subgaits) else index
        self._scroll_to_row(index)
        self._load_editor()
        self.status.set_text('Draft selected. Set the legs and angles, then click Add subgait.' if self.selected_subgait is None
                             else f'Editing subgait {index+1}. Click Save changes when finished.')
        self.draw()

    def preview_editor(self, text=None):
        if not self.ready or self.animation_timer is not None or self.selected_subgait is not None:
            return True
        if (not self.dirty_fields.intersection(('name_A1', 'name_A2', 'start', 'sweep')) and
                all(box.text.strip() == self.editor_text[key]
                    for box, key in zip(self.editor_boxes, ('name_A1', 'name_A2', 'start', 'sweep')))):
            return True
        self._bound_changed_during_press = True
        try:
            subgait = self.model.set_draft(**self._editor_fields())
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            self.status.set_text(f'Draft not applied: {error}')
            self.fig.canvas.draw_idle()
            return False
        self.draft_return_leg = int(subgait.name_A2[1:])-1
        self.dragging = False
        self._load_editor()
        self.status.set_text('Draft preview updated. Click Add subgait to save it.')
        self.draw()
        return True

    def change_edit_direction(self, event=None):
        if not self.edit_direction_button.active:
            return
        self.edit_direction = '-' if self.edit_direction == '+' else '+'
        if self.selected_subgait is None:
            try:
                subgait = self.model.set_draft(**self._editor_fields())
                self.draft_return_leg = int(subgait.name_A2[1:])-1
            except (ValueError, ZeroDivisionError, OverflowError) as error:
                self.status.set_text(f'Draft not applied: {error}')
        self.draw()

    def apply_subgait(self, event=None):
        if not self.apply_subgait_button.active:
            return
        try:
            fields = self._editor_fields()
            if self.selected_subgait is None:
                self.model.add_subgait(**fields)
                self.selected_subgait = len(self.model.subgaits)-1
                self.draft_return_leg = (self.model.contact+1) % self.model.num_legs
            else:
                self.model.update_subgait(self.selected_subgait, **fields)
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            self.status.set_text(f'Subgait not saved: {error}')
            self.fig.canvas.draw_idle()
            return
        self.dragging = False
        self._scroll_to_row(self.selected_subgait)
        self._load_editor()
        self.status.set_text(f'Subgait {self.selected_subgait+1} saved. Use + New subgait to add another.')
        self.draw(fit=True)

    def _finish_draft(self):
        if self.selected_subgait is not None:
            return True
        if not self.preview_editor():
            return False
        if self.model.contact is not None and abs(self.model.sweep) >= 1e-8:
            draft = self.model.draft_subgait(self.draft_return_leg)
            try:
                self.model.add_subgait(**vars(draft))
            except ValueError as error:
                self.status.set_text(f'Draft not saved: {error}')
                self.fig.canvas.draw_idle()
                return False
            if self.selected_subgait is None:
                self.selected_subgait = len(self.model.subgaits)-1
            self.draft_return_leg = (self.model.contact+1) % self.model.num_legs
            self._load_editor()
        return True

    def delete_subgait(self, event=None):
        if not self.delete_subgait_button.active:
            return
        index = self.selected_subgait
        self.model.delete_subgait(index)
        self.selected_subgait = min(index, len(self.model.subgaits)-1) if self.model.subgaits else None
        self.draft_return_leg = (self.model.contact+1) % self.model.num_legs
        self.dragging = False
        self._load_editor()
        self.status.set_text(f'Subgait {index+1} deleted.')
        self.draw(fit=True)

    def change_repetitions(self, text):
        try:
            count = int(text)
            if not 1 <= count <= 200:
                raise ValueError
        except ValueError:
            self._set_text(self.repeat_box, str(self.model.repetitions))
            self.status.set_text('Repeats must be an integer from 1 to 200.')
            self.fig.canvas.draw_idle()
            return
        self.stop_animation(redraw=False)
        if not self._finish_draft():
            return
        self.model.repetitions = count
        self.model.rebuild()
        if self.ready:
            self.draw(fit=True)

    def choose_leg(self, leg):
        self.selected_subgait = None
        try:
            recorded = self.model.choose_leg(leg)
        except ValueError as error:
            self.status.set_text(f'Draft not saved: {error}')
            self.fig.canvas.draw_idle()
            return
        self.draft_return_leg = (leg+1) % self.model.num_legs
        self.dragging = False
        self._scroll_to_row(len(self.model.subgaits))
        self._load_editor()
        self.status.set_text('Subgait saved. The draft row is ready for the next motion.' if recorded
                             else f'A{leg+1} planted. Drag the body or edit this draft’s angles.')
        self.draw()

    def animate(self, event=None):
        if self.animation_timer is not None:
            self.stop_animation()
            return
        if not self._finish_draft():
            return
        if not self.model.subgaits:
            self.status.set_text('Add a subgait first, or set a nonzero angle in the draft.')
            self.fig.canvas.draw_idle()
            return
        self.dragging = False
        self.edit_limits = self.ax.get_xlim(), self.ax.get_ylim()
        self.fit_view(self.model.trajectory)
        self.animation_timer = self.fig.canvas.new_timer(interval=40)
        self.animation_timer.add_callback(self.play_frame)
        self.animation_index = 0
        self.animate_button.label.set_text('Stop')
        self.repeat_box.set_active(False)
        self.sync_controls()
        self.status.set_text('Animating outward and return sweeps. Click Stop to return to editing.')
        self.play_frame()
        self.animation_timer.start()

    def play_frame(self):
        if self.animation_timer is None:
            return False
        if self.animation_index >= len(self.model.trajectory):
            self.stop_animation(message='Animation finished. Continue editing.')
            return False
        frame = int(self.animation_index)
        self.draw(frame=frame)
        last_frame = len(self.model.trajectory)-1
        # Skip display frames at higher speeds, always showing the endpoint.
        self.animation_index = (last_frame+1 if frame == last_frame else
                                min(self.animation_index+self.speed_slider.val, last_frame))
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

    def begin_pointer_press(self, event):
        self._bound_changed_during_press = False

    def on_press(self, event):
        if (self._bound_changed_during_press or not self.ready or self.animation_timer is not None
                or event.button != 1):
            return
        if event.inaxes is self.side:
            row = int(np.floor((.86-event.ydata)/.15))
            if 0 <= row < self.visible_subgaits and self.side_offset+row < self.subgait_row_count:
                self.select_subgait(self.side_offset+row)
            return
        if event.inaxes is not self.ax:
            return
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            return
        point = np.array([event.x, event.y])
        feet_distance = np.linalg.norm(self.ax.transData.transform(self.feet)-point, axis=1)
        body_distance = np.linalg.norm(self.ax.transData.transform(self.body)-point)
        leg = int(np.argmin(feet_distance))
        if feet_distance[leg] <= 14 and feet_distance[leg] < body_distance:
            self.choose_leg(leg)
        elif self.model.contact is not None and body_distance <= 14:
            self.selected_subgait = None
            self.dragging = True
            self.model.begin_drag([event.xdata, event.ydata])
            self._scroll_to_row(len(self.model.subgaits))
            self._load_editor()
            self.draw()

    def on_motion(self, event):
        if not self.dragging:
            return
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            self.dragging = False
            return
        point = (np.array([event.xdata, event.ydata]) if event.inaxes is self.ax
                 else self.ax.transData.inverted().transform([event.x, event.y]))
        if not self.model.drag_to(point):
            return
        self._load_editor()
        self.status.set_text(f'Draft end {angle_label(self.model.draft_angle+self.model.sweep)}. Add it or choose the return leg.')
        self.draw()

    def on_release(self, event):
        if self.dragging:
            self.dragging = False
            self.draw()

    def draw(self, fit=False, frame=None):
        limits = self.ax.get_xlim(), self.ax.get_ylim()
        self.ax.clear()
        self.ax.set(aspect='equal', xlabel='x', ylabel='y')
        self._format_axes()
        self.ax.grid(True, color='#e7ebf0', linewidth=.7)
        palette = plt.get_cmap('tab10')
        if len(self.model.trajectory) > 1:
            segments = np.stack((self.model.trajectory[:-1], self.model.trajectory[1:]), axis=1)
            legs = self.model.playback_contacts[1:]
            planted = legs >= 0
            self.ax.add_collection(LineCollection(segments[planted],
                                                   colors=palette(legs[planted] % 10), linewidths=1.5))
        configuration = self.model.configuration(frame, include_draft=self.selected_subgait is None)
        self.body, self.feet = configuration.body, configuration.feet
        self.pivot = configuration.pivot
        if configuration.preview is not None:
            self.ax.plot(*configuration.preview.T, '--', color=palette(self.model.contact % 10), linewidth=1.5)
        if self.pivot is not None:
            self.ax.plot(*self.pivot, 'o', color='tab:red', markersize=9)
        for i, foot in enumerate(self.feet):
            color = palette(i % 10)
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
        self.ax.set_title(f'{self.model.repetitions} repetition(s) · end ({decimal(self.model.trajectory_end[0])}, {decimal(self.model.trajectory_end[1])})')
        if frame is None:
            self.sync_controls()
        self.fig.canvas.draw_idle()

    @property
    def subgait_row_count(self):
        return len(self.model.subgaits)+int(self.selected_subgait is None)

    def draw_subgaits(self):
        total = self.subgait_row_count
        self.side_offset = min(self.side_offset, max(0, total-self.visible_subgaits))
        self.side.clear()
        self.side.axis('off')
        self.side.text(.01, .99, f'{len(self.model.subgaits)} saved · select a row to edit or delete',
                       va='top', fontsize=10, color='#556170')
        for row, i in enumerate(range(self.side_offset, min(self.side_offset+self.visible_subgaits, total))):
            is_draft = i == len(self.model.subgaits)
            subgait = self.model.draft_subgait(self.draft_return_leg) if is_draft else self.model.subgaits[i]
            selected = self.selected_subgait is None if is_draft else self.selected_subgait == i
            label = 'Draft' if is_draft else str(i+1)
            text = (f'{label}   {subgait.name_A1} → {subgait.name_A2} · coefficient {subgait.direction}\n'
                    f'αn {decimal(subgait.start)}π     αp {decimal(subgait.sweep)}π')
            self.side.text(.025, .84-.15*row, text, va='top', fontsize=11, linespacing=1.3,
                           bbox=dict(facecolor='#e8f0fa' if selected else ('#f6f8fa' if is_draft else 'white'),
                                     edgecolor='#b6cce3' if selected else 'none', boxstyle='round,pad=.25'))

    def scroll_subgaits(self, event):
        if event.inaxes is not self.side:
            return
        self.side_offset = int(np.clip(self.side_offset-event.step, 0,
                                      max(0, self.subgait_row_count-self.visible_subgaits)))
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
