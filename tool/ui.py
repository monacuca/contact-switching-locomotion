"""Matplotlib controls, rendering, and animation for the gait editor."""

from fractions import Fraction
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, TextBox

from .fields import TextField, set_text
from .gif_export import export_gait
from .kinematics import GaitKinematics, leg_index
from .rendering import DragRenderer, RobotPlot, angle_label, decimal


class GaitTool:
    def __init__(self):
        self.fig = plt.figure(figsize=(14, 9), facecolor='white')
        self.fig.canvas.manager.set_window_title('Gait tool')
        self._bound_changed_during_press = False
        # Run before TextBox handlers, which may submit a field on focus loss.
        self.fig.canvas.mpl_connect('button_press_event', self.begin_pointer_press)
        self.ax = self.fig.add_axes([.05, .13, .57, .70])
        self.plot = RobotPlot(self.ax)
        self.side = self.fig.add_axes([.68, .45, .30, .38])
        self.side.axis('off')
        self._side_count = self.side.text(.01, .99, '', va='top', fontsize=10, color='#556170')
        self._side_labels = []
        self.status = self.fig.text(.05, .035, 'Set the robot size and Start alpha, then press Start.', fontsize=10)
        self._create_controls()
        self.radius_field = TextField(self.radius_box, float, decimal)
        self.initial_field = TextField(self.start_alpha_box,
                                       lambda text: float(Fraction(text))*np.pi,
                                       lambda value: decimal(value/np.pi))
        self.editor_fields = {
            'name_A1': TextField(self.edit_from_box, str.upper),
            'name_A2': TextField(self.edit_to_box, str.upper),
            'start': TextField(self.edit_upper_box, lambda text: float(Fraction(text)), decimal),
            'sweep': TextField(self.edit_lower_box, lambda text: float(Fraction(text)), decimal),
        }
        self.repeat_box.on_submit(self.change_repetitions)
        self.start_alpha_box.on_submit(self.change_start_alpha)
        for box in self.editor_boxes:
            box.on_submit(self.preview_editor)
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('scroll_event', self.scroll_subgaits)
        self.fig.canvas.mpl_connect('close_event', lambda event: self.stop_animation(redraw=False))
        self.drag_renderer = DragRenderer(self.fig.canvas)
        self.animation_timer = None
        self.animation_index = 0
        self.ready = False
        self.dragging = False
        self.model = GaitKinematics()
        self.side_offset = 0
        self.visible_subgaits = 5
        self.selected_subgait = None  # None selects the draft row.
        self.draft_return_leg = 1
        self.edit_direction = '+'
        self.body = np.zeros(2)
        self.feet = np.empty((0, 2))
        self.ax.set(xlim=(-2, 2), ylim=(-2, 2))
        self._load_editor()
        self.draw_subgaits()
        self.sync_controls()
        self.fig.canvas.draw_idle()

    def _create_controls(self):
        def textbox(bounds, label, initial):
            return TextBox(self.fig.add_axes(bounds), label, initial=initial)

        def button(bounds, label, callback, **style):
            widget = Button(self.fig.add_axes(bounds), label, **style)
            widget.on_clicked(callback)
            return widget

        self.radius_box = textbox([.09, .93, .06, .045], 'Radius ', initial='1.00')
        self.legs_box = textbox([.29, .93, .06, .045], 'Number of legs ', initial='3')
        self.start_alpha_box = textbox([.55, .93, .08, .045], 'Start alpha ×π ', initial='0.00')
        self.start_button = button([.72, .93, .12, .045], 'Start', self.start)
        self.fig.text(.68, .86, 'Subgaits', fontsize=14, weight='bold')
        self.new_subgait_button = button([.84, .85, .14, .045], '+ New subgait', self.new_subgait, color='#e5eef8')
        self.editor_heading = self.fig.text(.68, .42, 'Draft subgait · angles ×π', fontsize=11, weight='bold')
        self.edit_from_box = textbox([.75, .355, .08, .045], 'From leg ', initial='A1')
        self.edit_to_box = textbox([.90, .355, .08, .045], 'Return leg ', initial='A2')
        self.edit_upper_box = textbox([.75, .29, .08, .045], 'αn ', initial='0.00')
        self.edit_lower_box = textbox([.90, .29, .08, .045], 'αp ', initial='0.00')
        self.edit_direction_button = button([.68, .225, .12, .045], 'Coefficient +', self.change_edit_direction)
        self.apply_subgait_button = button([.81, .225, .10, .045], 'Add subgait', self.apply_subgait, color='#e5eef8')
        self.delete_subgait_button = button([.92, .225, .06, .045], 'Delete', self.delete_subgait, color='#fbe8e8')
        self.undo_button = button([.68, .15, .08, .045], 'Undo', self.undo)
        self.clear_button = button([.77, .15, .08, .045], 'Clear', self.clear)
        self.repeat_box = textbox([.93, .15, .05, .045], 'Repeats ', initial='1')
        self.animate_button = button([.68, .08, .14, .045], 'Animate', self.animate)
        self.export_gif_button = button([.84, .08, .14, .045], 'Export GIF', self.export_gif)
        self.speed_slider = Slider(self.fig.add_axes([.75, .035, .20, .02]),
                                   'Speed', .25, 8, valinit=1, valstep=.25,
                                   valfmt='%1.2f×')

    @property
    def editor_boxes(self):
        return tuple(field.box for field in self.editor_fields.values())

    def start(self, event=None):
        try:
            radius = self.radius_field.read()
            legs = int(self.legs_box.text)
            initial = self.initial_field.read()
            if not np.isfinite(radius) or radius <= 0 or legs < 1 or not np.isfinite(initial):
                raise ValueError
        except (ValueError, ZeroDivisionError, OverflowError):
            self.status.set_text('Use a positive radius, a positive integer leg count, and a finite Start alpha.')
            self.fig.canvas.draw_idle()
            return
        self.model.configure(radius, legs, initial)
        self.radius_field.load(radius)
        self.ready = True
        self.clear()

    def clear(self, event=None):
        if not self.ready:
            return
        self.stop_animation(redraw=False)
        self.model.clear()
        self.model.choose_leg(0)
        self.draft_return_leg = 1 % self.model.num_legs
        self.side_offset = 0
        self.selected_subgait = None
        self._refresh_editor('Edit the draft row and click Add subgait, or drag the body around its planted leg.', fit=True)

    def undo(self, event=None):
        if not self.ready:
            return
        self.stop_animation(redraw=False)
        removed = self.model.undo()
        if self.model.contact is None:
            self.model.choose_leg(0)
        self.draft_return_leg = (leg_index(removed.name_A2) if removed
                                 else (self.model.contact+1) % self.model.num_legs)
        if self.selected_subgait is not None and self.selected_subgait >= len(self.model.subgaits):
            self.selected_subgait = None
        self._refresh_editor('Last subgait removed.' if removed else 'Draft cleared.', fit=True)

    def sync_controls(self):
        enabled = self.ready and self.animation_timer is None
        self.export_gif_button.set_active(self.ready)
        for box in self.editor_boxes:
            box.set_active(enabled)
            box.color = '#f5f7fa' if box.active else '#e8ebef'
            box.ax.set_facecolor(box.color)
        for button in (self.edit_direction_button, self.apply_subgait_button, self.new_subgait_button):
            button.set_active(enabled)
        self.edit_direction_button.label.set_text(f'Coefficient {self.edit_direction}')
        is_draft = self.selected_subgait is None
        self.delete_subgait_button.set_active(enabled and not is_draft)
        self.delete_subgait_button.ax.set_facecolor('#fbe8e8' if enabled and not is_draft else '#e8ebef')
        self.delete_subgait_button.label.set_color('black' if enabled and not is_draft else '#888888')
        self.apply_subgait_button.label.set_text('Add subgait' if is_draft else 'Save changes')
        self.editor_heading.set_text('Draft subgait · angles ×π' if is_draft
                                     else f'Subgait {self.selected_subgait+1} · angles ×π')
        self.initial_field.load(self.model.initial_angle)
        self.start_alpha_box.set_active(not self.model.subgaits and self.animation_timer is None)
        self.start_alpha_box.color = '#f5f7fa' if self.start_alpha_box.active else '#e8ebef'
        self.start_alpha_box.ax.set_facecolor(self.start_alpha_box.color)

    def change_start_alpha(self, text):
        if not self.start_alpha_box.active or self.initial_field.matches(text):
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
        for key, field in self.editor_fields.items():
            field.load(getattr(subgait, key))

    def _refresh_editor(self, message, *, fit=False):
        self.dragging = False
        self._load_editor()
        self.status.set_text(message)
        self.draw(fit=fit)

    def _editor_fields(self):
        return dict(direction=self.edit_direction,
                    **{key: field.read() for key, field in self.editor_fields.items()})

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
        self.selected_subgait = None if index == len(self.model.subgaits) else index
        self._scroll_to_row(index)
        self._refresh_editor('Draft selected. Set the legs and angles, then click Add subgait.'
                             if self.selected_subgait is None else
                             f'Editing subgait {index+1}. Click Save changes when finished.')

    def preview_editor(self, text=None):
        if not self.ready or self.animation_timer is not None or self.selected_subgait is not None:
            return True
        if all(field.unchanged for field in self.editor_fields.values()):
            return True
        self._bound_changed_during_press = True
        try:
            subgait = self.model.set_draft(**self._editor_fields())
        except (ValueError, ZeroDivisionError, OverflowError) as error:
            self.status.set_text(f'Draft not applied: {error}')
            self.fig.canvas.draw_idle()
            return False
        self.draft_return_leg = leg_index(subgait.name_A2)
        self._refresh_editor('Draft preview updated. Click Add subgait to save it.')
        return True

    def change_edit_direction(self, event=None):
        if not self.edit_direction_button.active:
            return
        self.edit_direction = '-' if self.edit_direction == '+' else '+'
        if self.selected_subgait is None:
            try:
                subgait = self.model.set_draft(**self._editor_fields())
                self.draft_return_leg = leg_index(subgait.name_A2)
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
        self._scroll_to_row(self.selected_subgait)
        self._refresh_editor(f'Subgait {self.selected_subgait+1} saved. Use + New subgait to add another.', fit=True)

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
        self._refresh_editor(f'Subgait {index+1} deleted.', fit=True)

    def change_repetitions(self, text):
        try:
            count = int(text)
            if not 1 <= count <= 200:
                raise ValueError
        except ValueError:
            set_text(self.repeat_box, str(self.model.repetitions))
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
        self._scroll_to_row(len(self.model.subgaits))
        self._refresh_editor('Subgait saved. The draft row is ready for the next motion.' if recorded
                             else f'A{leg+1} planted. Drag the body or edit this draft’s angles.')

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
        self.plot.fit_view(self.model.trajectory, self.model.radius)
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
        self.animation_index = self.model.next_frame(self.animation_index, self.speed_slider.val)
        return True

    def export_gif(self, event=None):
        """Save the same frames and timing as playback, without editor controls."""
        if not self.ready:
            return
        from tkinter import filedialog

        path = filedialog.asksaveasfilename(
            title='Export gait as GIF', initialfile='gait.gif',
            defaultextension='.gif', filetypes=[('GIF animation', '*.gif')])
        if not path:
            return
        self.stop_animation(redraw=False)
        if not self._finish_draft():
            self.draw()
            return
        if not self.model.subgaits:
            self.status.set_text('Add a subgait first, or set a nonzero angle in the draft.')
            self.draw()
            return
        self.dragging = False
        self.status.set_text('Exporting GIF…')
        self.draw()
        self.fig.canvas.draw()
        try:
            export_gait(path, self.model, float(self.speed_slider.val))
        except (OSError, ValueError, RuntimeError) as error:
            self.status.set_text(f'GIF export failed: {error}')
        else:
            self.status.set_text(f'Saved GIF: {path}')
        finally:
            self.draw()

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

    def _draw_drag(self):
        """Paint changing artists over a cached background during dragging."""
        artists = [*self.plot.moving_artists, self.status,
                   self._side_count, *self._side_labels,
                   *(box.text_disp for box in self.editor_boxes)]
        key = (tuple(self.fig.bbox.bounds), self.ax.get_xlim(), self.ax.get_ylim(),
               id(self.model.trajectory), self.model.num_legs, self.side_offset,
               len(self._side_labels), self.selected_subgait)
        self.drag_renderer.draw(artists, key)

    def draw(self, fit=False, frame=None):
        configuration = self.plot.draw(self.model, frame, include_draft=self.selected_subgait is None)
        self.body, self.feet = configuration.body, configuration.feet
        if frame is None and not self.dragging:
            if fit:
                self.plot.fit_view(self.ax.dataLim.get_points(), self.model.radius)
            else:
                self.plot.keep_in_view(self.body, self.feet)
        self.draw_subgaits()
        if frame is None:
            self.sync_controls()
        if self.dragging and self.fig.canvas.supports_blit:
            self._draw_drag()
        else:
            self.fig.canvas.draw_idle()

    @property
    def subgait_row_count(self):
        return len(self.model.subgaits)+int(self.selected_subgait is None)

    def draw_subgaits(self):
        total = self.subgait_row_count
        self.side_offset = min(self.side_offset, max(0, total-self.visible_subgaits))
        self._side_count.set_text(f'{len(self.model.subgaits)} saved · select a row to edit or delete')
        for label in self._side_labels:
            label.set_visible(False)
        for row, i in enumerate(range(self.side_offset, min(self.side_offset+self.visible_subgaits, total))):
            is_draft = i == len(self.model.subgaits)
            subgait = self.model.draft_subgait(self.draft_return_leg) if is_draft else self.model.subgaits[i]
            selected = self.selected_subgait is None if is_draft else self.selected_subgait == i
            name = 'Draft' if is_draft else str(i+1)
            text = (f'{name}   {subgait.name_A1} → {subgait.name_A2} · coefficient {subgait.direction}\n'
                    f'αn {decimal(subgait.start)}π     αp {decimal(subgait.sweep)}π')
            if row == len(self._side_labels):
                self._side_labels.append(self.side.text(
                    .025, .84-.15*row, '', va='top', fontsize=11, linespacing=1.3))
            label = self._side_labels[row]
            label.set_visible(True)
            label.set_text(text)
            label.set_bbox(dict(facecolor='#e8f0fa' if selected else ('#f6f8fa' if is_draft else 'white'),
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
