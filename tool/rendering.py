# Persistent Matplotlib artists for interactive robot rendering.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import FormatStrFormatter


def decimal(value):
    return f'{0 if abs(value) < .005 else value:.2f}'


def angle_label(angle):
    return f'{decimal(angle/np.pi)}π'


class RobotPlot:
    def __init__(self, ax):
        self.ax = ax
        ax.set(aspect='equal', xlabel='x', ylabel='y')
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.format_coord = lambda x, y: f'x={decimal(x)}, y={decimal(y)}'
        ax.grid(True, color='#e7ebf0', linewidth=.7)
        self.palette = plt.get_cmap('tab10')
        self.path = LineCollection([], linewidths=1.5)
        ax.add_collection(self.path)
        self.preview, = ax.plot([], [], '--', linewidth=1.5)
        self.pivot, = ax.plot([], [], 'o', color='tab:red', markersize=9)
        self.body, = ax.plot([], [], 'o', color='#172b42', markersize=11, zorder=3)
        self.legs = []
        self._trajectory = None

    @property
    def moving_artists(self):
        return [self.preview, self.pivot, self.body,
                *(artist for leg in self.legs for artist in leg)]

    def fit_view(self, points, radius):
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower+upper)/2
        span = np.maximum(upper-lower+2.6*radius, 4*radius)
        plot_size = self.ax.get_position(original=True).size*self.ax.figure.get_size_inches()
        span = max(span/plot_size)*plot_size
        self.ax.set(xlim=(center[0]-span[0]/2, center[0]+span[0]/2),
                    ylim=(center[1]-span[1]/2, center[1]+span[1]/2))

    def keep_in_view(self, body, feet):
        """Recenter when a foot nears an edge, preserving the current zoom."""
        for axis, (get_limits, set_limits) in enumerate((
                (self.ax.get_xlim, self.ax.set_xlim), (self.ax.get_ylim, self.ax.set_ylim))):
            lower, upper = get_limits()
            width = upper - lower
            if (feet[:, axis].min() < lower + .05*width or
                    feet[:, axis].max() > upper - .05*width):
                set_limits(body[axis] - width/2, body[axis] + width/2)

    def draw(self, model, frame=None, *, include_draft=True):
        self._update_path(model)
        self._update_legs(model.num_legs)
        configuration = model.configuration(frame, include_draft=include_draft)
        body, feet = configuration.body, configuration.feet
        self.body.set_data([body[0]], [body[1]])
        for position, (line, foot, label) in zip(feet, self.legs):
            line.set_data([body[0], position[0]], [body[1], position[1]])
            foot.set_data([position[0]], [position[1]])
            label.xy = tuple(position)
        self.pivot.set_visible(configuration.pivot is not None)
        if configuration.pivot is not None:
            self.pivot.set_data([configuration.pivot[0]], [configuration.pivot[1]])
        self.preview.set_visible(configuration.preview is not None)
        if configuration.preview is not None:
            self.preview.set_data(*configuration.preview.T)
            self.preview.set_color(self.palette(model.contact % 10))

        # Keep fitting accurate without rescanning the whole saved trajectory.
        points = [self._path_bounds, feet, body[None, :]]
        if configuration.preview is not None:
            points.append(configuration.preview)
        if configuration.pivot is not None:
            points.append(configuration.pivot[None, :])
        points = np.vstack(points)
        self.ax.dataLim.set_points(np.array([points.min(axis=0), points.max(axis=0)]))
        end_x, end_y = model.trajectory_end
        self.ax.set_title(f'{model.repetitions} repetition(s) · end ({decimal(end_x)}, {decimal(end_y)})')
        return configuration

    def _update_path(self, model):
        if self._trajectory is not model.trajectory:
            trajectory = model.trajectory
            segments = np.stack((trajectory[:-1], trajectory[1:]), axis=1)
            contacts = model.playback_contacts[1:]
            planted = contacts >= 0
            self.path.set_segments(segments[planted])
            self.path.set_color(self.palette(contacts[planted] % 10))
            self._trajectory = trajectory
            self._path_bounds = np.array([trajectory.min(axis=0), trajectory.max(axis=0)])

    def _update_legs(self, count):
        if len(self.legs) != count:
            for line, foot, label in self.legs:
                line.remove()
                foot.remove()
                label.remove()
            self.legs = []
            for index in range(count):
                color = self.palette(index % 10)
                line, = self.ax.plot([], [], color=color)
                foot, = self.ax.plot([], [], 'o', color=color, markersize=7)
                label = self.ax.annotate(f'A{index+1}', (0, 0), xytext=(7, 7),
                                         textcoords='offset points')
                self.legs.append((line, foot, label))


class DragRenderer:
    def __init__(self, canvas):
        self.canvas = canvas
        self.background = None
        canvas.mpl_connect('draw_event', self.invalidate)

    def invalidate(self, event=None):
        self.background = None

    def draw(self, artists, key):
        canvas = self.canvas
        figure = canvas.figure
        if self.background is None or key != self.key:
            animated = [artist.get_animated() for artist in artists]
            try:
                for artist in artists:
                    artist.set_animated(True)
                canvas.draw()
                self.background = canvas.copy_from_bbox(figure.bbox)
                self.key = key
            finally:
                # Keep normal drawing, resizing, and image saves complete.
                for artist, was_animated in zip(artists, animated):
                    artist.set_animated(was_animated)
        canvas.restore_region(self.background)
        for artist in sorted(artists, key=lambda artist: artist.get_zorder()):
            figure.draw_artist(artist)
        canvas.blit(figure.bbox)
