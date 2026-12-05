"""Write looping GIFs while retaining only the current rendered frame."""

from PIL import GifImagePlugin, Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .rendering import RobotPlot


def export_gait(path, model, speed):
    # Render playback without editor controls, keeping one frame in memory.
    figure = Figure(figsize=(8, 7), dpi=100, facecolor='white')
    FigureCanvasAgg(figure)
    plot = RobotPlot(figure.add_subplot(111))
    figure.subplots_adjust(left=.12, right=.96, bottom=.10, top=.90)
    plot.fit_view(model.trajectory, model.radius)

    try:
        with open(path, 'wb') as output:
            index = 0.0
            while index < len(model.trajectory):
                plot.draw(model, int(index))
                figure.canvas.draw()
                frame = Image.frombuffer('RGBA', figure.canvas.get_width_height(),
                                         figure.canvas.buffer_rgba(), 'raw', 'RGBA', 0, 1)
                image = frame.convert('P', palette=Image.Palette.ADAPTIVE)
                if index == 0:
                    header, _ = GifImagePlugin.getheader(image, info={'loop': 0})
                    output.writelines(header)
                # Each full frame has its own palette, preserving plot colors.
                output.writelines(GifImagePlugin.getdata(
                    image, duration=40, disposal=2, include_color_table=True))
                index = model.next_frame(index, speed)
            output.write(b';')  # GIF trailer.
    finally:
        figure.clear()
