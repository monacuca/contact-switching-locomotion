# Text fields that preserve exact values behind rounded display text.


def set_text(box, text):
    # Update a widget without submitting it or drawing an unfocused cursor.
    enabled = box.eventson
    box.eventson = False
    try:
        if box.capturekeystrokes:
            box.set_val(text)
        else:
            # TextBox.set_val draws the entire window to position a cursor.
            box.text_disp.set_text(str(text))
        box.cursor.set_visible(box.capturekeystrokes)
    finally:
        box.eventson = enabled


class TextField:
    def __init__(self, box, parse, formatter=str):
        self.box = box
        self.parse = parse
        self.formatter = formatter
        self.display = self.observed = box.text
        self.value = parse(box.text.strip())
        self.dirty = False
        box.on_text_change(self._on_change)

    def _on_change(self, text):
        # Matplotlib also emits change on Enter/arrows without a text edit.
        if text != self.observed:
            self.dirty = True
        self.observed = text

    @property
    def unchanged(self):
        return self.matches(self.box.text)

    def matches(self, text):
        return not self.dirty and text.strip() == self.display

    def load(self, value):
        self.value = value
        self.display = self.observed = self.formatter(value)
        set_text(self.box, self.display)
        self.dirty = False

    def read(self):
        return self.value if self.unchanged else self.parse(self.box.text.strip())
