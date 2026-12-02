"""Write the talk script (notes.json, one entry per slide) into the deck's speaker notes."""
import json
import sys
from pathlib import Path

from pptx import Presentation

src = sys.argv[1]
notes = json.loads((Path(__file__).parent / 'notes.json').read_text())
prs = Presentation(src)
assert len(notes) == len(prs.slides), (len(notes), len(prs.slides))
for s, t in zip(prs.slides, notes):
    s.notes_slide.notes_text_frame.text = t
prs.save(src)
print('notes written:', len(notes))
