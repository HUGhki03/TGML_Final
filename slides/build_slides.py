"""Build the 16:9 video presentation from slides/outline.md."""

from dataclasses import dataclass, field
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.slide import Slide
from pptx.text.text import _Paragraph
from pptx.util import Inches, Pt


@dataclass
class SlideContent:
    """Editable content from one level-two Markdown heading."""

    title: str
    bullets: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _read_outline(path: Path) -> list[SlideContent]:
    slides: list[SlideContent] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("## "):
            slides.append(SlideContent(line[3:].strip()))
        elif slides:
            if line.startswith("- "):
                slides[-1].bullets.append(line[2:].strip())
            elif line.startswith("> "):
                slides[-1].notes.append(line[2:].strip())
            elif line.startswith("![](") and line.endswith(")"):
                slides[-1].images.append(line[4:-1])
    if not slides:
        raise ValueError(f"No slide headings found in {path}")
    return slides


def _set_font(paragraph: _Paragraph, name: str, size: int, color: str) -> None:
    # PowerPoint can override paragraph defaults with placeholder styles.
    for font in [paragraph.font, *(run.font for run in paragraph.runs)]:
        font.name = name
        font.size = Pt(size)
        font.color.rgb = RGBColor.from_string(color)
        font.bold = False


def _add_figures(slide: Slide, root: Path, images: list[str]) -> None:
    left, top = Inches(5.28), Inches(1.56)
    width, height = Inches(7.58), Inches(5.45)
    gap = Inches(0.14)
    slot_height = (height - (len(images) - 1) * gap) // len(images)
    for i, relative_path in enumerate(images):
        slot_top = top + i * (slot_height + gap)
        path = root / relative_path
        if path.is_file():
            # Start at native aspect ratio and fit inside the available rectangle.
            pic = slide.shapes.add_picture(str(path), left, slot_top, width=width)
            if pic.height > slot_height:
                pic.width = round(pic.width * slot_height / pic.height)
                pic.height = slot_height
            pic.left = left + (width - pic.width) // 2
            pic.top = slot_top + (slot_height - pic.height) // 2
        else:
            box = slide.shapes.add_textbox(left, slot_top, width, slot_height)
            box.fill.solid()
            box.fill.fore_color.rgb = RGBColor.from_string("EDF3F3")
            frame = box.text_frame
            frame.word_wrap = True
            frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            frame.text = f"Missing figure\n{relative_path}"
            for p in frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                _set_font(p, "Arial", 18, "3E5A62")


def _add_content(slide: Slide, content: SlideContent, root: Path, cover: bool) -> None:
    # Retain native PowerPoint title and bulleted content placeholders.
    title = slide.shapes.title
    title.left, title.top = Inches(0.62), Inches(0.30)
    title.width = Inches(12.05)
    title.height = Inches(2.05 if cover else 1.20)
    title.text = content.title
    title.text_frame.word_wrap = True
    title.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    heading = title.text_frame.paragraphs[0]
    _set_font(heading, "Georgia", 43 if cover else 36, "FFFFFF" if cover else "104B55")

    body = slide.placeholders[1]
    body.left = Inches(0.68)
    body.top = Inches(2.38 if cover else 1.56)
    body.width = Inches(4.35 if content.images else 11.68)
    body.height = Inches(4.60 if cover else 5.40)
    frame = body.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, text in enumerate(content.bullets):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = text
        p.level = 0
        _set_font(p, "Arial", 22 if content.images else 27, "FFFFFF" if cover else "1F323A")
        p.space_after = Pt(18)
    if cover:
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string("103941")
    if content.images:
        _add_figures(slide, root, content.images)
    slide.notes_slide.notes_text_frame.text = "\n".join(content.notes)


def build_deck(outline: Path, output: Path, root: Path) -> None:
    """Build an outline using root-relative images, preserving animated GIFs."""
    contents = _read_outline(outline)
    deck = Presentation()
    deck.slide_height = Inches(7.5)
    deck.slide_width = deck.slide_height * 16 // 9
    deck.core_properties.title = contents[0].title
    for i, content in enumerate(contents):
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        _add_content(slide, content, root, i == 0 and not content.images)
    deck.save(output)
    for i, content in enumerate(contents, start=1):
        print(f"{i}. {content.title}")


def main() -> None:
    """Build the project outline with repository-relative image paths."""
    slides = Path(__file__).resolve().parent
    build_deck(slides / "outline.md", slides / "tgml_final.pptx", slides.parent)


if __name__ == "__main__":
    main()
