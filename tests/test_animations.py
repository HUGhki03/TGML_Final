"""Regression checks for video assets and the outline-to-PowerPoint path."""

import numpy as np
from PIL import Image
from pptx import Presentation


def test_deck_preserves_animated_image(tmp_path):
    from slides.build_slides import build_deck

    gif = tmp_path / "motion.gif"
    Image.new("RGB", (40, 40), "red").save(
        gif, save_all=True, append_images=[Image.new("RGB", (40, 40), "blue")],
        duration=200, loop=0,
    )
    outline = tmp_path / "outline.md"
    outline.write_text("## Motion\n![](motion.gif)\n")
    output = tmp_path / "video.pptx"
    build_deck(outline, output, tmp_path)
    picture = Presentation(output).slides[0].shapes[-1]
    assert picture.image.content_type == "image/gif"
    assert picture.image.blob == gif.read_bytes()


def test_first_contiguous_clip():
    from slides.animations import _first_clip

    t = np.array([1, 1.2, 2, 2.2, 2.4, 3])
    np.testing.assert_allclose(t[_first_clip(t, 0.2, 3)], [2, 2.2, 2.4])


def test_snapshots_match_registered_training():
    from slides.animations import _snapshots
    from tgml.models import encode, train_model

    rng = np.random.default_rng(5)
    train, test = rng.normal(size=(30, 4)), rng.normal(size=(8, 4))
    ref = rng.normal(size=(30, 2))
    for arm in ["ae", "grae"]:
        def fit(steps):
            return train_model(train, arm, steps, 42, y_ref=ref, X_val=test)

        frames = _snapshots(lambda: fit(51), test, 51)
        assert list(frames) == [0, 25, 50, 51]
        for step, codes in frames.items():
            np.testing.assert_array_equal(codes, encode(fit(step), test))
