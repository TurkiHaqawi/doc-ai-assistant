import pytest

from docai.config import Settings
from docai.parsing.converter import choose_scales

S = Settings(ocr_scale=2.0, ocr_max_side_px=2400, page_image_scale=1.5, page_image_max_side_px=2000)


def test_a4_keeps_configured_scales():
    s = choose_scales(842, S)  # A4 portrait long side, in points
    assert (s.ocr, s.page_image) == (2.0, 1.5)


def test_large_slide_is_capped_by_pixel_budget():
    s = choose_scales(1920, S)  # 16:9 slide exported at 1920x1080 pt
    assert s.ocr == pytest.approx(1.25)  # 2400 / 1920
    assert s.page_image == pytest.approx(1.04)  # 2000 / 1920
    assert 1920 * s.ocr <= 2400


def test_unknown_size_uses_defaults():
    s = choose_scales(None, S)  # e.g. DOCX or an image
    assert (s.ocr, s.page_image) == (2.0, 1.5)
