import numpy as np
import pytest

from livesop.core.overlay import (
    Box,
    Label,
    Polygon,
    fit_rect,
    paint_overlays,
    point_in_polygon,
    rect_polygon,
    to_normalized,
)


def test_box_clamps_and_orders_coordinates():
    box = Box(1.2, 0.8, -0.1, 0.2)
    assert (box.x0, box.y0, box.x1, box.y1) == (0.0, 0.2, 1.0, 0.8)


def test_rejects_bad_values():
    with pytest.raises(ValueError):
        Box(float('nan'), 0, 1, 1)
    with pytest.raises(ValueError):
        Box(0, 0, 1, 1, tone='purple')
    with pytest.raises(ValueError):
        Polygon(((0, 0), (1, 1)))


def test_point_in_polygon():
    square = rect_polygon(0.2, 0.2, 0.6, 0.6)
    assert point_in_polygon(0.4, 0.4, square)
    assert not point_in_polygon(0.7, 0.4, square)
    triangle = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    assert point_in_polygon(0.2, 0.2, triangle)
    assert not point_in_polygon(0.8, 0.8, triangle)


@pytest.mark.parametrize(
    ('source', 'area', 'expected'),
    [
        ((1920, 1080), (0, 0, 960, 1080), (0, 270, 960, 540)),  # 窄区域：上下留黑边
        ((1920, 1080), (0, 0, 1920, 540), (480, 0, 960, 540)),  # 宽区域：左右留黑边
        ((640, 480), (10, 20, 640, 480), (10, 20, 640, 480)),
    ],
)
def test_fit_rect_keeps_aspect_ratio(source, area, expected):
    assert fit_rect(*source, *area) == pytest.approx(expected)


def test_to_normalized_inside_and_on_letterbox():
    rect = (0, 270, 960, 540)
    assert to_normalized(480, 540, rect) == pytest.approx((0.5, 0.5))
    assert to_normalized(480, 100, rect) is None  # 黑边上


def test_paint_overlays_draws_on_copy():
    image = np.zeros((90, 160, 3), np.uint8)
    painted = paint_overlays(
        image,
        (Box(0.1, 0.1, 0.5, 0.5, '手 0.9', 'ok'), Polygon(rect_polygon(0.6, 0.1, 0.9, 0.9)), Label(0.1, 0.9, 'OK')),
    )
    assert image.sum() == 0
    assert painted.sum() > 0
