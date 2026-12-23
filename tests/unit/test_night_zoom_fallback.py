"""Independent hand geometry for the four nested night view policies."""

import pytest
import torch
from _night_zoom import magnify
from _night_zoom_fallback import centers, check_pixels, compare, expected_view, oracle

from car_smart_assist.data.night_zoom_fallback import NightView, choose_fallback, normalized_boxes


def label(box, cls=0, area=25.0):
    return dict(category=cls, raw_area=area, canvas=box)


def spread(right):
    return [label((100, 550, 106, 556), 5), label((right - 6, 560, right, 566), 7, 100)]


@pytest.mark.parametrize(
    ("edge", "expected"),
    [
        (572, [1, 2, 2, 2]),
        (756, [1, 1, 1.5, 1.5]),
        (906, [1, 1, 1, 1.25]),
        (1050, [1, 1, 1, 1]),
    ],
)
def test_only_the_first_safe_scale_is_used_even_when_more_are_allowed(edge, expected):
    items = spread(edge)
    candidates = oracle(items)
    for minimum, scale in zip((3, 2, 1.5, 1.25), expected, strict=True):
        view, attempts = choose_fallback(items, minimum=minimum)
        assert view.scale == scale
        assert (view.scale, view.left, view.top) == expected_view(candidates, minimum)
        assert attempts[-1][0] == (scale if scale > 1 else minimum)
        assert choose_fallback(items[::-1], minimum=minimum) == (view, attempts)


def test_preserve_legacy_pivot_and_reject_any_partial_crop():
    items = [label((572, 572, 580, 580), 5)]
    for minimum in (3, 2, 1.5, 1.25):
        view, decisions = choose_fallback(items, minimum=minimum)
        assert decisions == ((3, "zoom"),)
        assert view.source_box == (384, 468, 768, 684)
        assert view.project(items[0]["canvas"]) == (564, 564, 588, 588)
        with pytest.raises(ValueError, match="Truncated"):
            view.project((383, 500, 393, 510))


def test_exact_five_quarters_keeps_fractional_source_edges_and_inverse_coordinates():
    items = spread(906)
    view, _ = choose_fallback(items, minimum=1.25)
    assert (view.left, view.top) == (125, 81)
    assert view.source_box == pytest.approx((100, 316.8, 1021.6, 835.2))
    assert view.project(items[0]["canvas"]) == (0, 543.5, 7.5, 551)
    assert view.project(items[1]["canvas"]) == (1000, 556, 1007.5, 563.5)
    encoded = normalized_boxes([view.project(r["canvas"]) for r in items])
    assert encoded.shape == (2, 4)
    assert (encoded[0] * 1152).tolist() == pytest.approx([3.75, 547.25, 7.5, 7.5])


def test_integer_output_origin_can_block_a_span_that_fits_continuously():
    items = [label((100.25, 540, 104, 546)), label((671, 550, 676.2, 556), 3)]
    # At 2x the origin must lie in [200.4, 200.5]. At 1.5x, 150 is feasible.
    fallback, trace = choose_fallback(items, minimum=1.5)
    assert trace[1:] == ((2.0, "no_window"), (1.5, "zoom"))
    assert fallback == NightView(1.5, 150, 162)


def test_vertical_and_right_edges_force_an_off_center_window():
    items = [label((570, 600, 576, 606)), label((1090, 880, 1100, 890), 6)]
    view, _ = choose_fallback(items, minimum=2)
    assert view == NightView(2, 1048, 628)
    assert view.project(items[1]["canvas"]) == (1132, 880, 1152, 900)


@pytest.mark.parametrize("cls", range(8))
def test_every_class_constrains_the_whole_view_before_filtering(cls):
    items = [label((572, 572, 580, 580), 5), label((101, 520, 102, 535), cls, 80)]
    view, _ = choose_fallback(items, minimum=1.25)
    assert view.scale == 1
    # The 1.5px-wide nontrigger box was filtered on the original canvas.
    items[1] = label((101, 520, 102.5, 535), cls, 80)
    view, _ = choose_fallback(items, minimum=1.25)
    assert view.scale == 2 and view.project(items[1]["canvas"]) == (0, 464, 3, 494)


def test_ratio_and_float_storage_boundaries_are_strict():
    trigger = label((100, 550, 106, 556), 5)
    ratio = label((500, 300, 502, 500), 2, 300)
    assert choose_fallback([trigger, ratio], minimum=1.25)[0].scale == 1
    subpixel = label((500, 530, 501.00000001, 542), 6, 90)
    view, reasons = choose_fallback([trigger, subpixel], minimum=2)
    assert view.scale == 1 and reasons[-1] == (2, "float32_filter")


def test_no_trigger_at_exact_area_boundary_or_in_other_classes():
    for items in ([], [label((100, 520, 110, 530), 5, 64)], [label((100, 520, 105, 525), 4)]):
        assert choose_fallback(items, minimum=1.25) == (NightView(), ((3, "no_tiny"),))
    with pytest.raises(ValueError):
        choose_fallback([label((10, 252, 20, 265), 8)], minimum=2)


@pytest.mark.parametrize("minimum", [1, 1.2, 4, True, float("nan")])
def test_reject_unsupported_lower_limit(minimum):
    with pytest.raises(ValueError):
        choose_fallback([], minimum=minimum)


@pytest.mark.parametrize("args", [(3, 1, 0), (2, -1, 0), (1.25, 289, 0), (1.5, 0, 325)])
def test_invalid_view_must_not_clip_silently(args):
    with pytest.raises(ValueError):
        NightView(*args)


@pytest.mark.parametrize("scale", [1, 1.25, 1.5, 2, 3])
def test_pixel_sampling_is_aligned_to_boxes_and_preserves_both_pads(scale):
    image = torch.full((3, 1152, 1152), 114, dtype=torch.uint8, device="cpu")
    x = torch.arange(1152, device="cpu")[None, :]
    y = torch.arange(648, device="cpu")[:, None]
    for i in range(3):
        image[i, 252:900] = ((31 * x + 43 * y + 51 * i) % 251).byte()
    snapshot = image.clone()
    view = NightView(scale, int(576 * (scale - 1)), int(324 * (scale - 1)))
    result = view.render(image)
    check_pixels(snapshot.numpy(), result.numpy(), view)
    if scale == 3:
        assert torch.equal(result, magnify(snapshot, (384, 468, 768, 684)))
    assert torch.equal(image, snapshot)
    result[0, 0, 0] = 1
    assert image[0, 0, 0].item() == 114


def test_centers_on_edges_are_excluded_and_a_zoom_can_gain_or_lose_support():
    assert centers((4, 260, 12, 268)) == [0, 1, 0]
    assert centers((0, 252, 32, 284)) == [12, 4, 1]
    gain = (100, 569, 103, 572)
    loss = (98.5, 571, 101.5, 574)
    far = label((560, 550, 570, 560), 6, 100)
    for box, expected in ((gain, (0, 1)), (loss, (1, 0))):
        view, _ = choose_fallback([label(box), far], minimum=2)
        assert view.scale == 2
        assert (sum(centers(box)), sum(centers(view.project(box)))) == expected


def test_a_net_gain_must_not_hide_existing_center_losses_or_filtered_labels():
    def row(name, a, b, loaded=True):
        return dict(
            image=name, raw_id=0,
            old=dict(effective=a, loaded=loaded), new=dict(effective=b, loaded=True),
        )

    rows = [
        row("a", [0, 0, 0], [4, 0, 0]),
        row("b", [1, 0, 0], [0, 0, 0]),
        row("c", [2, 0, 1], [0, 1, 0]),
        row("d", [0, 0, 0], [1, 0, 0], False),
    ]
    result = compare(rows, "old", "new")
    assert result["net_boxes"] == 1 and result["net_points"] == 2
    assert result["recovered"] == 2 and result["lost_all"] == 1
    assert result["from_filtered"] == result["from_no_center"] == 1
    assert result["retained_fewer"] == 1 and result["point_decrease"] == 3
    assert compare(rows, "old", "new", layer=0)["lost_all"] == 2
    with pytest.raises(ValueError, match="Repeated"):
        compare([*rows, rows[0]], "old", "new")
