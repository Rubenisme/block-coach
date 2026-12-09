import cv2
import pytest

from blockcoach.vision.video import frame_at, observe_image
from fixtures import RAW, VIDEO, load_position, needs_video


@pytest.mark.parametrize("name", ["block-solver1", "block-solver2"])
def test_screenshot_recognition(name):
    board, tray = load_position(f"{name}.txt")
    obs = observe_image(cv2.imread(str(RAW / f"{name}.jpeg")))
    assert obs.board == board
    assert obs.tray == tray
    assert all(s.state == "active" for s in obs.slots)


@needs_video
def test_first_video_frame_matches_screenshot():
    board, tray = load_position("block-solver2.txt")
    img = frame_at(str(VIDEO), 0.0)
    obs = observe_image(img)
    assert obs.board == board
    assert obs.tray == tray


def test_score_display_is_read():
    import cv2
    from blockcoach.review.run import IMAGE_MAX_WIDTH
    from blockcoach.vision.grid import detect_geometry
    from blockcoach.vision.score import read_score
    for name, want in (("block-solver1.jpeg", 1050), ("block-solver2.jpeg", 1605)):
        img = cv2.imread(str(RAW / name))
        s = IMAGE_MAX_WIDTH / img.shape[1]
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        assert read_score(img, detect_geometry(img)) == want


@needs_video
def test_score_display_is_read_in_video():
    from blockcoach.vision.grid import detect_geometry
    from blockcoach.vision.score import read_score
    for t, want in ((1.0, 1605), (70.0, 1969)):
        img = frame_at(str(VIDEO), t)
        assert read_score(img, detect_geometry(img)) == want
