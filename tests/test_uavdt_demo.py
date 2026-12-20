import numpy as np
import pytest

from trajectory.run_uavdt_study import run_study
from trajectory.uavdt_demo import (
    _summarize,
    box_iou,
    load_mot_track,
    make_dropout_mask,
)


def test_load_mot_track_keeps_timeline_and_marks_ignored_boxes(tmp_path):
    annotation_path = tmp_path / "M0703_gt.txt"
    annotation_path.write_text(
        "1,7,10,20,30,40,1,-1,-1\n"
        "2,7,11,21,30,40,0,-1,-1\n"
        "4,7,13,23,30,40,1,-1,-1\n",
        encoding="utf-8",
    )

    frames, boxes, valid = load_mot_track(annotation_path, target_id=7)

    np.testing.assert_array_equal(frames, [1, 2, 3, 4])
    np.testing.assert_array_equal(valid, [True, False, False, True])
    np.testing.assert_allclose(boxes[[0, 3]], [[10, 20, 30, 40], [13, 23, 30, 40]])
    assert np.isnan(boxes[1:3]).all()


def test_load_mot_track_rejects_duplicate_valid_frame(tmp_path):
    annotation_path = tmp_path / "duplicate.txt"
    annotation_path.write_text(
        "1,7,10,20,30,40,1,-1,-1\n"
        "1,7,11,21,30,40,1,-1,-1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate valid annotations"):
        load_mot_track(annotation_path, target_id=7)


@pytest.mark.parametrize("mode", ["random", "bursty"])
def test_dropout_masks_are_reproducible_and_keep_initial_frame(mode):
    first = make_dropout_mask(683, mode, 0.3, seed=42)
    second = make_dropout_mask(683, mode, 0.3, seed=42)

    np.testing.assert_array_equal(first, second)
    assert not first[0]
    assert first.any()


def test_box_iou_for_equal_and_disjoint_boxes():
    box = np.array([10.0, 20.0, 30.0, 40.0])

    assert box_iou(box, box) == 1.0
    assert box_iou(box, np.array([100.0, 20.0, 30.0, 40.0])) == 0.0


def test_observed_only_baseline_has_no_dropped_frame_metrics():
    boxes = np.array(
        [[10.0, 20.0, 30.0, 40.0], [12.0, 20.0, 30.0, 40.0], [14.0, 20.0, 30.0, 40.0]]
    )
    missing = np.array([False, True, False])

    metrics = _summarize(boxes, boxes, np.ones(3, dtype=bool), missing, observed_only=True)

    assert np.isnan(metrics["center_rmse_px_dropped"])
    assert metrics["center_rmse_px_all"] == 0.0
    assert metrics["center_rmse_px_observed"] == 0.0


def test_multi_track_study_writes_aggregated_summary(tmp_path):
    annotation_path = tmp_path / "M0703_gt.txt"
    annotation_path.write_text(
        "".join(
            f"{frame},7,{10 + frame},20,30,40,1,-1,-1\n"
            for frame in range(1, 9)
        ),
        encoding="utf-8",
    )

    runs, summary = run_study(
        annotation_path,
        tmp_path,
        tmp_path / "study",
        target_ids=[7],
        seeds=[42],
    )

    assert len(runs) == 8
    assert len(summary) == 8
    assert (tmp_path / "study" / "all_runs.csv").is_file()
    assert (tmp_path / "study" / "summary.csv").is_file()
