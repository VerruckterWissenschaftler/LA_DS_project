import numpy as np
from scipy.io import savemat

from detrac_test import load_target_track, solve_track
from kf_vs_qr import (
    _box_iou,
    _draw_box,
    _estimate_boxes,
    _make_observations,
    _metrics,
    _track_arrays,
    run_experiment,
)
from plot_kf_qr_errors import plot_errors
from summary_iou_error import plot_summary


def test_runner_iou_uses_center_coordinates():
    first = np.array([10.0, 10.0, 8.0, 8.0])
    second = np.array([14.0, 10.0, 12.0, 8.0])

    np.testing.assert_allclose(_box_iou(first, second), 3 / 7)


def test_video_overlay_draws_box_around_its_center():
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    color = (10, 20, 30)

    _draw_box(image, np.array([30.0, 40.0, 10.0, 8.0]), color, "")

    np.testing.assert_array_equal(image[36, 25], color)


def test_track_arrays_preserves_unannotated_frames():
    frames, boxes, valid = _track_arrays(
        {
            10: (20.0, 30.0, 12.0, 8.0),
            12: (22.0, 31.0, 12.0, 8.0),
        }
    )

    np.testing.assert_array_equal(frames, [10, 11, 12])
    np.testing.assert_array_equal(valid, [True, False, True])
    assert np.isnan(boxes[1]).all()


def test_mat_loader_maps_one_based_targets_and_skips_zero_sized_boxes(tmp_path):
    annotation_path = tmp_path / "sequence.mat"
    savemat(
        annotation_path,
        {
            "gtInfo": {
                "X": np.array([[10.5, 40.0], [0.0, 42.0], [12.5, 44.0]]),
                "Y": np.array([[20.0, 50.0], [0.0, 52.0], [22.0, 54.0]]),
                "W": np.array([[8.0, 6.0], [0.0, 6.0], [10.0, 6.0]]),
                "H": np.array([[4.0, 5.0], [0.0, 5.0], [6.0, 5.0]]),
                "frameNums": np.array([3, 4, 5]),
            }
        },
    )

    assert load_target_track(annotation_path, 1) == {
        3: (10.5, 20.0, 8.0, 4.0),
        5: (12.5, 22.0, 10.0, 6.0),
    }
    assert load_target_track(annotation_path, 2) == {
        3: (40.0, 50.0, 6.0, 5.0),
        4: (42.0, 52.0, 6.0, 5.0),
        5: (44.0, 54.0, 6.0, 5.0),
    }


def test_single_track_demo_uses_block_cholesky_with_a_missing_measurement():
    states, frames = solve_track(
        {
            1: (20.0, 30.0, 12.0, 8.0),
            2: (22.0, 31.0, 12.0, 8.0),
            3: (24.0, 32.0, 12.0, 8.0),
        },
        gap={2},
        sigma=2.0,
        qc=np.diag([20.0, 20.0]),
        column=slice(0, 2),
    )

    assert frames == [1, 2, 3]
    assert states.shape == (3, 4)
    assert np.isfinite(states).all()


def test_observations_are_reproducible_and_share_one_mask():
    truth = np.tile([20.0, 30.0, 12.0, 8.0], (20, 1))
    valid = np.ones(20, dtype=bool)

    first, observed = _make_observations(
        truth, valid, "bursty", 42, 2.0, 0.3, 4.0
    )
    second, observed_again = _make_observations(
        truth, valid, "bursty", 42, 2.0, 0.3, 4.0
    )

    np.testing.assert_array_equal(observed, observed_again)
    np.testing.assert_allclose(first, second, equal_nan=True)
    assert observed[0]
    assert np.isnan(first[~observed]).all()


def test_offline_estimators_match_on_the_same_noisy_missing_boxes():
    frame_count = 24
    truth = np.column_stack(
        (
            100 + 2 * np.arange(frame_count),
            80 + np.arange(frame_count),
            np.full(frame_count, 30.0),
            np.full(frame_count, 18.0),
        )
    )
    valid = np.ones(frame_count, dtype=bool)
    observations, observed = _make_observations(
        truth, valid, "random", 7, 3.0, 0.25, 4.0
    )
    estimates, _ = _estimate_boxes(
        observations,
        np.full(frame_count - 1, 1 / 25),
        sigma=3.0,
        process_density=50.0,
        initial_velocity_std=50.0,
    )

    np.testing.assert_allclose(
        estimates["Block Cholesky"],
        estimates["Dense QR"],
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        estimates["Block Cholesky"],
        estimates["RTS smoother"],
        rtol=1e-6,
        atol=1e-6,
    )
    assert np.isfinite(estimates["Causal Kalman"]).all()
    metrics = _metrics(truth, estimates["Block Cholesky"], valid, observed)
    assert metrics["dropped_valid_frames"] == int((~observed).sum())
    assert np.isfinite(metrics["center_rmse_px_dropped"])


def test_dense_qr_reference_can_be_excluded_for_long_tracks():
    observations = np.tile([20.0, 30.0, 12.0, 8.0], (10, 1))

    estimates, _ = _estimate_boxes(
        observations,
        np.full(9, 1 / 25),
        sigma=2.0,
        process_density=20.0,
        initial_velocity_std=50.0,
        include_dense_qr=False,
    )

    assert set(estimates) == {"Block Cholesky", "RTS smoother", "Causal Kalman"}


def test_runner_writes_per_run_and_per_frame_results(tmp_path):
    annotation_path = tmp_path / "sequence.xml"
    annotation_path.write_text(
        "<sequence>"
        + "".join(
            f"<frame num='{frame}'><target id='1'><box left='{100 + frame}' top='20' "
            "width='30' height='18'/></target></frame>"
            for frame in range(1, 9)
        )
        + "</sequence>",
        encoding="utf-8",
    )
    output_dir = tmp_path / "results"

    runs, summary = run_experiment(
        xml_path=annotation_path,
        image_dir=tmp_path,
        output_dir=output_dir,
        target_ids=[1],
        seeds=[12],
        modes=["random"],
    )

    assert len(runs) == 4
    assert len(summary) == 4
    assert (output_dir / "per_run_results.csv").is_file()
    assert (output_dir / "per_frame_results.csv").is_file()
    assert (output_dir / "summary.csv").is_file()
    assert plot_errors(
        output_dir / "per_frame_results.csv", 1, "random", 12
    ).is_file()
    assert plot_summary(output_dir / "per_run_results.csv").is_file()
