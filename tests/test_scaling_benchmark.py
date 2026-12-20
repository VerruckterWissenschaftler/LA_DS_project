from trajectory.scaling_benchmark import run_benchmark


def test_benchmark_writes_scaling_and_dtype_results(tmp_path):
    scaling, dtypes = run_benchmark(
        tmp_path,
        lengths=[8, 12],
        dense_max_frames=8,
        condition_frames=8,
    )

    assert {row["method"] for row in scaling} == {
        "Block Cholesky",
        "RTS smoother",
        "Dense QR",
    }
    assert {row["frames"] for row in scaling} == {8, 12}
    assert {row["dtype"] for row in dtypes} >= {"float16", "float32", "float64"}
    assert (tmp_path / "scaling.csv").is_file()
    assert (tmp_path / "dtype_conditioning.csv").is_file()
