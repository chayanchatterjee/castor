import importlib.util
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from castor_gw.cli.train import build_parser, main


def test_training_cli_defaults_to_mixed_paper_workflow():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--pregen-dir",
            "/datasets/pregen",
            "--ml4gw-data-dir",
            "/datasets/background",
        ]
    )

    assert args.pregenerated_only is False
    assert args.max_epochs == 500
    assert args.steps_per_epoch == 50
    assert args.seed == 2026
    assert args.frame_weight == 0.3
    assert args.frame_sigma_tokens == 1.5
    assert args.no_ema is False
    assert args.no_input_instance_norm is False


def test_pregenerated_only_is_explicit_ablation():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--pregen-dir",
            "/datasets/pregen",
            "--pregenerated-only",
        ]
    )

    assert args.pregenerated_only is True
    assert args.ml4gw_data_dir is None


def test_package_registers_castor_train_entry_point():
    repository = Path(__file__).parents[1]
    with open(repository / "pyproject.toml", "rb") as stream:
        project = tomllib.load(stream)["project"]

    assert project["scripts"]["castor-train"] == "castor_gw.cli.train:main"
    assert project["scripts"]["castor-eval"] == "castor_gw.cli.evaluate:main"


@pytest.mark.skipif(
    importlib.util.find_spec("ml4gw") is not None,
    reason="This check applies only when the training extra is absent.",
)
def test_standard_cli_fails_early_with_training_extra_guidance(
    tmp_path,
    capsys,
):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--pregen-dir",
                str(tmp_path),
                "--ml4gw-data-dir",
                str(tmp_path),
                "--device",
                "cpu",
            ]
        )

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert 'pip install "castor-gw[training]"' in captured.err
    assert "enable_nested_tensor" not in captured.err
