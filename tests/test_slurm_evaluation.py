import subprocess
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).parents[1]
SLURM_DIRECTORY = REPOSITORY / "scripts" / "slurm"
TEMPLATES = {
    "ds3_fg": SLURM_DIRECTORY / "evaluate_castor_ds3_fg.slurm",
    "ds3_bg": SLURM_DIRECTORY / "evaluate_castor_ds3_bg.slurm",
    "ds4_fg": SLURM_DIRECTORY / "evaluate_castor_ds4_fg.slurm",
    "ds4_bg": SLURM_DIRECTORY / "evaluate_castor_ds4_bg.slurm",
}
ALL_TEMPLATES = tuple(sorted(SLURM_DIRECTORY.glob("*.slurm")))


@pytest.mark.parametrize("path", ALL_TEMPLATES)
def test_slurm_template_has_valid_shell_syntax(path):
    result = subprocess.run(
        ["bash", "-n", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("path", ALL_TEMPLATES)
def test_slurm_template_requires_portable_cluster_configuration(path):
    source = path.read_text()

    assert "CASTOR_REPOSITORY:?" in source
    assert "CASTOR_CONTAINER:?" in source
    assert "CASTOR_BIND_PATHS" in source


@pytest.mark.parametrize("path", ALL_TEMPLATES)
def test_slurm_templates_exclude_absolute_cluster_defaults(path):
    source = path.read_text()

    assert ":-/" not in source
    assert "--bind /" not in source


@pytest.mark.parametrize(("dataset", "path"), TEMPLATES.items())
def test_evaluation_slurm_template_preserves_validated_settings(dataset, path):
    source = path.read_text()
    required = (
        "python3 -m castor_gw.cli.evaluate",
        f"debug_white_{dataset}_20Hz.hdf",
        f"output_triggers_CASTOR_{dataset}.hdf",
        f"zero_lag_embeddings_CASTOR_{dataset}.hdf",
        '--weights raw',
        '--no-input-instance-norm',
        '--scale 32.0',
        '--score-threshold 2.0',
        '--cluster-threshold 0.35',
        '--num-timeslides 0',
        '--timeslide-step 5.0',
        '--seed 2026',
        '--device cuda',
        '--force',
    )
    for expected in required:
        assert expected in source

    assert "CASTOR_CHECKPOINT:?" in source
    assert "CASTOR_RESULTS_DIRECTORY:?" in source
