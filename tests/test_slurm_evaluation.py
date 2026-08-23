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


@pytest.mark.parametrize(("dataset", "path"), TEMPLATES.items())
def test_evaluation_slurm_template_has_valid_shell_syntax(dataset, path):
    del dataset
    result = subprocess.run(
        ["bash", "-n", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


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
