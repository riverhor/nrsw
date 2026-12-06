"""Exercise the packaged Space modules outside the installed nrsw package."""
import subprocess
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    output = tmp_path_factory.mktemp("space-check") / "space"
    subprocess.run([sys.executable, str(REPO / "deploy/space/stage.py"),
                    "--detector", str(REPO / "examples/idspace/detector"),
                    "--output", str(output)], check=True)
    return output


def run_staged(output, code):
    # The isolated interpreter cannot inherit the checkout through PYTHONPATH.
    launch = "import sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd()))\n"
    subprocess.run([sys.executable, "-I", "-c", launch + code], cwd=output, check=True)


def test_stages_entire_package_and_registers_cli(staged):
    source = REPO / "src/nrsw"
    staged_package = staged / "nrsw"
    expected = {p.relative_to(source): p.read_bytes() for p in source.rglob("*.py")}
    actual = {p.relative_to(staged_package): p.read_bytes() for p in staged_package.rglob("*.py")}
    assert actual == expected
    run_staged(staged, """
import argparse
from contextlib import redirect_stdout
from io import StringIO
from nrsw import cli
assert Path(cli.__file__).resolve().parent == Path.cwd() / "nrsw"
parser = cli.build_parser()
commands = next(a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction))
assert {"extract-photographs", "fit-photographs"} <= commands.keys()
for command in commands:
    with redirect_stdout(StringIO()) as help_text:
        try:
            parser.parse_args([command, "--help"])
        except SystemExit as e:
            assert e.code == 0
        else:
            raise AssertionError(command)
    assert "--help" in help_text.getvalue()
""")


def test_staged_measurement_operators(staged):
    pytest.importorskip("scipy")
    pytest.importorskip("cv2")
    run_staged(staged, """
import importlib
import numpy as np
from nrsw.measurements import extract_field_measurements
for module in ("colour", "compression", "exterior", "glyph", "noise"):
    operator = importlib.import_module("nrsw._field_measurements." + module)
    assert Path(operator.__file__).resolve().parent == Path.cwd() / "nrsw/_field_measurements"
image = np.full((100, 150, 3), 100, dtype=np.uint8)
corners = [[16, 16], [135, 16], [135, 79], [16, 79]]
pack = extract_field_measurements(image, corners, (120, 64), [[2, 2, 48, 32]])
assert {k: v.shape for k, v in pack.values.items()} == {"colour": (1, 5), "clone": (1, 8), "noise": (1, 20)}
""")
