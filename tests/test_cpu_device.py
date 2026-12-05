"""A call on device 'cpu' opens no GPU device. torch.compile of a GPU build of torch asks torch.cuda.is_available() while it compiles for the CPU, which opens /dev/kfd on ROCm, so such a call runs eagerly until the process has used the GPU.
The first test runs the compiled paths in a process of its own and reads its open files; with a CPU build of torch nothing there can open a GPU, and the tests after it, which stand in a GPU build by torch.version, are the ones that can fail."""
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import wobbler as wb  # noqa: E402
from wobbler import _compile, orbit  # noqa: E402

pytestmark = pytest.mark.torch_cpu

SEARCH_AND_FIT = """
import os
import numpy as np
import wobbler as wb
from wobbler import epoch_astrometry

rng = np.random.default_rng(0)
jd = np.sort(rng.uniform(*wb.WINDOWS["DR3"], 40))
theta = rng.uniform(0, 360, 40)
base = np.column_stack([np.ones(40), jd - jd[0]])
epoch_astrometry.grid_search(jd, theta, np.ones(40), base, rng.normal(size=(40, 1)), period_range=(300.0, 1000.0), floor=300.0, device="cpu")
scan = wb.Scan(jd=jd, psi=np.radians(theta), plx_factor=rng.uniform(-0.9, 0.9, 40), device="cpu")
wb.simulate_fit(scan, wb.Orbit(400.0, 0.3, 10.0, 1.0), 1.0, [1.0], 13.0, n_orient=4, device="cpu", seed=1)

opened = set()
for name in os.listdir("/proc/self/fd"):
    try:
        opened.add(os.readlink("/proc/self/fd/" + name))
    except OSError:
        pass
print(sorted(path for path in opened if path.startswith(("/dev/kfd", "/dev/nvidia", "/dev/dri"))))
"""


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="the open files of a process are read from /proc")
def test_a_compiled_search_and_fit_on_the_cpu_open_no_gpu_device(tmp_path):
    environment = dict(os.environ, WOBBLER_COMPILE="1", TORCHINDUCTOR_CACHE_DIR=str(tmp_path))
    run = subprocess.run([sys.executable, "-c", SEARCH_AND_FIT], env=environment, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.strip().splitlines()[-1] == "[]", f"GPU devices open after CPU calls: {run.stdout.strip()}"


def compiles_of_a_cpu_call(monkeypatch, hip, cuda, initialized):
    """The functions that torch.compile was asked for by one call of kepler on the CPU, under the stated build of torch."""
    asked = []

    def record(function, **options):
        asked.append(function.__name__)
        return function

    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch, "compile", record)
    monkeypatch.setattr(_compile, "_COMPILED", {})
    wb.set_compile(True)
    anomaly = orbit.kepler(np.array([0.5, 1.5]), 0.3, device="cpu").numpy()
    np.testing.assert_allclose(anomaly - 0.3 * np.sin(anomaly), [0.5, 1.5], rtol=0, atol=1e-12)
    return asked


@pytest.mark.parametrize("hip, cuda", [("7.2.0", None), (None, "12.8")])
def test_a_cpu_call_of_a_gpu_build_that_has_not_used_the_gpu_is_not_compiled(monkeypatch, hip, cuda):
    assert compiles_of_a_cpu_call(monkeypatch, hip, cuda, initialized=False) == []


@pytest.mark.parametrize("hip, cuda, initialized", [(None, None, False), ("7.2.0", None, True)])
def test_a_cpu_call_is_compiled_on_a_cpu_build_and_once_the_process_has_used_the_gpu(monkeypatch, hip, cuda, initialized):
    assert compiles_of_a_cpu_call(monkeypatch, hip, cuda, initialized) == ["_danby"]
