"""The Kepler iteration of CPU tensors outside torch.compile works on a block of elements at a time into buffers that it uses again. It gives the anomalies of the plain eager iteration, keeps gradients, and is the path of an eager CPU call.
Test functions: the cases are the shapes that the cutting into blocks has to get right."""
import numpy as np
import pytest
import torch

import wobbler as wb
from wobbler import orbit

pytestmark = pytest.mark.torch_cpu


def danby_inputs(mean_shape, ecc_shape, seed=0):
    rng = np.random.default_rng(seed)
    mean = torch.as_tensor(rng.uniform(-20, 20, mean_shape))
    e = torch.as_tensor(rng.uniform(0, orbit.DANBY_ECC_LIMIT, ecc_shape)).broadcast_to(mean.shape)
    wrapped = torch.remainder(mean, orbit.TWO_PI)
    return wrapped + 0.85 * e * torch.sign(torch.sin(wrapped)), e, wrapped


SHAPES = [((), ()), ((0,), (0,)), ((1,), (1,)), ((100,), ()), ((100,), (100,)), ((7, 11), (7, 1)), ((3, 5, 11), (1, 5, 1)), ((2, 3, 40), (3, 1)), ((23, 2), (2,))]


@pytest.mark.parametrize("mean_shape, ecc_shape", SHAPES)
@pytest.mark.parametrize("block", [1, 7, 16, 1000])
def test_the_iteration_in_blocks_gives_the_anomalies_of_the_plain_one(monkeypatch, mean_shape, ecc_shape, block):
    monkeypatch.setattr(orbit, "CPU_BLOCK", block)
    anomaly, e, wrapped = danby_inputs(mean_shape, ecc_shape)
    before = anomaly.clone()
    got = orbit._danby_in_blocks(anomaly, e, wrapped)
    assert got.shape == anomaly.shape and got.dtype == anomaly.dtype
    torch.testing.assert_close(got, orbit._danby(anomaly, e, wrapped), rtol=0, atol=1e-12)
    torch.testing.assert_close(anomaly, before, rtol=0, atol=0)  # the input is not written to


def test_the_blocks_of_a_tensor_cover_it_once_and_are_views(monkeypatch):
    tensor = torch.zeros(3, 5, 11)
    sizes = []
    for (piece,) in orbit._blocks([tensor], 20):
        piece += 1
        sizes.append(piece.numel())
    assert max(sizes) <= 20 and sum(sizes) == tensor.numel()
    torch.testing.assert_close(tensor, torch.ones(3, 5, 11))


def test_an_eager_call_on_the_cpu_takes_the_blocks(monkeypatch):
    cut = []
    real = orbit._blocks

    def recorded(tensors, size):
        cut.append(tensors[0].numel())
        return real(tensors, size)

    monkeypatch.setattr(orbit, "_blocks", recorded)
    wb.set_compile(False)
    mean = np.linspace(-9, 9, 50)
    anomaly = orbit.kepler(mean, 0.3, device="cpu").numpy()
    np.testing.assert_allclose(anomaly - 0.3 * np.sin(anomaly), mean, rtol=0, atol=1e-12)
    assert cut and cut[0] == 50


def test_a_gradient_passes_through_an_eager_cpu_call():
    wb.set_compile(False)
    mean = torch.tensor([0.4, 2.0, 5.0], dtype=torch.float64, requires_grad=True)
    anomaly = orbit.kepler(mean, 0.3, device="cpu")
    anomaly.sum().backward()
    torch.testing.assert_close(mean.grad, 1 / (1 - 0.3 * torch.cos(anomaly.detach())), rtol=1e-12, atol=0)
