from types import SimpleNamespace

import torch

from scgen.civae.model import CIVAE, compatible, valence_class


def test_composition_constraints():
    assert valence_class(((26, 1), (28, 1))) == 0
    assert valence_class(((11, 1), (17, 1))) == 1
    assert valence_class(((11, 3), (17, 1))) == 2
    assert compatible(225, (4, 4))
    assert not compatible(225, (1, 1))


def test_symmetry_and_valence_training_loss():
    model = CIVAE()
    batch = SimpleNamespace(
        sg=torch.tensor([224]),
        system=torch.tensor([6]),
        vcls=torch.tensor([1]),
        species=torch.tensor([[11, 17, 0, 0, 0, 0, 0]]),
        counts_conv=torch.tensor([[4, 4, 0, 0, 0, 0, 0]]),
        conv_lengths=torch.full((1, 3), 5.64),
        conv_angles=torch.full((1, 3), 90.0),
        num_atoms_conv=torch.tensor([8]),
    )
    total, metrics = model.loss(batch, 0.01, dict(lattice_nll=10.0, type=1.0, count=1.0, sp=5.0))
    assert torch.isfinite(total)
    assert metrics["mask_violations"] == 0
    total.backward()
    for head in (model.sg_out, model.type_out, model.count_out[-1], model.fc_lattice[-1]):
        assert torch.isfinite(head.weight.grad).all()
        assert head.weight.grad.abs().sum() > 0
