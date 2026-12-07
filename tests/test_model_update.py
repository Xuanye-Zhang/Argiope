import torch

from core.model_update import ModelUpdate


def test_model_update_clones_moves_and_digests_deterministically():
    source = torch.tensor([1.0, 2.0], requires_grad=True)
    update = ModelUpdate(7, 3, {"weight": source}, 12)
    assert not update.state_dict["weight"].requires_grad
    assert update.digest() == update.digest()

    clone = update.clone()
    clone.state_dict["weight"].add_(1)
    assert torch.equal(update.state_dict["weight"], torch.tensor([1.0, 2.0]))
    assert clone.to("cpu").state_dict["weight"].device.type == "cpu"
