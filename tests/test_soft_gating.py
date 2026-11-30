import torch

from training.train_cbm import HierarchicalCBMHead


def test_gate_floor_applies_without_clamp():
    head = HierarchicalCBMHead(
        input_dim=2,
        num_labels=2,
        concept_to_region=[0, 0],
        num_regions=1,
        gate_floor=0.1,
        gate_temperature=1.0,
    )
    with torch.no_grad():
        head.region_head.weight.zero_()
        head.region_head.bias.zero_()  # sigmoid(0)=0.5 -> floor => 0.55
        head.label_head.weight.copy_(torch.eye(2))

    x = torch.tensor([[1.0, 1.0]])
    label_logits, _region_logits, region_probs = head(x, region_targets=None, clamp_regions=False)
    assert torch.allclose(region_probs, torch.tensor([[0.55]]), atol=1e-6)
    # gated_x should be 0.55 * x, and label_head is identity
    assert torch.allclose(label_logits, torch.tensor([[0.55, 0.55]]), atol=1e-6)


def test_clamp_still_zeroes_even_with_floor():
    head = HierarchicalCBMHead(
        input_dim=2,
        num_labels=2,
        concept_to_region=[0, 0],
        num_regions=1,
        gate_floor=0.1,
    )
    with torch.no_grad():
        head.region_head.weight.zero_()
        head.region_head.bias.zero_()
        head.label_head.weight.copy_(torch.eye(2))

    x = torch.tensor([[1.0, 1.0]])
    region_targets = torch.tensor([[0.0]])
    label_logits, _region_logits, region_probs = head(x, region_targets=region_targets, clamp_regions=True)
    assert torch.allclose(region_probs, torch.tensor([[0.0]]), atol=1e-6)
    assert torch.allclose(label_logits, torch.tensor([[0.0, 0.0]]), atol=1e-6)

