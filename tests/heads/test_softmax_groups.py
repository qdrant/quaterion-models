import torch

from quaterion_models.heads import SoftmaxEmbeddingsHead


def test_softmax_normalizes_each_group_for_batched_sequences():
    head = SoftmaxEmbeddingsHead(
        output_groups=2, output_size_per_group=3, input_embedding_size=2
    )
    with torch.no_grad():
        head.projection_layer.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 0.0],
                    [-1.0, 0.0],
                    [0.0, -1.0],
                    [0.0, 0.0],
                ]
            )
        )
        head.projection_layer.bias.zero_()

    inputs = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[-1.0, 0.0], [0.0, -2.0]]])
    output = head(inputs)
    assert output.shape == (2, 2, 6)
    result = output.reshape(2, 2, 2, 3)
    logits = torch.stack(
        (inputs[..., 0], inputs[..., 1], torch.zeros_like(inputs[..., 0])), dim=-1
    )

    assert torch.allclose(result[..., 0, :], torch.softmax(logits, dim=-1))
    assert torch.allclose(result[..., 1, :], torch.softmax(-logits, dim=-1))
