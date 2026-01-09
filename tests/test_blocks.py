import torch

from lfm.blocks import FeedForward, GatedConvBlock, RMSNorm, swiglu


def test_rmsnorm_scales():
    x = torch.tensor([[1.0, 2.0, 3.0]])
    norm = RMSNorm(3, eps=0.0)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.0, 1.0, 1.0]))
    out = norm(x)
    expected = x / torch.sqrt((x**2).mean(dim=-1, keepdim=True))
    torch.testing.assert_close(out, expected)


def test_swiglu():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    out = swiglu(x)
    expected = torch.nn.functional.silu(x[:, :2]) * x[:, 2:]
    torch.testing.assert_close(out, expected)


def test_feedforward_shape():
    ff = FeedForward(4, 6)
    x = torch.randn(2, 3, 4)
    out = ff(x)
    assert out.shape == x.shape


def test_gated_conv_block_residual():
    block = GatedConvBlock(4, 3)
    with torch.no_grad():
        block.input_linear.weight.zero_()
        block.input_linear.bias.zero_()
        block.conv.weight.zero_()
        block.conv.bias.zero_()
        block.output_linear.weight.zero_()
        block.output_linear.bias.zero_()
    x = torch.randn(2, 5, 4)
    out = block(x)
    torch.testing.assert_close(out, x)
