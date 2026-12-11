#!/usr/bin/env python
"""第 4 章：损失耦合、SigLIP 分块等价性、三类视觉塔输出形状。

无需下载权重。损失用人工 logits；视觉塔用显式小配置随机初始化。
验证公式和接口，不测预训练模型能力，不复现完整训练流程。
"""

import torch
import torch.nn.functional as F
import transformers
from transformers import (
    CLIPVisionConfig, CLIPVisionModel,
    SiglipVisionConfig, SiglipVisionModel,
    Dinov2Config, Dinov2Model,
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def clip_loss(logits):
    labels = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def sigmoid_loss(logits):
    labels = torch.eye(logits.shape[0], device=logits.device, dtype=logits.dtype)
    signs = labels * 2 - 1
    # 原始 SigLIP：对所有 pairs 求和，再除以图文对数 N，而非 N*N。
    return F.softplus(-signs * logits).sum() / logits.shape[0]


def loss_coupling():
    print("A) 只改负 pair logit[0,1]，观察正 pair logit[0,0] 的梯度")
    for negative in [-1.0, 3.0]:
        for name, loss_fn in [("CLIP", clip_loss), ("SigLIP", sigmoid_loss)]:
            logits = torch.tensor([[2.0, negative], [-1.0, 2.0]],
                                  device=DEVICE, dtype=torch.float64, requires_grad=True)
            loss = loss_fn(logits)
            grad, = torch.autograd.grad(loss, logits)
            print(f"negative={negative:4.1f} {name:6} loss={loss.item():.6f} "
                  f"grad_positive={grad[0, 0].item():.6f}")
            if name == "SigLIP":
                expected = (torch.sigmoid(logits.detach()[0, 0]) - 1) / 2
                torch.testing.assert_close(grad[0, 0], expected)


def chunk_equivalence():
    print("\nB) SigLIP 按列分块，与完整矩阵和 BCEWithLogits 对照")
    logits = torch.randn(4, 4, device=DEVICE, dtype=torch.float64, requires_grad=True)
    labels = torch.eye(4, device=DEVICE, dtype=torch.float64)
    full = sigmoid_loss(logits)
    independent = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum") / 4
    chunked = sum(F.softplus(-(2 * labels[:, j:j+2] - 1) * logits[:, j:j+2]).sum()
                  for j in range(0, 4, 2)) / 4
    full_grad, = torch.autograd.grad(full, logits, retain_graph=True)
    chunk_grad, = torch.autograd.grad(chunked, logits)
    torch.testing.assert_close(full, independent, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(full, chunked, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(full_grad, chunk_grad, rtol=1e-12, atol=1e-12)
    print(f"full_loss={full.item():.8f} chunked_loss={chunked.item():.8f}")
    print(f"loss_diff={abs(full.item()-chunked.item()):.3e} "
          f"gradient_max_diff={(full_grad-chunk_grad).abs().max().item():.3e}")
    print("只是验证加法可分块；保留全部 autograd 图的写法不保证训练峰值显存下降。")


def output_shapes():
    print("\nC) 随机初始化的小视觉塔：image=32×32, patch=8, hidden=64, layers=2")
    shared = dict(image_size=32, patch_size=8, hidden_size=64,
                  num_hidden_layers=2, num_attention_heads=4)
    models = [
        ("CLIP", CLIPVisionModel(CLIPVisionConfig(**shared, intermediate_size=128)), 17),
        ("SigLIP", SiglipVisionModel(SiglipVisionConfig(**shared, intermediate_size=128)), 16),
        ("DINOv2", Dinov2Model(Dinov2Config(**shared, mlp_ratio=2)), 17),
    ]
    pixels = torch.randn(1, 3, 32, 32, device=DEVICE)
    for name, model, count in models:
        model = model.to(DEVICE).eval()
        with torch.inference_mode():
            out = model(pixels, output_hidden_states=True)
        assert tuple(out.last_hidden_state.shape) == (1, count, 64)
        assert tuple(out.pooler_output.shape) == (1, 64)
        assert len(out.hidden_states) == 3
        assert torch.isfinite(out.last_hidden_state).all()
        patches = out.last_hidden_state if name == "SigLIP" else out.last_hidden_state[:, 1:]
        assert tuple(patches.shape) == (1, 16, 64)
        print(f"{name:6} sequence={tuple(out.last_hidden_state.shape)} "
              f"pooled={tuple(out.pooler_output.shape)} patches={tuple(patches.shape)}")
    print("形状检查全部通过；随机权重没有图文对齐或视觉识别能力，EVA 未做前向实验。")


def main():
    torch.manual_seed(4)
    print(f"device={DEVICE}, torch={torch.__version__}, transformers={transformers.__version__}")
    loss_coupling()
    chunk_equivalence()
    output_shapes()


if __name__ == "__main__":
    main()
