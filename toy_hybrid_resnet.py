"""Toy check of the nncf_hybrid flow on ResNet18 (CPU, random weights).

1. ``nncf.quantize`` the first half (conv1, layer1, layer2), everything else ignored.
2. ``nncf.compress_weights`` (INT4 + scale estimation: data-aware) the second half (layer3, layer4, fc) on top.
3. Assert WC's activation statistics come from the fake-quantized model, not the FP one.

    env/bin/python toy_hybrid_resnet.py
"""

import copy
import re

import nncf
import torch
import torchvision
from nncf import CompressWeightsMode
from nncf.quantization.algorithms.weight_compression.algorithm import WeightCompression

from pi05_nncf_wc_libero import compress, scope_ignored

FIRST_RE = r"^(conv1|layer1\.|layer2\.)"
SECOND_RE = r"^(layer3\.|layer4\.|fc)"

captured = {}
_get_stats = WeightCompression._get_statistics_for_weights_compression  # noqa: SLF001


def _spy(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
    stats = _get_stats(self, *args, **kwargs)
    captured.update(stats)
    return stats


WeightCompression._get_statistics_for_weights_compression = _spy  # noqa: SLF001


def fc_input_means(model: torch.nn.Module, calib: list[torch.Tensor]) -> torch.Tensor:
    """Per sample: fc input reduced over the batch axis, like WC's mean statistic."""
    means = []
    h = model.fc.register_forward_hook(lambda _m, i, _o: means.append(i[0].mean(0)))
    with torch.no_grad():
        for x in calib:
            model(x)
    h.remove()
    return torch.stack(means)


def main() -> None:
    torch.manual_seed(0)
    fp = torchvision.models.resnet18().eval()
    calib = [torch.randn(2, 3, 64, 64) for _ in range(8)]
    fp_means = fc_input_means(fp, calib)

    # 1. PTQ first half; scope_ignored wraps in place, so copy to keep `fp` FP.
    wrapped, ignored = scope_ignored(copy.deepcopy(fp), calib[0], FIRST_RE, weighted_only=False)
    q = nncf.quantize(wrapped.model, nncf.Dataset(calib), subset_size=len(calib), ignored_scope=ignored)
    q_means = fc_input_means(q, calib)

    # 2. WC second half on top of the quantized model.
    model, ignored = scope_ignored(q, calib[0], SECOND_RE)
    out = compress(
        model, calib, mode=CompressWeightsMode.INT4_SYM, group_size=64, scale_estimation=True, all_layers=True,
        ignored_scope=ignored,
    )

    # 3. Statistics come from the quantized model.
    fc = [n for n in captured if "fc" in n]
    assert len(fc) == 1, sorted(captured)
    wc_means = torch.stack([m.data for m in captured[fc[0]].mean_values])
    d_q, d_fp = (wc_means - q_means).abs().max().item(), (wc_means - fp_means).abs().max().item()
    print(f"WC stats vs quantized model: {d_q:.2e}, vs FP model: {d_fp:.2e} ({len(captured)} nodes with stats)")
    assert d_q < 1e-5, d_q
    assert d_fp > 1e-3, d_fp

    # Sanity: first half float (+ FQ hooks), second half compressed.
    for name, p in out.named_parameters():
        if name.endswith(".weight") and p.dim() > 1:
            compressed = p.dtype == torch.uint8
            assert compressed == bool(re.match(SECOND_RE, name)), (name, p.dtype)
    print("OK")


if __name__ == "__main__":
    main()
