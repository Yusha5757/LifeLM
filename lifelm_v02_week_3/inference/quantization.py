import torch
from torch import nn
from torch.ao.quantization import (
    quantize_dynamic,
    per_channel_dynamic_qconfig
)
import copy
from pathlib import Path

def quantize_linear_dynamic(linear):

    container = nn.Sequential(linear)

    quantized_container = quantize_dynamic(
        container,
        qconfig_spec={
            nn.Linear: per_channel_dynamic_qconfig
        },
        inplace=False
    )

    return quantized_container[0]


def quantize_weights_per_channel(weights):

    weights = weights.detach().float()

    max_abs = weights.abs().amax(
        dim=1,
        keepdim=True
    )

    scales = max_abs / 127.0

    scales = torch.where(
        scales == 0,
        torch.ones_like(scales),
        scales
    )

    quantized_weights = torch.round(
        weights / scales
    )

    quantized_weights = quantized_weights.clamp(
        -127, 127
    ).to(torch.int8)

    return quantized_weights, scales


def dequantize_weights_per_channel(
    quantized_weights,
    scales
):

    return quantized_weights.float() * scales

def quantize_model_dynamic(
    model,
    quantize_lm_head=False
):

    quantized_model = copy.deepcopy(model)

    quantized_model.eval()

    quantized_model.blocks = quantize_dynamic(
        quantized_model.blocks,
        qconfig_spec={
            nn.Linear: per_channel_dynamic_qconfig
        },
        inplace=True
    )

    if quantize_lm_head:

        quantized_model.lm_head = quantize_linear_dynamic(
            quantized_model.lm_head
        )

    return quantized_model

def save_quantized_model(
    model,
    path,
    source_sha256,
    tokenizer_sha256
):

    checkpoint = {
        "format": "lifelm_dynamic_int8_v1",
        "config": model.config,
        "backend": torch.backends.quantized.engine,
        "quantize_lm_head": isinstance(
            model.lm_head,
            torch.ao.nn.quantized.dynamic.Linear
        ),
        "torch_version": str(torch.__version__),
        "source_sha256": source_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "model_state_dict": model.state_dict()
    }

    path = Path(path)

    with path.open("xb") as file:
        torch.save(checkpoint, file)


def load_quantized_model(path, model_factory):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["format"] != "lifelm_dynamic_int8_v1":
        raise ValueError("Invalid quantized checkpoint format")

    if checkpoint["backend"] != torch.backends.quantized.engine:
        raise ValueError("Quantization backend mismatch")

    model = model_factory(checkpoint["config"])

    model = quantize_model_dynamic(
    model,
    quantize_lm_head=checkpoint.get(
        "quantize_lm_head",
        False
    )
)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    return model