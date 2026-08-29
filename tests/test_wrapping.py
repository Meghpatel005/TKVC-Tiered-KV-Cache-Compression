import torch

from tkvc.compressor import CompressedKVLayer, TieredKVCompressor


class DummyCacheModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type(
            "Config",
            (),
            {
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "max_position_embeddings": 512,
            },
        )()

    def forward(self, input_ids=None, past_key_values=None, use_cache=True):
        key = torch.randn(1, 4, 8, 16, dtype=torch.float16)
        value = torch.randn(1, 4, 8, 16, dtype=torch.float16)
        pkv = ((key, value),)
        return type("Output", (), {"past_key_values": pkv, "logits": torch.randn(1, 8, 64)})()


def test_cache_compression_roundtrip():
    model = DummyCacheModel()
    tkvc = TieredKVCompressor(model)

    outputs = model()
    compressed = tkvc.compress_past_key_values(outputs.past_key_values)

    assert isinstance(compressed[0], CompressedKVLayer)

    restored = tkvc.decompress_past_key_values(compressed)
    assert isinstance(restored[0], tuple)
    assert restored[0][0].shape == outputs.past_key_values[0][0].shape
    assert restored[0][1].shape == outputs.past_key_values[0][1].shape


def test_wrapped_forward_preserves_past_key_values_shape():
    model = DummyCacheModel()
    tkvc = TieredKVCompressor(model)

    with tkvc:
        outputs = model()

    assert isinstance(outputs.past_key_values[0], CompressedKVLayer)
    restored = tkvc.decompress_past_key_values(outputs.past_key_values)
    assert restored[0][0].shape == (1, 4, 8, 16)
    assert restored[0][1].shape == (1, 4, 8, 16)
