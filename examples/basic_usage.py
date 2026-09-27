"""
Basic usage example for TieredKVCompressor.

Shows tensor compression and wrapper usage with a mock model.
"""

import torch
from tkvc import TieredKVCompressor

# Example 1: Basic usage with a model
print("=" * 60)
print("TieredKVCompressor - Basic Usage Example")
print("=" * 60)

# Note: This example uses a mock model since we don't have
# HuggingFace transformers installed. In practice, you would:
#
# from transformers import AutoModelForCausalLM, AutoTokenizer
# model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3-8B")
# tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3-8B")

# Create a mock model for demonstration
class MockAttentionLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(64, 64)
        self.k_proj = torch.nn.Linear(64, 64)
        self.v_proj = torch.nn.Linear(64, 64)
        self.o_proj = torch.nn.Linear(64, 64)

class MockModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type('Config', (), {
            'hidden_size': 64,
            'num_hidden_layers': 2,
            'num_attention_heads': 4,
            'max_position_embeddings': 512,
        })()
        self.layers = torch.nn.ModuleList([
            torch.nn.ModuleDict({'self_attn': MockAttentionLayer()})
            for _ in range(2)
        ])
    
    def forward(self, x):
        return x

model = MockModel()
print(f"\n✓ Model created")

# Initialize TieredKVCompressor
tkvc = TieredKVCompressor(
    model,
    target_memory_gb=2.0,  # Target used for ratio estimation; not a memory cap
    compression_ratio=4.0,
    recent_token_bits=4,
    mid_token_bits=3,
    old_token_bits=2,
)
print(f"✓ TieredKVCompressor initialized with compression_ratio={tkvc.compression_ratio}")

# Compress a sample KV cache
key = torch.randn(1, 4, 128, 16, dtype=torch.float16)
value = torch.randn(1, 4, 128, 16, dtype=torch.float16)

print(f"\nOriginal KV cache shape: {key.shape}")
print(f"Original KV cache tensor payload: {(key.numel() * key.element_size() + value.numel() * value.element_size()) / 1024:.2f} KB (per layer)")

compressed_k, compressed_v, meta = tkvc.compress_kv_cache(key, value, 0)
print(f"Compressed KV cache tensor payload (excluding metadata): {(compressed_k.numel() + compressed_v.numel()) / 1024:.2f} KB (per layer)")

# Get compression stats
stats = tkvc.get_stats()
print(f"\n📊 Compression Statistics:")
print(f"   Tokens processed: {stats.tokens_processed}")
print(f"   Avg latency: {stats.avg_latency_ms:.3f} ms")
print(f"   Theoretical packed-byte ratio: {stats.compression_ratio:.2f}x")

# Example 2: Using context manager
print("\n" + "=" * 60)
print("Context Manager Usage")
print("=" * 60)

with TieredKVCompressor(model, compression_ratio=3.0) as tkvc2:
    print("✓ TieredKVCompressor enabled via context manager")
    # Model would use compressed KV cache here
    stats = tkvc2.get_stats()
    print(f"   Configured compression ratio: {tkvc2.compression_ratio}")

print("✓ TieredKVCompressor automatically disabled")

# Example 3: Manual enable/disable
print("\n" + "=" * 60)
print("Manual Enable/Disable")
print("=" * 60)

tkvc3 = TieredKVCompressor(model)
tkvc3.enable()
print("✓ TieredKVCompressor manually enabled")

# ... run inference ...

tkvc3.disable()
print("✓ TieredKVCompressor manually disabled")

print("\n" + "=" * 60)
print("Examples complete!")
print("=" * 60)
