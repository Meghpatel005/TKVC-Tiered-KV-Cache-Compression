"""
Tests for TieredKVCompressor compression functionality.
"""

import pytest
import torch
import numpy as np
from tkvc import TieredKVCompressor, AdaptiveQuantizer, Dequantizer


class TestAdaptiveQuantizer:
    """Tests for the AdaptiveQuantizer class."""
    
    def test_bit_allocation(self):
        """Test bit allocation across sequence positions."""
        quantizer = AdaptiveQuantizer(
            recent_bits=4,
            mid_bits=3,
            old_bits=2,
            windows=(256, 1024, 4096),
        )
        
        # Short sequence
        allocation = quantizer.allocate_bits(128)
        assert len(allocation) == 128
        assert all(allocation == 4)  # All recent
        
        # Medium sequence
        allocation = quantizer.allocate_bits(512)
        assert allocation[-256:].equal(torch.tensor([4] * 256))
        assert allocation[:-256].equal(torch.tensor([3] * 256))
        
        # Long sequence
        allocation = quantizer.allocate_bits(2048)
        assert allocation[-256:].equal(torch.tensor([4] * 256))
        assert allocation[2048-1024:2048-256].equal(torch.tensor([3] * 768))
        assert allocation[:2048-1024].equal(torch.tensor([2] * 1024))
    
    def test_uniform_quantization(self):
        """Test uniform quantization."""
        quantizer = AdaptiveQuantizer()
        
        tensor = torch.randn(1, 32, 128, 64, dtype=torch.float16)
        quantized, meta = quantizer._quantize_uniform(tensor, bits=4)
        
        assert quantized.shape == tensor.shape
        assert meta.bits == 4
        assert meta.original_shape == tensor.shape
        
        # Check quantization bounds
        assert quantized.max() <= 15  # 4-bit max
        assert quantized.min() >= 0
    
    def test_quantization_roundtrip(self):
        """Test that quantization -> dequantization preserves values."""
        quantizer = AdaptiveQuantizer()
        dequantizer = Dequantizer()
        
        tensor = torch.randn(1, 32, 128, 64, dtype=torch.float16)
        quantized, meta = quantizer._quantize_uniform(tensor, bits=4)
        dequantized = dequantizer.dequantize_adaptive(quantized, meta)
        
        # Check shape preserved
        assert dequantized.shape == tensor.shape
        
        # Check reasonable reconstruction
        error = (tensor - dequantized).abs().mean()
        relative_error = error / tensor.abs().mean()
        assert relative_error < 0.1  # Less than 10% error


class TestDequantizer:
    """Tests for the Dequantizer class."""
    
    def test_dequantization_dtype(self):
        """Test dequantization produces correct dtype."""
        quantizer = AdaptiveQuantizer()
        dequantizer = Dequantizer(target_dtype=torch.float16)
        
        tensor = torch.randn(1, 8, 16, 32)
        quantized, meta = quantizer._quantize_uniform(tensor, bits=4)
        dequantized = dequantizer.dequantize_adaptive(quantized, meta)
        
        assert dequantized.dtype == torch.float16
    
    def test_blockwise_roundtrip(self):
        """Test blockwise quantization roundtrip."""
        from tkvc.quantize import AdaptiveQuantizer
        
        quantizer = AdaptiveQuantizer()
        dequantizer = Dequantizer()
        
        tensor = torch.randn(1, 32, 256, 64, dtype=torch.float16)
        quantized, meta = quantizer.quantize_blockwise(tensor, block_size=128, bits=4)
        dequantized = dequantizer.dequantize_blockwise(quantized, meta)
        
        assert dequantized.shape == tensor.shape
        error = (tensor - dequantized).abs().mean() / tensor.abs().mean()
        assert error < 0.15  # Blockwise may have more error


class TestTieredKVCompressor:
    """Tests for the main TieredKVCompressor class."""
    
    def test_initialization(self):
        """Test TieredKVCompressor initializes correctly."""
        # Create a simple model
        model = torch.nn.Linear(64, 64)
        tkvc = TieredKVCompressor(model, compression_ratio=4.0)
        
        from tkvc import KVQuant as PackageAlias
        from tkvc.compressor import KVQuant as ModuleAlias

        assert PackageAlias is TieredKVCompressor
        assert ModuleAlias is TieredKVCompressor
        assert tkvc.compression_ratio == 4.0
        assert tkvc.stats.tokens_processed == 0
    
    def test_compression_stats(self):
        """Test compression statistics tracking."""
        model = torch.nn.Linear(64, 64)
        tkvc = TieredKVCompressor(model, enable_profiling=True)
        
        # Create dummy KV cache
        key = torch.randn(1, 32, 128, 64, dtype=torch.float16)
        value = torch.randn(1, 32, 128, 64, dtype=torch.float16)
        
        compressed_k, compressed_v, meta = tkvc.compress_kv_cache(key, value, 0)
        
        assert tkvc.stats.tokens_processed == 128
        assert tkvc.stats.avg_latency_ms > 0
    
    def test_context_manager(self):
        """Test context manager functionality."""
        model = torch.nn.Linear(64, 64)
        
        with TieredKVCompressor(model) as tkvc:
            assert tkvc._hooks_registered == True
        
        assert tkvc._hooks_registered == False


class TestIntegration:
    """Integration tests with actual model components."""
    
    def test_attention_layer_detection(self):
        """Test that attention layers are detected."""
        from tkvc.hooks import find_attention_layers
        
        # Create a mock model with attention-like modules
        class MockAttention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(64, 64)
                self.k_proj = torch.nn.Linear(64, 64)
                self.v_proj = torch.nn.Linear(64, 64)
        
        class MockModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer1 = torch.nn.Module()
                self.layer1.self_attn = MockAttention()
                self.layer2 = torch.nn.Module()
                self.layer2.attention = MockAttention()
        
        model = MockModel()
        attention_layers = find_attention_layers(model)
        
        assert len(attention_layers) == 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
