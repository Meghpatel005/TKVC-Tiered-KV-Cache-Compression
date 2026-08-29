"""
Tests for accuracy preservation during compression.
"""

import pytest
import torch
import numpy as np


class TestAccuracyPreservation:
    """Test that compression preserves model accuracy."""
    
    def test_perplexity_impact(self):
        """Test that quantization doesn't blow up perplexity."""
        from tkvc.quantize import AdaptiveQuantizer
        from tkvc.dequantize import Dequantizer
        
        quantizer = AdaptiveQuantizer(
            recent_bits=4,
            mid_bits=3,
            old_bits=2,
        )
        dequantizer = Dequantizer()
        
        # Simulate attention scores
        attention = torch.softmax(torch.randn(1, 8, 128, 128), dim=-1)
        
        # Quantize and dequantize
        quantized, meta = quantizer._quantize_uniform(attention, bits=4)
        dequantized = dequantizer.dequantize_adaptive(quantized, meta)
        
        # Check attention still sums to ~1
        sums = dequantized.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=0.1)
    
    def test_output_distribution(self):
        """Test that output distribution is preserved."""
        from tkvc.quantize import AdaptiveQuantizer
        from tkvc.dequantize import Dequantizer
        
        quantizer = AdaptiveQuantizer()
        dequantizer = Dequantizer()
        
        # Generate tensor with specific distribution
        tensor = torch.randn(1000, 1000, dtype=torch.float16)
        
        quantized, meta = quantizer._quantize_uniform(tensor, bits=4)
        dequantized = dequantizer.dequantize_adaptive(quantized, meta)
        
        # Compare distributions
        original_mean = tensor.mean().item()
        dequant_mean = dequantized.mean().item()
        original_std = tensor.std().item()
        dequant_std = dequantized.std().item()
        
        assert abs(original_mean - dequant_mean) < 0.1
        assert abs(original_std - dequant_std) < 0.2
    
    def test_bit_depth_impact(self):
        """Test impact of different bit depths on accuracy."""
        from tkvc.quantize import AdaptiveQuantizer
        from tkvc.dequantize import Dequantizer
        
        quantizer = AdaptiveQuantizer()
        dequantizer = Dequantizer()
        
        tensor = torch.randn(1, 32, 256, 64, dtype=torch.float16)
        
        errors = {}
        for bits in [2, 3, 4, 8]:
            quantized, meta = quantizer._quantize_uniform(tensor, bits=bits)
            dequantized = dequantizer.dequantize_adaptive(quantized, meta)
            
            error = (tensor - dequantized).abs().mean() / tensor.abs().mean()
            errors[bits] = error.item()
        
        # Lower bits should have higher error
        assert errors[2] >= errors[3] >= errors[4] >= errors[8]


class TestMemorySavings:
    """Test actual memory savings from compression."""
    
    def test_memory_reduction(self):
        """Test that compression actually reduces memory."""
        from tkvc import TieredKVCompressor
        
        # Create dummy model
        model = torch.nn.Linear(256, 256)
        tkvc = TieredKVCompressor(model, enable_profiling=True)
        
        # Create KV cache
        key = torch.randn(1, 32, 4096, 128, dtype=torch.float16)
        value = torch.randn(1, 32, 4096, 128, dtype=torch.float16)
        
        original_bytes = key.numel() * 2 + value.numel() * 2  # fp16
        
        compressed_k, compressed_v, meta = tkvc.compress_kv_cache(key, value, 0)
        
        # Quantized to uint8
        compressed_bytes = compressed_k.numel() + compressed_v.numel()
        
        # Should have some reduction
        ratio = original_bytes / compressed_bytes
        assert ratio >= 1.5  # At least 1.5x compression


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
