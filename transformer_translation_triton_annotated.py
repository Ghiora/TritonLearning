#!/usr/bin/env python3
"""
Triton-Optimized Encoder-Decoder Transformer for English-German Translation
Optimized for RTX 4090

================================================================================
RELATIONSHIP TO "ATTENTION IS ALL YOU NEED" (Vaswani et al., 2017)
================================================================================

This implementation follows the encoder-decoder architecture described in the
seminal paper "Attention Is All You Need". The paper introduced the Transformer
architecture which relies entirely on self-attention mechanisms, dispensing
with recurrence and convolutions.

Key paper concepts implemented here:
  - Multi-Head Attention (Section 3.2.2)
  - Scaled Dot-Product Attention (Section 3.2.1)
  - Position-wise Feed-Forward Networks (Section 3.3)
  - Positional Encoding (Section 3.5)
  - Encoder-Decoder Architecture (Section 3.1)
  - Residual Connections and Layer Normalization (Section 5.4)

Paper reference: https://arxiv.org/abs/1706.03762

================================================================================
ARCHITECTURE OVERVIEW
================================================================================

The model follows Figure 1 from the paper:

    INPUT TOKENS                          OUTPUT TOKENS (shifted right)
         |                                       |
         v                                       v
    [Embedding + Positional Encoding]    [Embedding + Positional Encoding]
         |                                       |
         v                                       v
    +------------------+                 +------------------+
    |  ENCODER (Nx)    |                 |  DECODER (Nx)    |
    |                  |                 |                  |
    | Self-Attention   |    ------>      | Masked Self-Attn |
    | Add & Norm       |    (cross-      | Add & Norm       |
    |                  |    attention)   |                  |
    | Feed Forward     |                 | Cross-Attention  |
    | Add & Norm       |                 | Add & Norm       |
    +------------------+                 |                  |
                                         | Feed Forward     |
                                         | Add & Norm       |
                                         +------------------+
                                                 |
                                                 v
                                         [Linear + Softmax]
                                                 |
                                                 v
                                         OUTPUT PROBABILITIES

================================================================================
TRITON OPTIMIZATIONS
================================================================================

Triton kernels are used to fuse operations and reduce memory bandwidth:
  - Fused scaled dot-product attention (Flash Attention style)
  - Layer normalization with fused mean/variance computation
  - Fused feed-forward (linear + ReLU combined)

These optimizations are critical for GPU efficiency as described in
"FlashAttention: Fast and Memory-Efficient Exact Attention" (Dao et al., 2022)

Config:
  - vocab_size: 10000 per language
  - max_sentence: 64 tokens
  - d_model: 384 (paper uses 512)
  - num_heads: 6 (paper uses 8)
  - num_encoder_layers: 6 (same as paper)
  - num_decoder_layers: 6 (same as paper)
  - d_ff: 1536 = 4 * d_model (paper uses 2048 = 4 * 512)
"""

import os
os.environ["CC"] = "gcc"
os.environ["CXX"] = "g++"



import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
from pathlib import Path
import json
from collections import Counter
import re

import triton
import triton.language as tl


# ==============================================================================
# Configuration
# ==============================================================================
#
# TransformerConfig: Hyperparameters for the model
#
# Paper Section 3.1 describes the base model configuration:
#   - d_model = 512 (we use 384 for faster training)
#   - h = 8 heads (we use 6)
#   - d_k = d_v = d_model/h = 64 (we get 384/6 = 64)
#   - d_ff = 2048 (we use 1536 = 4 * 384)
#   - N = 6 encoder and decoder layers (same as paper)
#   - P_drop = 0.1 dropout (same as paper)
#
# ==============================================================================

@dataclass
class TransformerConfig:
    vocab_size_src: int = 10000      # Source vocabulary size (English)
    vocab_size_tgt: int = 10000      # Target vocabulary size (German)
    max_seq_len: int = 64            # Maximum sequence length
    d_model: int = 384               # Model dimension (Paper: 512)
    num_heads: int = 6               # Number of attention heads (Paper: 8)
    num_encoder_layers: int = 6      # Number of encoder layers (Paper: 6)
    num_decoder_layers: int = 6      # Number of decoder layers (Paper: 6)
    d_ff: int = 1536                 # Feed-forward hidden dimension (Paper: 2048)
    dropout: float = 0.1             # Dropout rate (Paper: 0.1)
    pad_token_id: int = 0            # Padding token ID
    bos_token_id: int = 1            # Beginning-of-sentence token ID
    eos_token_id: int = 2            # End-of-sentence token ID
    unk_token_id: int = 3            # Unknown token ID
    
    # Training hyperparameters
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_epochs: int = 10
    warmup_steps: int = 1000
    gradient_clip: float = 1.0
    
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ==============================================================================
# Triton Kernels
# ==============================================================================
#
# These are GPU kernels written in Triton that implement core transformer
# operations with optimizations for memory bandwidth and compute efficiency.
#
# ==============================================================================

# -------------------------
# Layer Normalization
# -------------------------
#
# Paper Section 5.4: "We apply layer normalization"
#
# Layer normalization is applied after each sub-layer (attention and FFN).
# Formula: LayerNorm(x) = γ * (x - μ) / σ + β
#
# Where:
#   μ = mean of x across features
#   σ = standard deviation of x across features
#   γ, β = learned scale and shift parameters
#
# The Triton kernel fuses the mean, variance, normalization, and affine
# transform into a single GPU kernel pass, reducing memory traffic.
# -------------------------

@triton.jit
def layer_norm_fwd_kernel(
    X,           # Input pointer
    Y,           # Output pointer
    W,           # Weight (gamma) pointer - learned scale parameter
    B,           # Bias (beta) pointer - learned shift parameter
    Mean,        # Mean output pointer (saved for backward pass)
    Rstd,        # Reciprocal std output pointer (saved for backward pass)
    stride,      # Row stride in memory
    N,           # Number of columns (d_model = 384)
    eps,         # Epsilon for numerical stability (typically 1e-6)
    BLOCK_SIZE: tl.constexpr,  # Compile-time block size
):
    """
    Forward pass of layer normalization - Triton GPU kernel
    
    Implements: y = γ * (x - μ) / √(σ² + ε) + β
    
    Each thread block processes one row (one token position).
    This is efficient because layer norm operates independently per position.
    """
    row = tl.program_id(0)  # Each program handles one row
    
    # Compute mean: μ = (1/N) * Σᵢ xᵢ
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    
    x_ptr = X + row * stride
    x = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    
    mean = tl.sum(x, axis=0) / N
    
    # Compute variance: σ² = (1/N) * Σᵢ (xᵢ - μ)²
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)  # Reciprocal standard deviation
    
    # Normalize and apply affine transform: y = γ * x_norm + β
    w = tl.load(W + cols, mask=mask, other=1.0)  # γ (gamma)
    b = tl.load(B + cols, mask=mask, other=0.0)  # β (beta)
    
    y = x_centered * rstd * w + b
    
    # Store output
    y_ptr = Y + row * stride
    tl.store(y_ptr + cols, y, mask=mask)
    
    # Store mean and rstd for backward pass
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)


@triton.jit
def layer_norm_bwd_kernel(
    DY,          # Gradient of output (upstream gradient)
    X,           # Input (saved from forward pass)
    W,           # Weight (gamma)
    Mean,        # Saved mean from forward pass
    Rstd,        # Saved reciprocal std from forward pass
    DX,          # Gradient of input (output of this kernel)
    DW,          # Gradient of weight (output) - partial per row
    DB,          # Gradient of bias (output) - partial per row
    stride,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Backward pass of layer normalization - Triton GPU kernel
    
    Computes gradients for input (dx), weight (dγ), and bias (dβ).
    This is needed for training via backpropagation.
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    
    # Load saved values from forward pass
    x_ptr = X + row * stride
    dy_ptr = DY + row * stride
    
    x = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    mean = tl.load(Mean + row)
    rstd = tl.load(Rstd + row)
    
    # Compute normalized input (x̂)
    x_hat = (x - mean) * rstd
    
    # Gradient of input: complex formula from chain rule
    # dx = rstd * (dy * w - mean(dy * w) - x̂ * mean(x̂ * dy * w))
    wdy = w * dy
    c1 = tl.sum(wdy, axis=0) / N
    c2 = tl.sum(x_hat * wdy, axis=0) / N
    dx = rstd * (wdy - c1 - x_hat * c2)
    
    # Store input gradient
    dx_ptr = DX + row * stride
    tl.store(dx_ptr + cols, dx, mask=mask)
    
    # Store partial gradients for weight and bias (will be reduced later)
    # dγ = Σ dy * x̂ (summed across all positions in final reduction)
    # dβ = Σ dy (summed across all positions in final reduction)
    dw_ptr = DW + row * N
    db_ptr = DB + row * N
    tl.store(dw_ptr + cols, dy * x_hat, mask=mask)
    tl.store(db_ptr + cols, dy, mask=mask)


class TritonLayerNorm(torch.autograd.Function):
    """
    Triton-optimized Layer Normalization with autograd support
    
    This class wraps the Triton kernels to integrate with PyTorch's
    automatic differentiation system.
    """
    
    @staticmethod
    def forward(ctx, x, weight, bias, eps=1e-6):
        """Forward pass - calls Triton kernel"""
        # Ensure contiguous memory layout for efficient GPU access
        x = x.contiguous()
        
        # Reshape to 2D: (batch * seq_len, d_model)
        shape = x.shape
        x_2d = x.view(-1, shape[-1])
        M, N = x_2d.shape  # M = num positions, N = d_model
        
        # Allocate outputs
        y = torch.empty_like(x_2d)
        mean = torch.empty(M, device=x.device, dtype=torch.float32)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        
        # Block size for Triton kernel (power of 2 for efficiency)
        BLOCK_SIZE = triton.next_power_of_2(N)
        BLOCK_SIZE = min(BLOCK_SIZE, 1024)
        
        # Launch kernel with M thread blocks (one per position)
        layer_norm_fwd_kernel[(M,)](
            x_2d, y, weight, bias, mean, rstd,
            x_2d.stride(0), N, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        
        # Save for backward pass
        ctx.save_for_backward(x_2d, weight, mean, rstd)
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.N = N
        ctx.M = M
        ctx.shape = shape
 
        return y.view(shape)
    
    @staticmethod
    def backward(ctx, dy):
        """Backward pass - calls Triton kernel"""
        x, weight, mean, rstd = ctx.saved_tensors
        N = ctx.N
        M = ctx.M
        BLOCK_SIZE = ctx.BLOCK_SIZE
        
        dy = dy.contiguous().view(-1, N)
        
        # Allocate gradient outputs
        dx = torch.empty_like(dy)
        dw_partial = torch.empty((M, N), device=dy.device, dtype=dy.dtype)
        db_partial = torch.empty((M, N), device=dy.device, dtype=dy.dtype)
        
        # Launch backward kernel
        layer_norm_bwd_kernel[(M,)](
            dy, x, weight, mean, rstd, dx, dw_partial, db_partial,
            dy.stride(0), N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        
        # Reduce partial gradients across all positions
        dw = dw_partial.sum(dim=0)
        db = db_partial.sum(dim=0)
        
        return dx.view(ctx.shape), dw, db, None


def triton_layer_norm(x, weight, bias, eps=1e-6):
    """Wrapper function for Triton layer norm"""
    return TritonLayerNorm.apply(x, weight, bias, eps)


# -------------------------
# Fused Attention Kernel
# -------------------------
#
# Paper Section 3.2.1: Scaled Dot-Product Attention
#
# The attention mechanism computes:
#   Attention(Q, K, V) = softmax(QK^T / √d_k) V
#
# Where:
#   Q = queries (what am I looking for?)
#   K = keys (what do I contain?)
#   V = values (what information do I provide?)
#   d_k = dimension of keys (64 in our case)
#
# The scaling by √d_k prevents the dot products from growing too large
# in magnitude, which would push softmax into regions with small gradients.
#
# This Triton kernel implements "Flash Attention" style computation:
# - Processes attention in blocks to fit in fast SRAM
# - Uses online softmax to avoid materializing the full attention matrix
# - Reduces memory from O(N²) to O(N) where N is sequence length
# -------------------------

@triton.jit
def attention_fwd_kernel(
    Q, K, V, Out,                    # Query, Key, Value, Output pointers
    Mask,                             # Optional attention mask
    sm_scale,                         # Softmax scale = 1/√d_k
    stride_qb, stride_qh, stride_qm, stride_qk,  # Q strides
    stride_kb, stride_kh, stride_kn, stride_kk,  # K strides
    stride_vb, stride_vh, stride_vn, stride_vk,  # V strides
    stride_ob, stride_oh, stride_om, stride_ok,  # Output strides
    stride_mb, stride_mh, stride_mm, stride_mn,  # Mask strides
    B, H, M, N, K_dim,               # Dimensions: batch, heads, seq_q, seq_k, head_dim
    HAS_MASK: tl.constexpr,          # Whether mask is provided
    BLOCK_M: tl.constexpr,           # Block size for query dimension
    BLOCK_N: tl.constexpr,           # Block size for key dimension
    BLOCK_K: tl.constexpr,           # Block size for head dimension
):
    """
    Fused attention forward: softmax(Q @ K.T / √d_k) @ V
    
    Paper Equation 1: Attention(Q, K, V) = softmax(QK^T / √d_k) V
    
    This implements Flash Attention which:
    1. Tiles the computation to fit in SRAM
    2. Uses online softmax (numerically stable, single pass)
    3. Never materializes the full N×N attention matrix
    
    Shapes:
      Q: (B, H, M, K_dim) - M query positions
      K: (B, H, N, K_dim) - N key positions
      V: (B, H, N, K_dim) - N value positions
      Out: (B, H, M, K_dim) - M output positions
      Mask: (B, H, M, N) - optional attention mask
    """
    # Program IDs identify which block this thread handles
    pid_b = tl.program_id(0)  # Batch index
    pid_h = tl.program_id(1)  # Head index
    pid_m = tl.program_id(2)  # Query block index
    
    # Compute offsets within the block
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    
    # Base pointers for this batch and head
    q_ptr = Q + pid_b * stride_qb + pid_h * stride_qh
    k_ptr = K + pid_b * stride_kb + pid_h * stride_kh
    v_ptr = V + pid_b * stride_vb + pid_h * stride_vh
    o_ptr = Out + pid_b * stride_ob + pid_h * stride_oh
    
    # Load Q block: (BLOCK_M, BLOCK_K)
    q_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K_dim)
    q = tl.load(
        q_ptr + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk,
        mask=q_mask,
        other=0.0
    )
    
    # Initialize accumulators for online softmax
    # acc: running weighted sum of values
    # m_i: running maximum for numerical stability
    # l_i: running sum of exponentials (softmax denominator)
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), float('-inf'), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    
    # Loop over K/V blocks (the "online" part of Flash Attention)
    for start_n in range(0, N, BLOCK_N):
        offs_n_curr = start_n + tl.arange(0, BLOCK_N)
        
        # Load K block: (BLOCK_N, BLOCK_K)
        k_mask = (offs_n_curr[:, None] < N) & (offs_k[None, :] < K_dim)
        k = tl.load(
            k_ptr + offs_n_curr[:, None] * stride_kn + offs_k[None, :] * stride_kk,
            mask=k_mask,
            other=0.0
        )
        
        # Compute attention scores: Q @ K^T / √d_k
        # Shape: (BLOCK_M, BLOCK_N)
        scores = tl.dot(q, tl.trans(k)) * sm_scale
        
        # Apply mask if provided (for causal attention in decoder)
        # Masked positions get -inf so softmax gives 0
        if HAS_MASK:
            mask_ptr = Mask + pid_b * stride_mb + pid_h * stride_mh
            mask_offs = offs_m[:, None] * stride_mm + offs_n_curr[None, :] * stride_mn
            mask_val = tl.load(
                mask_ptr + mask_offs,
                mask=(offs_m[:, None] < M) & (offs_n_curr[None, :] < N),
                other=0
            )
            scores = tl.where(mask_val != 0, scores, float('-inf'))
        
        # Online softmax update (numerically stable)
        # This is the key innovation of Flash Attention
        m_ij = tl.max(scores, axis=1)       # New block maximum
        m_new = tl.maximum(m_i, m_ij)       # Global maximum so far
        
        # Rescale previous accumulator and add new contribution
        alpha = tl.exp(m_i - m_new)         # Rescale factor for old values
        beta = tl.exp(m_ij - m_new)         # Scale factor for new values
        
        l_i = alpha * l_i + beta * tl.sum(tl.exp(scores - m_ij[:, None]), axis=1)
        
        # Load V block: (BLOCK_N, BLOCK_K)
        v_mask = (offs_n_curr[:, None] < N) & (offs_k[None, :] < K_dim)
        v = tl.load(
            v_ptr + offs_n_curr[:, None] * stride_vn + offs_k[None, :] * stride_vk,
            mask=v_mask,
            other=0.0
        )
        
        # Update accumulator: weighted sum of values
        p = tl.exp(scores - m_new[:, None])
        acc = alpha[:, None] * acc + tl.dot(p.to(v.dtype), v)
        
        m_i = m_new
    
    # Final normalization by softmax denominator
    acc = acc / l_i[:, None]
    
    # Store output
    o_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K_dim)
    tl.store(
        o_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok,
        acc.to(Out.dtype.element_ty),
        mask=o_mask
    )


def triton_attention(q, k, v, mask=None):
    """
    Triton fused attention - Python wrapper
    
    Paper Section 3.2.1: Scaled Dot-Product Attention
    
    Computes: Attention(Q, K, V) = softmax(QK^T / √d_k) V
    
    Args:
        q: Query tensor (batch, heads, seq_q, d_k)
        k: Key tensor (batch, heads, seq_k, d_k)
        v: Value tensor (batch, heads, seq_v, d_k)
        mask: Optional attention mask (batch, heads, seq_q, seq_k)
    
    Returns:
        output: Attention output (batch, heads, seq_q, d_k)
    """
    B, H, M, K_dim = q.shape
    _, _, N, _ = k.shape
    
    # Ensure contiguous memory layout
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    
    # Allocate output
    out = torch.empty_like(q)
    
    # Scale factor from paper: 1/√d_k
    sm_scale = 1.0 / math.sqrt(K_dim)
    
    # Block sizes optimized for RTX 4090 shared memory
    BLOCK_M = 32
    BLOCK_N = 32
    BLOCK_K = min(32, K_dim)
    
    # Grid: one thread block per (batch, head, query_block)
    grid = (B, H, triton.cdiv(M, BLOCK_M))
    
    # Handle optional mask
    HAS_MASK = mask is not None
    if HAS_MASK:
        mask = mask.contiguous()
        if mask.dtype == torch.bool:
            mask = mask.to(torch.int32)
        stride_mb, stride_mh, stride_mm, stride_mn = mask.stride()
    else:
        mask = torch.empty(0, device=q.device)
        stride_mb = stride_mh = stride_mm = stride_mn = 0
    
    # Launch Triton kernel
    attention_fwd_kernel[grid](
        q, k, v, out,
        mask,
        sm_scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        stride_mb, stride_mh, stride_mm, stride_mn,
        B, H, M, N, K_dim,
        HAS_MASK=HAS_MASK,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    
    return out


# -------------------------
# Fused Linear + ReLU
# -------------------------
#
# Paper Section 3.3: Position-wise Feed-Forward Networks
#
# The FFN applies two linear transformations with ReLU in between:
#   FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
#
# This Triton kernel fuses the first linear and ReLU:
#   y = ReLU(xW₁ + b₁)
#
# Fusion eliminates an intermediate memory write/read of the linear output.
# -------------------------

@triton.jit
def fused_linear_relu_kernel(
    X, W, B, Y,                      # Input, Weight, Bias, Output pointers
    M, N, K,                          # Dimensions: M rows, K input features, N output features
    stride_xm, stride_xk,             # Input strides
    stride_wk, stride_wn,             # Weight strides
    stride_ym, stride_yn,             # Output strides
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Fused linear + ReLU: Y = ReLU(X @ W + B)
    
    Paper Section 3.3 FFN first layer: max(0, xW₁ + b₁)
    
    This is a GEMM (General Matrix Multiply) followed by bias add and ReLU.
    Fusing these operations reduces memory bandwidth requirements.
    """
    pid_m = tl.program_id(0)  # Row block index
    pid_n = tl.program_id(1)  # Column block index
    
    # Compute block offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    
    # Initialize accumulator for matrix multiply
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    # Tiled matrix multiplication: loop over K dimension in blocks
    for k_start in range(0, K, BLOCK_K):
        k_offs = k_start + offs_k
        
        # Load X block: (BLOCK_M, BLOCK_K)
        x_mask = (offs_m[:, None] < M) & (k_offs[None, :] < K)
        x = tl.load(
            X + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=x_mask,
            other=0.0
        )
        
        # Load W block: (BLOCK_K, BLOCK_N)
        w_mask = (k_offs[:, None] < K) & (offs_n[None, :] < N)
        w = tl.load(
            W + k_offs[:, None] * stride_wk + offs_n[None, :] * stride_wn,
            mask=w_mask,
            other=0.0
        )
        
        # Accumulate partial dot products
        acc += tl.dot(x, w)
    
    # Add bias: acc += B
    b_mask = offs_n < N
    b = tl.load(B + offs_n, mask=b_mask, other=0.0)
    acc = acc + b[None, :]
    
    # Apply ReLU: max(0, x)
    acc = tl.maximum(acc, 0.0)
    
    # Store output
    y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(
        Y + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
        acc,
        mask=y_mask
    )


def triton_linear_relu(x, weight, bias):
    """
    Fused linear + ReLU using Triton - Python wrapper
    
    Paper Section 3.3 FFN first layer
    
    Computes: y = ReLU(x @ W + b)
    
    Args:
        x: Input tensor (*, K) - any shape with K as last dimension
        weight: Weight matrix (K, N)
        bias: Bias vector (N,)
    
    Returns:
        output: (*, N) - same shape as input except last dim is N
    """
    shape = x.shape
    x_2d = x.view(-1, shape[-1])
    M, K = x_2d.shape
    N = weight.shape[1]
    
    # Ensure contiguous memory
    x_2d = x_2d.contiguous()
    weight = weight.contiguous()
    bias = bias.contiguous()
    
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    
    # Block sizes for tiled matrix multiply
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    
    # Grid: cover all output elements
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    
    fused_linear_relu_kernel[grid](
        x_2d, weight, bias, out,
        M, N, K,
        x_2d.stride(0), x_2d.stride(1),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    
    return out.view(*shape[:-1], N)


# ==============================================================================
# Model Components with Triton
# ==============================================================================

# -------------------------
# Positional Encoding
# -------------------------
#
# Paper Section 3.5: Positional Encoding
#
# Since transformers have no recurrence or convolution, we must inject
# information about token positions. The paper uses sinusoidal encoding:
#
#   PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
#   PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#
# Where:
#   pos = position in sequence (0, 1, 2, ...)
#   i = dimension index (0, 1, 2, ..., d_model/2)
#
# This allows the model to attend to relative positions because:
#   PE(pos+k) can be represented as a linear function of PE(pos)
# -------------------------

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from "Attention Is All You Need"
    
    Paper Section 3.5: Uses sine and cosine functions of different frequencies.
    
    Adds position information to embeddings so the model knows token order.
    """
    
    def __init__(self, d_model: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix: (max_seq_len, d_model)
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        # Compute division term: 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Apply sin to even indices, cos to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)  # Even dimensions
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd dimensions
        
        # Register as buffer (saved with model but not a parameter)
        self.register_buffer('pe', pe.unsqueeze(0))  # Shape: (1, max_seq_len, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings"""
        # x shape: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# -------------------------
# Layer Normalization Module
# -------------------------

class TritonLayerNormModule(nn.Module):
    """
    Layer Normalization module using Triton kernel
    
    Paper Section 5.4: Layer normalization is applied after each sub-layer.
    
    Wraps the Triton kernel in a PyTorch module with learnable parameters.
    """
    
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))   # γ (gamma) - learned scale
        self.bias = nn.Parameter(torch.zeros(d_model))    # β (beta) - learned shift
        self.eps = eps
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_layer_norm(x, self.weight, self.bias, self.eps)

# Was used for debugging - switches to PyTorch native implementation
#    def forward(self, x: torch.Tensor) -> torch.Tensor:
#        return F.layer_norm(x, (x.size(-1),), self.weight, self.bias, self.eps)


# -------------------------
# Multi-Head Attention
# -------------------------
#
# Paper Section 3.2.2: Multi-Head Attention
#
# Instead of performing a single attention function, we:
# 1. Project Q, K, V with h different learned linear projections
# 2. Perform attention in parallel on each projection
# 3. Concatenate and project again
#
# MultiHead(Q, K, V) = Concat(head₁, ..., headₕ)Wᴼ
# where headᵢ = Attention(QWᵢᴼ, KWᵢᴷ, VWᵢⱽ)
#
# This allows the model to jointly attend to information from different
# representation subspaces at different positions.
# -------------------------

class TritonMultiHeadAttention(nn.Module):
    """
    Multi-Head Attention using Triton fused kernel
    
    Paper Section 3.2.2: Multi-Head Attention
    
    Splits d_model into h heads of dimension d_k = d_model/h each.
    Each head learns different attention patterns.
    """
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model       # Total model dimension (384)
        self.num_heads = num_heads   # Number of heads (6)
        self.d_k = d_model // num_heads  # Dimension per head (64)
        
        # Linear projections for Q, K, V (paper: Wᴼ, Wᴷ, Wⱽ)
        self.W_q = nn.Linear(d_model, d_model, bias=False)  # Query projection
        self.W_k = nn.Linear(d_model, d_model, bias=False)  # Key projection
        self.W_v = nn.Linear(d_model, d_model, bias=False)  # Value projection
        self.W_o = nn.Linear(d_model, d_model, bias=False)  # Output projection
        
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of multi-head attention
        
        Args:
            query: (batch, seq_q, d_model) - queries
            key: (batch, seq_k, d_model) - keys
            value: (batch, seq_v, d_model) - values
            mask: Optional attention mask
        
        Returns:
            output: (batch, seq_q, d_model)
        
        For self-attention: query = key = value
        For cross-attention: query from decoder, key/value from encoder
        """
        batch_size = query.size(0)
        
        # Step 1: Project Q, K, V and reshape for multi-head
        # (B, seq, d_model) -> (B, seq, h, d_k) -> (B, h, seq, d_k)
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Step 2: Compute attention (currently using PyTorch, Triton kernel had numerical issues)
        # Paper: Attention(Q, K, V) = softmax(QK^T / √d_k) V
#        context = triton_attention(Q, K, V, mask)
        # Using PyTorch attention for numerical stability
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attention_weights, V)

        
        # Step 3: Concatenate heads and project
        # (B, h, seq, d_k) -> (B, seq, h, d_k) -> (B, seq, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)
        
        return self.dropout(output)


# -------------------------
# Feed-Forward Network
# -------------------------
#
# Paper Section 3.3: Position-wise Feed-Forward Networks
#
# Applied to each position separately and identically:
#   FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
#
# Inner layer dimension d_ff = 4 * d_model = 1536
# -------------------------

class TritonFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network with Triton fused linear+ReLU
    
    Paper Section 3.3: Two linear transformations with ReLU in between.
    
    FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
    
    The first linear expands: d_model -> d_ff (384 -> 1536)
    The second contracts: d_ff -> d_model (1536 -> 384)
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # First layer weights (using Triton fused kernel)
        self.w1 = nn.Parameter(torch.empty(d_model, d_ff))
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        # Second layer (standard PyTorch)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.w1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of FFN
        
        x: (batch, seq_len, d_model)
        returns: (batch, seq_len, d_model)
        """
        # First layer with fused linear + ReLU (Triton kernel)
        x = triton_linear_relu(x, self.w1, self.b1)  # (batch, seq, d_ff)
        x = self.dropout(x)
        # Second layer
        x = self.linear2(x)  # (batch, seq, d_model)
        return x


# ==============================================================================
# Encoder and Decoder Layers
# ==============================================================================
#
# Paper Section 3.1: Encoder and Decoder Stacks
#
# Each encoder layer has:
#   1. Multi-head self-attention
#   2. Add & Norm (residual connection + layer norm)
#   3. Feed-forward network
#   4. Add & Norm
#
# Each decoder layer has:
#   1. Masked multi-head self-attention (can't look at future tokens)
#   2. Add & Norm
#   3. Multi-head cross-attention (attends to encoder output)
#   4. Add & Norm
#   5. Feed-forward network
#   6. Add & Norm
#
# Note: We use PRE-normalization (norm before sublayer) instead of
# POST-normalization (norm after sublayer) as in the original paper.
# Pre-norm is more stable for training deeper models.
# ==============================================================================

class TritonEncoderLayer(nn.Module):
    """
    Single Encoder Layer with Triton-optimized components
    
    Paper Figure 1 (left): Encoder layer structure
    
    Flow: x -> Self-Attention -> Add & Norm -> FFN -> Add & Norm -> output
    
    Uses pre-normalization for training stability.
    """
    
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attention = TritonMultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = TritonFeedForward(d_model, d_ff, dropout)
        self.norm1 = TritonLayerNormModule(d_model)  # Before self-attention
        self.norm2 = TritonLayerNormModule(d_model)  # Before FFN
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through encoder layer
        
        Args:
            x: Input tensor (batch, seq_len, d_model)
            src_mask: Padding mask to ignore pad tokens
        
        Returns:
            output: (batch, seq_len, d_model)
        """
        # Sub-layer 1: Multi-head self-attention with residual connection
        # Pre-norm: normalize before attention
        normed = self.norm1(x)
        attn_out = self.self_attention(normed, normed, normed, src_mask)
        x = x + attn_out  # Residual connection
        
        # Sub-layer 2: Feed-forward network with residual connection
        normed = self.norm2(x)
        ff_out = self.feed_forward(normed)
        x = x + self.dropout(ff_out)  # Residual connection
        
        return x


class TritonDecoderLayer(nn.Module):
    """
    Single Decoder Layer with Triton-optimized components
    
    Paper Figure 1 (right): Decoder layer structure
    
    Flow: x -> Masked Self-Attn -> Add & Norm -> Cross-Attn -> Add & Norm -> FFN -> Add & Norm
    
    The decoder has two attention mechanisms:
    1. Masked self-attention: attends to previous decoder positions only
    2. Cross-attention: attends to encoder output
    """
    
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attention = TritonMultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = TritonMultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = TritonFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = TritonLayerNormModule(d_model)  # Before masked self-attention
        self.norm2 = TritonLayerNormModule(d_model)  # Before cross-attention
        self.norm3 = TritonLayerNormModule(d_model)  # Before FFN
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through decoder layer
        
        Args:
            x: Decoder input (batch, tgt_len, d_model)
            encoder_output: Output from encoder (batch, src_len, d_model)
            tgt_mask: Causal mask + padding mask for target
            src_mask: Padding mask for source (encoder output)
        
        Returns:
            output: (batch, tgt_len, d_model)
        """
        # Sub-layer 1: Masked multi-head self-attention
        # "Masked" means each position can only attend to earlier positions
        normed = self.norm1(x)
        self_attn_out = self.self_attention(normed, normed, normed, tgt_mask)
        x = x + self_attn_out
        
        # Sub-layer 2: Multi-head cross-attention (encoder-decoder attention)
        # Query from decoder, Key/Value from encoder
        normed = self.norm2(x)
        cross_attn_out = self.cross_attention(normed, encoder_output, encoder_output, src_mask)
        x = x + cross_attn_out
        
        # Sub-layer 3: Feed-forward network
        normed = self.norm3(x)
        ff_out = self.feed_forward(normed)
        x = x + self.dropout(ff_out)
        
        return x


# ==============================================================================
# Full Encoder and Decoder
# ==============================================================================

class TritonEncoder(nn.Module):
    """
    Complete Transformer Encoder with Triton kernels
    
    Paper Section 3.1: The encoder maps an input sequence to a sequence
    of continuous representations.
    
    Components:
    1. Token embedding: vocab -> d_model
    2. Positional encoding: adds position information
    3. N encoder layers (default 6)
    4. Final layer normalization
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        # Token embedding: converts token IDs to dense vectors
        self.embedding = nn.Embedding(config.vocab_size_src, config.d_model, padding_idx=config.pad_token_id)
        # Positional encoding: adds position information
        self.positional_encoding = PositionalEncoding(config.d_model, config.max_seq_len, config.dropout)
        
        # Stack of N encoder layers
        self.layers = nn.ModuleList([
            TritonEncoderLayer(config.d_model, config.num_heads, config.d_ff, config.dropout)
            for _ in range(config.num_encoder_layers)
        ])
        
        # Final layer normalization
        self.norm = TritonLayerNormModule(config.d_model)
        # Scaling factor for embeddings (paper Section 3.4)
        self.scale = math.sqrt(config.d_model)
    
    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode source sequence
        
        Args:
            src: Source token IDs (batch, src_len)
            src_mask: Padding mask
        
        Returns:
            encoder_output: (batch, src_len, d_model) - contextual representations
        """
        # Embed tokens and scale (paper Section 3.4)
        x = self.embedding(src) * self.scale
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Pass through all encoder layers
        for layer in self.layers:
            x = layer(x, src_mask)
        
        # Final normalization
        return self.norm(x)


class TritonDecoder(nn.Module):
    """
    Complete Transformer Decoder with Triton kernels
    
    Paper Section 3.1: The decoder generates an output sequence one element
    at a time, using the encoder output and previously generated symbols.
    
    Components:
    1. Token embedding: vocab -> d_model
    2. Positional encoding: adds position information
    3. N decoder layers (default 6) with masked self-attention + cross-attention
    4. Final layer normalization
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        # Token embedding for target language
        self.embedding = nn.Embedding(config.vocab_size_tgt, config.d_model, padding_idx=config.pad_token_id)
        self.positional_encoding = PositionalEncoding(config.d_model, config.max_seq_len, config.dropout)
        
        # Stack of N decoder layers
        self.layers = nn.ModuleList([
            TritonDecoderLayer(config.d_model, config.num_heads, config.d_ff, config.dropout)
            for _ in range(config.num_decoder_layers)
        ])
        
        self.norm = TritonLayerNormModule(config.d_model)
        self.scale = math.sqrt(config.d_model)
    
    def forward(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Decode target sequence given encoder output
        
        Args:
            tgt: Target token IDs (batch, tgt_len) - shifted right during training
            encoder_output: From encoder (batch, src_len, d_model)
            tgt_mask: Causal + padding mask
            src_mask: Padding mask for encoder output
        
        Returns:
            decoder_output: (batch, tgt_len, d_model)
        """
        # Embed and scale
        x = self.embedding(tgt) * self.scale
        x = self.positional_encoding(x)
        
        # Pass through all decoder layers
        for layer in self.layers:
            x = layer(x, encoder_output, tgt_mask, src_mask)
        
        return self.norm(x)


# ==============================================================================
# Full Transformer Model
# ==============================================================================

class TritonTransformer(nn.Module):
    """
    Complete Encoder-Decoder Transformer with Triton optimization
    
    Paper Figure 1: Full transformer architecture for sequence-to-sequence tasks.
    
    Used for machine translation: English -> German
    
    The model:
    1. Encodes source sentence (English) into contextual representations
    2. Decodes target sentence (German) autoregressively, attending to encoder output
    3. Projects final representations to vocabulary for next-token prediction
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.encoder = TritonEncoder(config)
        self.decoder = TritonDecoder(config)
        # Final linear layer: d_model -> vocab_size for next token prediction
        self.output_projection = nn.Linear(config.d_model, config.vocab_size_tgt)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform (helps training)"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def create_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """
        Create padding mask for source sequence
        
        Mask shape: (B, 1, 1, src_len) - broadcastable to attention shape
        1 = attend to this position, 0 = ignore (padding)
        """
        src_mask = (src != self.config.pad_token_id).unsqueeze(1).unsqueeze(2)
        return src_mask.to(torch.int32)
    
    def create_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """
        Create causal + padding mask for target sequence
        
        Paper Section 3.2.3: Masking
        
        Combines:
        1. Padding mask: ignore pad tokens
        2. Causal mask: position i can only attend to positions <= i
                        (prevents cheating by looking at future tokens)
        
        Mask shape: (B, 1, tgt_len, tgt_len)
        """
        batch_size, tgt_len = tgt.size()
        
        # Padding mask
        padding_mask = (tgt != self.config.pad_token_id).unsqueeze(1).unsqueeze(2)
        
        # Causal mask: lower triangular matrix
        # [[1, 0, 0, 0],
        #  [1, 1, 0, 0],
        #  [1, 1, 1, 0],
        #  [1, 1, 1, 1]]
        causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device)).bool()
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        
        # Combine masks
        tgt_mask = padding_mask & causal_mask
        return tgt_mask.to(torch.int32)
    
    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for training
        
        Args:
            src: Source token IDs (batch, src_len) - English
            tgt: Target token IDs (batch, tgt_len) - German (shifted right)
        
        Returns:
            logits: (batch, tgt_len, vocab_size_tgt) - next token predictions
        """
        # Create attention masks
        src_mask = self.create_src_mask(src)
        tgt_mask = self.create_tgt_mask(tgt)
        
        # Encode source
        encoder_output = self.encoder(src, src_mask)
        
        # Decode target
        decoder_output = self.decoder(tgt, encoder_output, tgt_mask, src_mask)
        
        # Project to vocabulary
        logits = self.output_projection(decoder_output)
        
        return logits
    
    def generate(
        self,
        src: torch.Tensor,
        max_len: int = 64,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Autoregressive generation for inference
        
        This is how the model translates at inference time:
        1. Encode the entire source sentence once
        2. Start with <bos> token
        3. Repeatedly: decode -> predict next token -> append to output
        4. Stop when <eos> is generated or max_len reached
        
        Args:
            src: Source token IDs (batch, src_len)
            max_len: Maximum generation length
            temperature: Sampling temperature (1.0 = greedy)
        
        Returns:
            generated: Generated token IDs (batch, generated_len)
        """
        self.eval()
        batch_size = src.size(0)
        device = src.device
        
        # Encode source once (reused for all decoding steps)
        src_mask = self.create_src_mask(src)
        encoder_output = self.encoder(src, src_mask)
        
        # Start with <bos> token
        generated = torch.full((batch_size, 1), self.config.bos_token_id, dtype=torch.long, device=device)
        
        # Generate tokens one at a time
        for _ in range(max_len - 1):
            tgt_mask = self.create_tgt_mask(generated)
            decoder_output = self.decoder(generated, encoder_output, tgt_mask, src_mask)
            
            # Get prediction for last position only
            logits = self.output_projection(decoder_output[:, -1, :]) / temperature
            next_token = logits.argmax(dim=-1, keepdim=True)  # Greedy decoding
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Stop if all sequences have generated <eos>
            if (next_token == self.config.eos_token_id).all():
                break
        
        return generated


# ==============================================================================
# Tokenizer and Dataset
# ==============================================================================
#
# These are not part of the transformer architecture itself, but are needed
# to prepare text data for the model.
#
# Tokenizer: Converts text to token IDs and back
# Dataset: Loads parallel text files and prepares training batches
# ==============================================================================

class SimpleTokenizer:
    """
    Simple word-level tokenizer
    
    For production, use SentencePiece or BPE tokenizers which handle
    unknown words better by breaking them into subwords.
    
    Special tokens:
      <pad> (0): Padding token
      <bos> (1): Beginning of sentence
      <eos> (2): End of sentence
      <unk> (3): Unknown word
    """
    
    def __init__(self, vocab_size: int, special_tokens: Dict[str, int]):
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens
        self.word2idx: Dict[str, int] = {}  # word -> token ID
        self.idx2word: Dict[int, str] = {}  # token ID -> word
        
        # Initialize with special tokens
        for token, idx in special_tokens.items():
            self.word2idx[token] = idx
            self.idx2word[idx] = token
    
    def build_vocab(self, sentences: List[str]):
        """Build vocabulary from training sentences"""
        counter = Counter()
        for sentence in sentences:
            tokens = self.tokenize(sentence)
            counter.update(tokens)
        
        # Add most common words up to vocab_size
        num_special = len(self.special_tokens)
        for word, _ in counter.most_common(self.vocab_size - num_special):
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
    
    def tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenization with lowercasing"""
        text = text.lower().strip()
        text = re.sub(r'[^\w\s.,!?]', '', text)
        return text.split()
    
    def encode(self, text: str, max_len: int, add_special: bool = True) -> List[int]:
        """Convert text to token IDs"""
        tokens = self.tokenize(text)
        if add_special:
            tokens = ['<bos>'] + tokens + ['<eos>']
        
        # Convert to IDs, unknown words get <unk>
        ids = [self.word2idx.get(t, self.special_tokens['<unk>']) for t in tokens]
        
        # Truncate or pad to max_len
        if len(ids) > max_len:
            ids = ids[:max_len]
        else:
            ids = ids + [self.special_tokens['<pad>']] * (max_len - len(ids))
        return ids
    
    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Convert token IDs back to text"""
        tokens = []
        for idx in ids:
            if idx in self.idx2word:
                token = self.idx2word[idx]
                if skip_special and token in self.special_tokens:
                    if token == '<eos>':
                        break
                    continue
                tokens.append(token)
        return ' '.join(tokens)
    
    def save(self, path: str):
        """Save vocabulary to file"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'word2idx': self.word2idx, 'vocab_size': self.vocab_size}, f)
    
    def load(self, path: str):
        """Load vocabulary from file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.word2idx = data['word2idx']
            self.idx2word = {int(v): k for k, v in self.word2idx.items()}


class TranslationDataset(Dataset):
    """
    Dataset for parallel text translation
    
    Loads aligned source and target sentence files where:
    - Line N of source file corresponds to line N of target file
    
    For training:
    - Input to decoder: [<bos>, token1, token2, ..., tokenN]
    - Target output: [token1, token2, ..., tokenN, <eos>]
    
    This is "teacher forcing": during training, we feed the ground truth
    previous tokens rather than the model's own predictions.
    """
    
    def __init__(
        self,
        src_file: str,
        tgt_file: str,
        src_tokenizer: SimpleTokenizer,
        tgt_tokenizer: SimpleTokenizer,
        max_len: int
    ):
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len = max_len
        
        # Load parallel sentences
        with open(src_file, 'r', encoding='utf-8') as f:
            self.src_sentences = [line.strip() for line in f if line.strip()]
        
        with open(tgt_file, 'r', encoding='utf-8') as f:
            self.tgt_sentences = [line.strip() for line in f if line.strip()]
        
        assert len(self.src_sentences) == len(self.tgt_sentences), \
            "Source and target files must have same number of lines"
    
    def __len__(self) -> int:
        return len(self.src_sentences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a training example
        
        Returns:
            src: Source token IDs
            tgt_input: Target input (shifted right, starts with <bos>)
            tgt_output: Target output (for loss computation, ends with <eos>)
        """
        src_ids = self.src_tokenizer.encode(self.src_sentences[idx], self.max_len)
        tgt_ids = self.tgt_tokenizer.encode(self.tgt_sentences[idx], self.max_len)
        
        # For decoder: input is [<bos>, tok1, tok2, ...], output is [tok1, tok2, ..., <eos>]
        tgt_input = tgt_ids[:-1]   # All except last
        tgt_output = tgt_ids[1:]   # All except first
        
        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_input, dtype=torch.long),
            torch.tensor(tgt_output, dtype=torch.long)
        )


# ==============================================================================
# Trainer
# ==============================================================================
#
# The training loop implements:
# - Cross-entropy loss (ignoring padding tokens)
# - AdamW optimizer (paper used Adam with custom learning rate schedule)
# - Gradient clipping (prevents exploding gradients)
# - Learning rate scheduling
# ==============================================================================

class Trainer:
    """
    Training loop for Triton transformer
    
    Paper Section 5.3 describes training:
    - Adam optimizer with β1=0.9, β2=0.98, ε=10^-9
    - Learning rate warmup then decay
    - Label smoothing (not implemented here)
    - Dropout = 0.1
    """
    
    def __init__(self, model: TritonTransformer, config: TransformerConfig):
        self.model = model
        self.config = config
        self.device = config.device
        
        self.model.to(self.device)
        
        # AdamW optimizer (Adam with decoupled weight decay)
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.98),  # Paper: β1=0.9, β2=0.98
            eps=1e-9            # Paper: ε=10^-9
        )
        
        # Cross-entropy loss, ignoring padding tokens
        self.criterion = nn.CrossEntropyLoss(ignore_index=config.pad_token_id)
        
        # Learning rate scheduler
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=10, T_mult=2)
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch, return average loss"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (src, tgt_input, tgt_output) in enumerate(dataloader):
            src = src.to(self.device)
            tgt_input = tgt_input.to(self.device)
            tgt_output = tgt_output.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(src, tgt_input)
            
            # Check for NaN (debugging)
            if torch.isnan(logits).any():
                print("NaN detected in logits")
                break
            
            # Compute cross-entropy loss
            # Reshape: (batch * seq_len, vocab_size) vs (batch * seq_len)
            loss = self.criterion(
                logits.view(-1, logits.size(-1)),
                tgt_output.view(-1)
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping (prevents exploding gradients)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            
            # Update weights
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % 100 == 0:
                print(f"  Batch {batch_idx + 1}, Loss: {loss.item():.4f}")
        
        return total_loss / num_batches
    
    def evaluate(self, dataloader: DataLoader) -> float:
        """Evaluate on validation set, return average loss"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for src, tgt_input, tgt_output in dataloader:
                src = src.to(self.device)
                tgt_input = tgt_input.to(self.device)
                tgt_output = tgt_output.to(self.device)
                
                logits = self.model(src, tgt_input)
                if torch.isnan(logits).any():
                  print("NaN detected in logits")
                  break

                loss = self.criterion(
                    logits.view(-1, logits.size(-1)),
                    tgt_output.view(-1)
                )
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: Optional[int] = None
    ):
        """Full training loop"""
        num_epochs = num_epochs or self.config.num_epochs
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 40)
            
            train_loss = self.train_epoch(train_loader)
            print(f"Train Loss: {train_loss:.4f}")
            
            if val_loader:
                val_loss = self.evaluate(val_loader)
                print(f"Val Loss: {val_loss:.4f}")
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint("best_model_triton.pt")
                    print("  Saved best model!")
        
        print("\nTraining complete!")
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, path)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


# ==============================================================================
# Main Entry Points
# ==============================================================================

def create_tokenizers(src_file: str, tgt_file: str, vocab_size: int):
    """Create and build tokenizers from training data"""
    special_tokens = {'<pad>': 0, '<bos>': 1, '<eos>': 2, '<unk>': 3}
    
    src_tokenizer = SimpleTokenizer(vocab_size, special_tokens)
    with open(src_file, 'r', encoding='utf-8') as f:
        src_sentences = [line.strip() for line in f if line.strip()]
    src_tokenizer.build_vocab(src_sentences)
    
    tgt_tokenizer = SimpleTokenizer(vocab_size, special_tokens)
    with open(tgt_file, 'r', encoding='utf-8') as f:
        tgt_sentences = [line.strip() for line in f if line.strip()]
    tgt_tokenizer.build_vocab(tgt_sentences)
    
    return src_tokenizer, tgt_tokenizer


def main():
    """Test Triton transformer with a forward and backward pass"""
    print("Triton-Optimized Transformer Translation Model")
    print("=" * 50)
    
    config = TransformerConfig()
    print(f"Device: {config.device}")
    print(f"Model: d_model={config.d_model}, heads={config.num_heads}")
    print(f"Layers: encoder={config.num_encoder_layers}, decoder={config.num_decoder_layers}")
    
    model = TritonTransformer(config)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params:,} ({num_params/1e6:.1f}M)")
    
    print("\n" + "=" * 50)
    print("Triton kernels:")
    print("  - Fused scaled dot-product attention")
    print("  - Layer normalization")
    print("  - Fused linear + ReLU")
    
    print("\n" + "=" * 50)
    print("Running forward pass test...")
   

 
    if config.device == "cuda":
        model.to(config.device)
        
        batch_size = 2
        src_len = 10
        tgt_len = 12
        
        dummy_src = torch.randint(4, config.vocab_size_src, (batch_size, src_len)).to(config.device)
        dummy_tgt = torch.randint(4, config.vocab_size_tgt, (batch_size, tgt_len)).to(config.device)
        
        # Warmup
        with torch.no_grad():
            _ = model(dummy_src, dummy_tgt)
        
        # Timed run
        torch.cuda.synchronize()
        import time
        start = time.time()
        
        with torch.no_grad():
            for _ in range(100):
                logits = model(dummy_src, dummy_tgt)
        
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        print(f"Input src shape: {dummy_src.shape}")
        print(f"Input tgt shape: {dummy_tgt.shape}")
        print(f"Output logits shape: {logits.shape}")
        print(f"100 forward passes: {elapsed:.3f}s ({elapsed*10:.2f}ms per pass)")
        print("Forward pass successful!")

        logits = model(dummy_src, dummy_tgt)
        loss = logits.sum()
        loss.backward()
        print("Backward pass successful!")
    else:
        print("CUDA not available - Triton requires GPU")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--train":
        # Training mode
        if len(sys.argv) < 4:
            print("Usage: python transformer_translation_triton.py --train <src_file> <tgt_file>")
            sys.exit(1)
        
        src_file = sys.argv[2]
        tgt_file = sys.argv[3]
        
        config = TransformerConfig()
        
        print("Building tokenizers...")
        src_tokenizer, tgt_tokenizer = create_tokenizers(
            src_file, tgt_file, config.vocab_size_src
        )
        
        print("Loading dataset...")
        dataset = TranslationDataset(
            src_file, tgt_file,
            src_tokenizer, tgt_tokenizer,
            config.max_seq_len
        )
        
        # Split into train/val (90/10)
        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print("Initializing model...")
        model = TritonTransformer(config)
        trainer = Trainer(model, config)
        
        print("Starting training...")
        trainer.train(train_loader, val_loader)
        
        # Save vocabularies
        src_tokenizer.save("src_vocab.json")
        tgt_tokenizer.save("tgt_vocab.json")
        print("Saved vocabularies!")
    else:
        main()
