import torch

PI = 3.141592653589793

def amp_loss(outputs, targets):
    """Amplitude loss: Measures consistency via normalized cross-correlation (NCC)"""
    # Input shape: [B, T, C] -> Permute to [B, C, T] for FFT operation
    B, T, C = outputs.shape
    outputs = outputs.permute(0, 2, 1)  # [B, C, T]
    targets = targets.permute(0, 2, 1)  # [B, C, T]
    
    # Compute FFT size as next power of 2 for efficient computation
    fft_size = 1 << (2 * T - 1).bit_length()
    out_fourier = torch.fft.fft(outputs, fft_size, dim=-1)
    tgt_fourier = torch.fft.fft(targets, fft_size, dim=-1)

    # Compute L2 norm for normalization (shape: [B, C, 1])
    out_norm = torch.norm(outputs, dim=-1, keepdim=True)
    tgt_norm = torch.norm(targets, dim=-1, keepdim=True)

    # Compute normalized autocorrelation of target
    auto_corr = torch.fft.ifft(tgt_fourier * tgt_fourier.conj(), dim=-1).real
    auto_corr = torch.cat([auto_corr[..., -(T-1):], auto_corr[..., :T]], dim=-1)  # Align to [0, 2T-2] lags
    nac_tgt = auto_corr / (tgt_norm * tgt_norm)

    # Compute normalized cross-correlation between output and target
    cross_corr = torch.fft.ifft(tgt_fourier * out_fourier.conj(), dim=-1).real
    cross_corr = torch.cat([cross_corr[..., -(T-1):], cross_corr[..., :T]], dim=-1)  # Align lags
    nac_out = cross_corr / (tgt_norm * out_norm)

    # Return mean absolute difference between two normalized correlations
    return torch.mean(torch.abs(nac_tgt - nac_out))


def ashift_loss(outputs, targets):
    """Amplitude shift loss: Enforces invariance to global amplitude scaling"""
    # Input shape: [B, T, C]
    B, T, C = outputs.shape
    distance = outputs - targets  # Compute point-wise error between output and target
    softmax_dist = torch.softmax(distance, dim=1)  # Softmax over time dimension to normalize error
    # Penalize deviation from uniform distribution (1/T)
    return T * torch.mean(torch.abs(1/T - softmax_dist))


def phase_loss(outputs, targets):
    """Phase loss: Ensures invariance to phase shifts and uniform amplitude scaling"""
    # Input shape: [B, T, C] -> Permute to [B, C, T] for FFT operation
    B, T, C = outputs.shape
    outputs = outputs.permute(0, 2, 1)  # [B, C, T]
    targets = targets.permute(0, 2, 1)  # [B, C, T]
    
    # Compute Fourier transform of output and target
    out_fourier = torch.fft.fft(outputs, dim=-1)
    tgt_fourier = torch.fft.fft(targets, dim=-1)
    
    # Compute energy of target Fourier coefficients (real^2 + imag^2)
    tgt_fourier_energy = (tgt_fourier.real ** 2 + tgt_fourier.imag ** 2)
    
    # Generate mask for dominant frequencies
    k = max(int(T ** 0.5), 1)  # Keep at least 1 dominant frequency
    _, topk_indices = torch.topk(tgt_fourier_energy, k=k, dim=-1)  # Get top-k high-energy frequencies
    mask = torch.zeros_like(tgt_fourier_energy, dtype=torch.bool)
    mask.scatter_(dim=-1, index=topk_indices, value=True)  # Mark top-k frequencies
    mask = mask | (tgt_fourier_energy > T)  # Add frequencies with energy > T to mask
    mask[..., 0] = True  # Preserve DC component (0-frequency)
    
    # Normalize mask weights to balance contribution across channels
    mask_float = mask.float()
    mask_float = mask_float / torch.mean(mask_float, dim=-1, keepdim=True)
    
    # Compute error for dominant frequencies (masked)
    ae = torch.abs(out_fourier - tgt_fourier) * mask_float.unsqueeze(-1)  # Broadcast mask to complex dim
    ae = torch.mean(torch.abs(ae))
    
    # Compute suppression error for non-dominant frequencies
    not_mask = (~mask).float()
    if torch.mean(not_mask) > 0:  # Avoid division by zero if no non-dominant frequencies
        not_mask = not_mask / torch.mean(not_mask, dim=-1, keepdim=True)
    zero_error = torch.abs(out_fourier) * not_mask.unsqueeze(-1)  # Penalize non-dominant frequency energy
    zero_error = torch.mean(torch.abs(zero_error))
    
    # Normalize loss by sqrt(T) for stability
    return (ae + zero_error) / (T ** 0.5)


def tildeq_loss(outputs, targets, alpha=0.5, gamma=0.01):
    """
    TILDE-Q combined loss function: Integrates amplitude shift, phase, and amplitude consistency losses.
    
    Args:
        outputs (torch.Tensor): Model predictions with shape [B, T, C] (B=batch, T=time, C=channels)
        targets (torch.Tensor): Ground truth with shape [B, T, C]
        alpha (float): Weight balancing amplitude shift loss (α) and phase loss (1-α)
        gamma (float): Weight for amplitude consistency loss (amp_loss)
    
    Returns:
        torch.Tensor: Scalar combined loss
    """
    # Ensure input dimensions are valid (3D: [B, T, C])
    assert outputs.dim() == 3 and targets.dim() == 3, \
        f"TILDE-Q loss requires 3D inputs [B, T, C], got outputs shape {outputs.shape}"
    
    # Compute individual loss components
    l_ashift = ashift_loss(outputs, targets)
    l_phase = phase_loss(outputs, targets)
    l_amp = amp_loss(outputs, targets)
    
    # Combine losses with specified weights
    total_loss = alpha * l_ashift + (1 - alpha) * l_phase + gamma * l_amp
    return total_loss