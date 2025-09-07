import torch
import torch.nn as nn


class ChebyKANLinear(nn.Module):
    """
    Chebyshev Polynomial-based Kolmogorov-Arnold Network (KAN) Linear Layer.
    Implements non-linear feature mapping using Chebyshev polynomials (defined on [-1, 1]),
    integrated with DropKAN regularization (two variants) and optional feature fusion via pre/post-multiplication.
    Improves numerical stability by using mean aggregation (instead of sum) for polynomial coefficients.
    """
    def __init__(self, input_dim, output_dim, degree, drop_type=None, drop_prob=0.5):
        super(ChebyKANLinear, self).__init__()
        self.inputdim = input_dim  # Number of input features
        self.outdim = output_dim    # Number of output features
        self.degree = degree        # Maximum degree of Chebyshev polynomials (T_0 to T_degree)
        
        # DropKAN regularization configuration
        self.drop_type = drop_type  # DropKAN variant: None, 'dropkanpa' (post-activation), or 'dropkanps' (post-spline)
        self.drop_prob = drop_prob  # Dropout probability for DropKAN
        if drop_type is not None and drop_type not in ['dropkanpa', 'dropkanps']:
            raise ValueError("drop_type must be None, 'dropkanpa', or 'dropkanps'")

        # Chebyshev polynomial coefficients: shape [input_dim, output_dim, degree+1]
        self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
        self.epsilon = 1e-7  # Avoids numerical instability in acos (prevents ±1 inputs)
        # Optional feature fusion flags (pre-mul: input features; post-mul: output features)
        self.pre_mul = False
        self.post_mul = False
        
        # Initialize coefficients with normal distribution (scaled by input/degree size)
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1 / (input_dim * (degree + 1)))
        # Buffer for polynomial degrees (0 to 'degree'): avoids recomputing in forward pass
        self.register_buffer("arange", torch.arange(0, degree + 1, 1))

    def forward(self, x):
        """
        Forward pass: Maps input features to output via Chebyshev polynomial interpolation + DropKAN.
        
        Input:
            x (torch.Tensor): Input tensor with shape `[B, input_dim]`, where B = batch size.
        
        Output:
            torch.Tensor: Output tensor with shape `[B, output_dim]` after non-linear mapping.
        """
        b, c_in = x.shape  # b = batch size, c_in = input_dim (sanity check)
        
        # Optional pre-multiplication: fuse input features (even-odd pairs) to reduce dimension
        if self.pre_mul:
            mul_1 = x[:, ::2]       # Even-indexed input features
            mul_2 = x[:, 1::2]      # Odd-indexed input features
            mul_res = mul_1 * mul_2 # Feature fusion via element-wise multiplication
            x = torch.concat([x[:, :x.shape[1]//2], mul_res])  # Concatenate original (half) + fused features

        # Step 1: Reshape input to [B, input_dim, degree+1] (expand for polynomial degrees)
        x = x.view((b, c_in, 1)).expand(-1, -1, self.degree + 1)
        # Step 2: Normalize input to [-1, 1] (Chebyshev polynomial domain) via tanh
        x = torch.tanh(x)
        # Step 3: Convert to Chebyshev polynomial argument (θ = arccos(x))
        x = torch.acos(x.clamp(-1 + self.epsilon, 1 - self.epsilon))  # Clamp avoids acos(±1) instability
        # Step 4: Compute Chebyshev polynomials (T_n(θ) = cos(nθ))
        x = x * self.arange  # Multiply θ by degree n (shape remains [B, input_dim, degree+1])
        x = x.cos()          # Final polynomial values: T_n(x)

        # Step 5: Apply DropKANps (post-spline masking): mask polynomial outputs during training
        if self.training and self.drop_type == 'dropkanps':
            # Binary mask: [B, input_dim, 1] (broadcasts to [B, input_dim, degree+1])
            mask = torch.bernoulli(torch.full((x.shape[0], x.shape[1], 1), 1 - self.drop_prob, device=x.device))
            x = x * mask  # No scaling needed (Chebyshev polynomials have zero mean)

        # Step 6: Chebyshev interpolation: multiply polynomials by coefficients + sum over degrees
        # Einsum: [B, input_dim, degree+1] × [input_dim, output_dim, degree+1] → [B, input_dim, output_dim]
        x_coeff = torch.einsum("bid,iod->bio", x, self.cheby_coeffs)

        # Step 7: Apply DropKANpa (post-activation masking): mask interpolated values + scale
        if self.training and self.drop_type == 'dropkanpa':
            # Binary mask: [B, input_dim, 1] (broadcasts to [B, input_dim, output_dim])
            mask = torch.bernoulli(torch.full((x_coeff.shape[0], x_coeff.shape[1], 1), 1 - self.drop_prob, device=x.device))
            x_coeff = x_coeff * mask
            # Scale to preserve expected value (avoids training-test discrepancy)
            x_coeff = x_coeff / (1 - self.drop_prob + self.epsilon)

        # Step 8: Aggregate over input dimensions (mean instead of sum for stability, per paper improvements)
        y = x_coeff.sum(dim=1) / self.inputdim  # Sum over input_dim → [B, output_dim], then normalize by input size
        y = y.view(-1, self.outdim)  # Ensure output shape [B, output_dim]

        # Optional post-multiplication: fuse output features (even-odd pairs) to reduce dimension
        if self.post_mul:
            mul_1 = y[:, ::2]       # Even-indexed output features
            mul_2 = y[:, 1::2]      # Odd-indexed output features
            mul_res = mul_1 * mul_2 # Feature fusion via element-wise multiplication
            y = torch.concat([y[:, :y.shape[1]//2], mul_res])  # Concatenate original (half) + fused features
        
        return y