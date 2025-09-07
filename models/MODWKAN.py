import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt  # For Maximal Overlap Discrete Wavelet Transform (MODWT) decomposition
from layers.Embed import DataEmbedding_wo_pos  # Embedding layer without positional encoding
from layers.StandardNorm import Normalize  # Custom normalization layer
from layers.ChebyKANLayer import ChebyKANLinear  # Chebyshev-based Kolmogorov-Arnold Network (KAN) linear layer


class ChebyKANLayer(nn.Module):
    """
    Chebyshev-based Kolmogorov-Arnold Network (KAN) Layer with DropKAN Regularization.
    Wraps the `ChebyKANLinear` layer to handle sequence-structured input by temporarily flattening 
    batch and sequence dimensions, enabling KAN operations on channel-wise features.

    Args:
        in_features (int): Number of input features per sequence element (i.e., channel dimension).
        out_features (int): Number of output features per sequence element.
        order (int): Degree of Chebyshev polynomials used in `ChebyKANLinear`.
        drop_type (str, optional): Type of DropKAN regularization (supports 'dropkanpa'/'dropkanps'). 
            Defaults to None (no DropKAN).
        drop_prob (float, optional): Dropout probability for DropKAN. Defaults to 0.5.
    """
    def __init__(self, in_features, out_features, order, drop_type=None, drop_prob=0.5):
        super().__init__()
        # Initialize ChebyKANLinear with DropKAN configuration
        self.fc1 = ChebyKANLinear(
            input_dim=in_features,
            output_dim=out_features,
            degree=order,
            drop_type=drop_type,
            drop_prob=drop_prob
        )
        
    def forward(self, x):
        """
        Forward pass of the ChebyKANLayer.
        
        Input:
            x (torch.Tensor): Input tensor with shape `[B, N, C]`, where:
                - B = Batch size,
                - N = Length of the input sequence,
                - C = Number of input channels (matches `in_features`).
        
        Output:
            torch.Tensor: Output tensor with shape `[B, N, out_features]`, maintaining batch and 
            sequence dimensions while transforming channel features via ChebyKAN.
        """
        B, N, C = x.shape
        # Flatten batch and sequence dimensions to [B*N, C] for ChebyKANLinear compatibility
        x_flattened = x.reshape(B*N, C)
        x_kan = self.fc1(x_flattened)
        # Reshape back to [B, N, out_features] to preserve sequence structure
        x_out = x_kan.reshape(B, N, -1).contiguous()
        return x_out


class FKAN(nn.Module):
    """
    Fusion KAN (FKAN) Module: Combines ChebyKAN-based channel mixing with depthwise 1D convolution
    to capture both non-linear feature interactions (via KAN) and local sequence patterns (via convolution).
    Integrates DropKAN regularization through the nested `ChebyKANLayer`.

    Args:
        d_model (int): Dimension of the model's feature space (consistent with embedding/output channels).
        seq_len (int): Length of the input sequence (unused in forward pass but retained for configuration).
        order (int): Degree of Chebyshev polynomials for the nested `ChebyKANLayer`.
        drop_type (str, optional): DropKAN regularization type (passed to `ChebyKANLayer`). Defaults to None.
        drop_prob (float, optional): DropKAN probability (passed to `ChebyKANLayer`). Defaults to 0.5.
    """
    def __init__(self, d_model, seq_len, order, drop_type=None, drop_prob=0.5):
        super().__init__()
        # KAN-based channel mixer (with DropKAN)
        self.channel_mixer = nn.Sequential(
            ChebyKANLayer(d_model, d_model, order, drop_type=drop_type, drop_prob=drop_prob)
        )
        # Depthwise 1D convolution for local sequence modeling (groups=d_model enforces depthwise behavior)
        self.conv = BasicConv(d_model, d_model, kernel_size=3, degree=order, groups=d_model)
        
    def forward(self, x):
        """
        Forward pass of the FKAN Module.
        
        Input:
            x (torch.Tensor): Input tensor with shape `[B, N, d_model]`, where:
                - B = Batch size,
                - N = Sequence length,
                - d_model = Model feature dimension.
        
        Output:
            torch.Tensor: Fused output tensor with shape `[B, N, d_model]`, computed as the element-wise
            sum of the KAN channel-mixed output and the convolution output.
        """
        # Non-linear channel mixing via KAN
        x_kan = self.channel_mixer(x)
        # Local sequence pattern modeling via depthwise convolution
        x_conv = self.conv(x)
        # Feature fusion via residual connection-style addition
        return x_kan + x_conv


class BasicConv(nn.Module):
    """
    Basic 1D Convolutional Module: Implements 1D convolution with optional batch normalization (BN),
    GELU activation, and dropout. Designed to process sequence data by transposing channel and sequence
    dimensions for compatibility with PyTorch's `nn.Conv1d`.

    Args:
        c_in (int): Number of input channels.
        c_out (int): Number of output channels.
        kernel_size (int): Size of the 1D convolution kernel.
        degree (int): Unused (retained for consistency with FKAN configuration).
        stride (int, optional): Convolution stride. Defaults to 1.
        padding (int, optional): Convolution padding (overridden to `kernel_size//2` for same-padding). 
            Defaults to 0.
        dilation (int, optional): Convolution dilation factor. Defaults to 1.
        groups (int, optional): Number of groups for grouped convolution (use `groups=c_in` for depthwise). 
            Defaults to 1.
        act (bool, optional): Whether to apply GELU activation. Defaults to False.
        bn (bool, optional): Whether to apply batch normalization. Defaults to False.
        bias (bool, optional): Whether to include a bias term in the convolution. Defaults to False.
        dropout (float, optional): Dropout probability. Defaults to 0.0.
    """
    def __init__(self, c_in, c_out, kernel_size, degree, stride=1, padding=0, 
                 dilation=1, groups=1, act=False, bn=False, bias=False, dropout=0.):
        super(BasicConv, self).__init__()
        self.out_channels = c_out
        # 1D convolution with same-padding (padding = kernel_size//2) to preserve sequence length
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=kernel_size, stride=stride, 
                             padding=kernel_size//2, dilation=dilation, groups=groups, bias=bias)
        # Optional batch normalization (applied on channel dimension)
        self.bn = nn.BatchNorm1d(c_out) if bn else None
        # Optional GELU activation
        self.act = nn.GELU() if act else None
        # Optional dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None
        
    def forward(self, x):
        """
        Forward pass of the BasicConv Module.
        
        Input:
            x (torch.Tensor): Input tensor with shape `[B, N, c_in]`, where:
                - B = Batch size,
                - N = Sequence length,
                - c_in = Number of input channels.
        
        Output:
            torch.Tensor: Convolved output tensor with shape `[B, N, c_out]`, with optional BN,
            activation, and dropout applied.
        """
        # Apply batch normalization (if enabled) before convolution
        if self.bn is not None:
            # BN expects shape [B, c_in, N], so transpose and re-transpose
            x = self.bn(x.transpose(-1, -2)).transpose(-1, -2)
        # Transpose to [B, c_in, N] for nn.Conv1d, then transpose back to [B, N, c_out]
        x = self.conv(x.transpose(-1, -2)).transpose(-1, -2)
        # Apply activation (if enabled)
        if self.act is not None:
            x = self.act(x)
        # Apply dropout (if enabled)
        if self.dropout is not None:
            x = self.dropout(x)
        return x


def symmetric_pad(x, pad_left, pad_right):
    """
    Symmetric Padding Helper Function: Applies reflection-style padding to the sequence dimension
    to avoid boundary artifacts (e.g., zero-padding edge effects).

    Args:
        x (torch.Tensor): Input tensor with shape `[B, C, N]`, where:
            - B = Batch size,
            - C = Number of channels,
            - N = Sequence length.
        pad_left (int): Number of padding elements to add to the start of the sequence.
        pad_right (int): Number of padding elements to add to the end of the sequence.
    
    Output:
        torch.Tensor: Padded tensor with shape `[B, C, N + pad_left + pad_right]`, where padding
        is generated by flipping the edge regions of the input sequence.
    """
    # Pad left by flipping the first `pad_left` elements of the sequence
    if pad_left > 0:
        left_pad = x[..., :pad_left].flip(-1)  # Flip along sequence dimension (-1)
        x = torch.cat([left_pad, x], dim=-1)
    # Pad right by flipping the last `pad_right` elements of the sequence
    if pad_right > 0:
        right_pad = x[..., -pad_right:].flip(-1)
        x = torch.cat([x, right_pad], dim=-1)
    return x


class MODWTDecomp(nn.Module):
    """
    MODWT (Maximal Overlap Discrete Wavelet Transform) Decomposition Module:
    Decomposes a time series into multi-scale wavelet coefficients (detail + approximation)
    using a pre-defined wavelet filter. Ensures all coefficients match the input sequence length.

    Args:
        configs (object): Configuration object containing:
            - wavelet_levels (int): Number of MODWT decomposition levels.
            - wavelet (str): Name of the wavelet filter (e.g., 'db4' for Daubechies-4).
    """
    def __init__(self, configs):
        super(MODWTDecomp, self).__init__()
        self.configs = configs
        self.wavelet_levels = configs.wavelet_levels
        self.wavelet_name = configs.wavelet
        
        # Load wavelet filter (low-pass: dec_lo; high-pass: dec_hi) and freeze as parameters
        wavelet = pywt.Wavelet(self.wavelet_name)
        self.dec_lo = nn.Parameter(torch.tensor(wavelet.dec_lo, dtype=torch.float32), requires_grad=False)
        self.dec_hi = nn.Parameter(torch.tensor(wavelet.dec_hi, dtype=torch.float32), requires_grad=False)
        
        self.filter_len = len(self.dec_lo)
        # Precompute padding for each decomposition level to preserve sequence length
        self.level_pads = []
        for level in range(self.wavelet_levels):
            filter_upsampled = self.upsample_filter(self.dec_lo, level)
            self.level_pads.append((len(filter_upsampled) - 1) // 2)

    def upsample_filter(self, filter, level):
        """
        Upsample Wavelet Filter: Upsamples a wavelet filter by inserting zeros between coefficients
        (required for MODWT's multi-scale decomposition).
        
        Args:
            filter (torch.Tensor): Original wavelet filter (low-pass or high-pass) with shape `[F]`,
                where F = filter length.
            level (int): MODWT decomposition level (determines upsampling factor = 2^level).
        
        Output:
            torch.Tensor: Upsampled filter with shape `[F + (F-1)*(2^level - 1)]`, where zeros are
            inserted at intervals of `2^level`.
        """
        if level == 0:
            return filter
        # Calculate length of upsampled filter
        upsample_len = len(filter) + (len(filter) - 1) * (2**level - 1)
        upsamped_filter = torch.zeros(upsample_len, device=filter.device)
        # Place original filter coefficients at positions 0, 2^level, 2*2^level, ...
        upsamped_filter[::2**level] = filter
        return upsamped_filter

    def ensure_length(self, x, target_length):
        """
        Adjust Sequence Length: Crops or pads the input tensor to match the target sequence length
        (uses symmetric padding for padding).
        
        Args:
            x (torch.Tensor): Input tensor with shape `[B, C, N]`, where N = current sequence length.
            target_length (int): Desired sequence length.
        
        Output:
            torch.Tensor: Adjusted tensor with shape `[B, C, target_length]`.
        """
        current_length = x.shape[-1]
        if current_length == target_length:
            return x
        # Crop if current length > target length (center crop)
        elif current_length > target_length:
            start = (current_length - target_length) // 2
            return x[..., start:start+target_length]
        # Pad if current length < target length (symmetric padding)
        else:
            pad_length = target_length - current_length
            pad_left = pad_length // 2
            pad_right = pad_length - pad_left
            return symmetric_pad(x, pad_left, pad_right)

    def modwt(self, x):
        """
        Core MODWT Decomposition: Computes multi-scale detail (d1-dL) and approximation (aL) coefficients.
        
        Input:
            x (torch.Tensor): Input tensor with shape `[B, C, T]`, where:
                - B = Batch size,
                - C = Number of channels,
                - T = Input sequence length.
        
        Output:
            list[torch.Tensor]: List of MODWT coefficients, where:
                - Elements 0 to (wavelet_levels-1): Detail coefficients (d1 to dL) with shape `[B, C, T]`,
                - Element wavelet_levels: Approximation coefficient (aL) with shape `[B, C, T]`.
        """
        B, C, T = x.shape
        coefficients = []
        current_signal = x  # Initial signal: input x
        
        for level in range(self.wavelet_levels):
            # Upsample filters to current decomposition level
            dec_lo_upsampled = self.upsample_filter(self.dec_lo, level)
            dec_hi_upsampled = self.upsample_filter(self.dec_hi, level)
            pad = self.level_pads[level]
            
            # Low-pass convolution (approximation coefficient: a_level)
            a_level = F.conv1d(
                current_signal, 
                dec_lo_upsampled.view(1, 1, -1).repeat(C, 1, 1),  # Repeat filter for each channel (grouped conv)
                padding=pad, 
                groups=C
            )
            # High-pass convolution (detail coefficient: d_level)
            d_level = F.conv1d(
                current_signal, 
                dec_hi_upsampled.view(1, 1, -1).repeat(C, 1, 1),
                padding=pad, 
                groups=C
            )
            
            # Ensure coefficients match input sequence length T
            a_level = self.ensure_length(a_level, T)
            d_level = self.ensure_length(d_level, T)
            
            coefficients.append(d_level)  # Store detail coefficient
            current_signal = a_level  # Use approximation as input for next level
        
        # Store final approximation coefficient
        current_signal = self.ensure_length(current_signal, T)
        coefficients.append(current_signal)
        return coefficients

    def forward(self, x):
        """
        Forward Pass of MODWTDecomp: Converts input from `[B, T, C]` to `[B, C, T]` for decomposition,
        then transposes coefficients back to `[B, T, C]`.
        
        Input:
            x (torch.Tensor): Input tensor with shape `[B, T, C]`, where:
                - B = Batch size,
                - T = Sequence length,
                - C = Number of channels.
        
        Output:
            list[torch.Tensor]: List of MODWT coefficients (detail + approximation) with shape `[B, T, C]`
            for each element (matches input dimension order).
        """
        B, T, C = x.shape
        # Transpose to [B, C, T] for MODWT decomposition
        x_transposed = x.permute(0, 2, 1)
        # Compute MODWT coefficients
        coefficients = self.modwt(x_transposed)
        # Transpose coefficients back to [B, T, C]
        coefficients_transposed = [coeff.permute(0, 2, 1) for coeff in coefficients]
        return coefficients_transposed


class WaveletMixing(nn.Module):
    """
    Wavelet Mixing Module: Processes MODWT coefficients (detail + approximation) using task-specific
    FKAN blocks (with DropKAN regularization) and reconstructs a unified signal via coefficient summation.
    Assigns higher ChebyKAN polynomial orders to finer-scale detail coefficients for enhanced non-linear modeling.

    Args:
        configs (object): Configuration object containing:
            - wavelet_levels (int): Number of MODWT decomposition levels (matches MODWTDecomp).
            - d_model (int): Model feature dimension (embedding size).
            - seq_len (int): Input sequence length.
            - base_kan_order (int): Base degree of Chebyshev polynomials for FKAN blocks.
            - kan_drop_type (str): DropKAN regularization type (passed to FKAN).
            - kan_drop_prob (float): DropKAN probability (passed to FKAN).
    """
    def __init__(self, configs):
        super(WaveletMixing, self).__init__()
        self.configs = configs
        self.wavelet_levels = configs.wavelet_levels
        self.num_detail_coeffs = configs.wavelet_levels  # Number of detail coefficients (d1-dL)
        self.approx_coeff_idx = self.num_detail_coeffs  # Index of approximation coefficient (aL)
        
        # DropKAN configuration (from global configs)
        self.drop_type = configs.kan_drop_type
        self.drop_prob = configs.kan_drop_prob
        
        # Initialize FKAN blocks for each coefficient (detail + approximation)
        self.kan_blocks = torch.nn.ModuleList()
        
        # FKAN for detail coefficients: Polynomial order increases with detail scale (finer scales = higher order)
        for i in range(self.num_detail_coeffs):
            kan_order = configs.base_kan_order + (self.num_detail_coeffs - i)
            self.kan_blocks.append(
                FKAN(
                    d_model=configs.d_model,
                    seq_len=configs.seq_len,
                    order=kan_order,
                    drop_type=self.drop_type,
                    drop_prob=self.drop_prob
                )
            )
        
        # FKAN for approximation coefficient (uses base polynomial order)
        self.kan_blocks.append(
            FKAN(
                d_model=configs.d_model,
                seq_len=configs.seq_len,
                order=configs.base_kan_order,
                drop_type=self.drop_type,
                drop_prob=self.drop_prob
            )
        )
    
    def ensure_length(self, x, target_length):
        """
        Adjust Sequence Length: Crops or pads the input tensor (shape `[B, N, C]`) to match target length
        (uses symmetric padding for padding).
        
        Args:
            x (torch.Tensor): Input tensor with shape `[B, N, C]`, where N = current sequence length.
            target_length (int): Desired sequence length.
        
        Output:
            torch.Tensor: Adjusted tensor with shape `[B, target_length, C]`.
        """
        current_length = x.shape[1]
        if current_length == target_length:
            return x
        # Center crop if current length > target length
        elif current_length > target_length:
            start = (current_length - target_length) // 2
            return x[:, start:start+target_length, :]
        # Symmetric padding if current length < target length
        else:
            pad_length = target_length - current_length
            pad_left = pad_length // 2
            pad_right = pad_length - pad_left
            # Transpose to [B, C, N] for symmetric_pad, then transpose back
            x_permuted = x.permute(0, 2, 1)
            x_padded = symmetric_pad(x_permuted, pad_left, pad_right)
            return x_padded.permute(0, 2, 1)

    def forward(self, coeff_list):
        """
        Forward Pass of WaveletMixing: Processes each MODWT coefficient with its dedicated FKAN block,
        ensures length consistency, and reconstructs the signal via coefficient summation.
        
        Input:
            coeff_list (list[torch.Tensor]): List of embedded MODWT coefficients, where each element has
            shape `[B, T, d_model]`:
                - B = Batch size,
                - T = Sequence length,
                - d_model = Model feature dimension.
        
        Output:
            tuple[list[torch.Tensor], torch.Tensor]:
                1. processed_coeffs (list[torch.Tensor]): List of FKAN-processed coefficients, each with
                   shape `[B, T, d_model]`.
                2. reconstructed (torch.Tensor): Reconstructed signal with shape `[B, T, d_model]`, computed
                   as the sum of all processed coefficients.
        """
        target_length = coeff_list[0].shape[1]
        # Validate all coefficients have the same sequence length
        for coeff in coeff_list:
            assert coeff.shape[1] == target_length, f"Coefficient length mismatch: {coeff.shape[1]} != {target_length}"
        
        # Process each coefficient with its dedicated FKAN block
        processed_coeffs = []
        for i, coeff in enumerate(coeff_list):
            coeff_processed = self.kan_blocks[i](coeff)
            coeff_processed = self.ensure_length(coeff_processed, target_length)
            processed_coeffs.append(coeff_processed)
        
        # Reconstruct unified signal by summing all processed coefficients
        reconstructed = torch.sum(torch.stack(processed_coeffs), dim=0)
        return processed_coeffs, reconstructed


class Model(nn.Module):
    """
    Main Time Series Forecasting Model: Integrates iterative MODWT decomposition, wavelet coefficient
    processing via FKAN (with DropKAN), and linear projection/prediction to generate long-term forecasts.
    Supports channel-wise processing and normalization to stabilize training.

    Args:
        configs (object): Configuration object containing:
            - task_name (str): Task type (only 'long_term_forecast' is supported).
            - seq_len (int): Length of the input sequence (encoder sequence length).
            - label_len (int): Length of the label sequence (unused for forecast-only mode).
            - pred_len (int): Length of the prediction sequence (output length).
            - enc_in (int): Number of input channels (features) in the time series.
            - d_model (int): Model feature dimension (embedding size).
            - embed (str): Type of embedding (passed to DataEmbedding_wo_pos).
            - freq (str): Temporal frequency (passed to DataEmbedding_wo_pos, e.g., 'h' for hourly).
            - dropout (float): Dropout probability for the embedding layer.
            - iteration_layers (int): Number of iterative MODWT-WaveletMixing blocks.
            - use_norm (int): Whether to use normalization (0 = no norm, 1 = use norm).
            - wavelet_levels (int): Number of MODWT decomposition levels (passed to MODWTDecomp).
            - wavelet (str): Wavelet filter name (passed to MODWTDecomp).
            - base_kan_order (int): Base ChebyKAN polynomial order (passed to WaveletMixing).
            - kan_drop_type (str): DropKAN type (passed to WaveletMixing).
            - kan_drop_prob (float): DropKAN probability (passed to WaveletMixing).
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        
        # Initialize core components
        self.modwt_decomp = MODWTDecomp(configs)  # MODWT decomposition module
        # Iterative WaveletMixing blocks (one per iteration layer)
        self.iteration_blocks = nn.ModuleList([
            WaveletMixing(configs) for _ in range(configs.iteration_layers)
        ])
        # Embedding layer (without positional encoding) for wavelet coefficients
        self.enc_embedding = DataEmbedding_wo_pos(1, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.iteration_layers = configs.iteration_layers
        
        # Per-channel normalization layers (one for input/output, others unused in current implementation)
        self.normalize_layers = torch.nn.ModuleList(
            [
                Normalize(
                    self.configs.enc_in, 
                    affine=True, 
                    non_norm=True if configs.use_norm == 0 else False
                ) for _ in range(configs.wavelet_levels + 1)
            ]
        )
        
        # Projection layer: Maps d_model back to 1 channel (per coefficient)
        self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)
        # Prediction layer: Maps input sequence length (seq_len) to prediction length (pred_len)
        self.predict_layer = nn.Linear(configs.seq_len, configs.pred_len)

    def ensure_length(self, x, target_length):
        """
        Adjust Sequence Length: Crops or pads the input tensor (shape `[B, N, C]`) to match target length
        (consistent with WaveletMixing's ensure_length method).
        
        Args:
            x (torch.Tensor): Input tensor with shape `[B, N, C]`.
            target_length (int): Desired sequence length.
        
        Output:
            torch.Tensor: Adjusted tensor with shape `[B, target_length, C]`.
        """
        current_length = x.shape[1]
        if current_length == target_length:
            return x
        elif current_length > target_length:
            start = (current_length - target_length) // 2
            return x[:, start:start+target_length, :]
        else:
            pad_length = target_length - current_length
            pad_left = pad_length // 2
            pad_right = pad_length - pad_left
            x_permuted = x.permute(0, 2, 1)
            x_padded = symmetric_pad(x_permuted, pad_left, pad_right)
            return x_padded.permute(0, 2, 1)

    def forecast(self, x_enc):
        """
        Long-Term Forecast Subroutine: Performs iterative MODWT decomposition, coefficient embedding,
        FKAN processing, coefficient merging, and final prediction.
        
        Input:
            x_enc (torch.Tensor): Encoder input tensor with shape `[B, seq_len, enc_in]`, where:
                - B = Batch size,
                - seq_len = Input sequence length,
                - enc_in = Number of input channels.
        
        Output:
            torch.Tensor: Forecast output tensor with shape `[B, pred_len, enc_in]`, where:
                - pred_len = Prediction sequence length,
                - enc_in = Number of output channels (matches input channels).
        """
        B, T, C = x_enc.size()  # T = seq_len, C = enc_in
        
        # Normalize input signal (using first normalization layer)
        x_enc_norm = self.normalize_layers[0](x_enc, 'norm')
        current_signal = x_enc_norm  # Initial signal: normalized input
        
        # Iterate over MODWT-WaveletMixing blocks
        for i in range(self.iteration_layers):
            # Step 1: Decompose current signal into MODWT coefficients (detail + approximation)
            coeff_list = self.modwt_decomp(current_signal)
            
            # Step 2: Process each channel's coefficients independently (embedding + FKAN + projection)
            processed_coeffs_list = []  # processed_coeffs_list[channel][coefficient_level]
            for c in range(C):
                # Extract coefficients for channel c (shape [B, T, 1] per coefficient)
                channel_coeffs = [coeff[:, :, c:c+1] for coeff in coeff_list]
                # Embed coefficients to d_model dimension (via DataEmbedding_wo_pos)
                embed_coeffs = [self.enc_embedding(coeff, None) for coeff in channel_coeffs]
                # Process embedded coefficients with WaveletMixing (FKAN + reconstruction)
                processed_coeffs, _ = self.iteration_blocks[i](embed_coeffs)
                # Project back from d_model to 1 channel (per coefficient)
                processed_coeffs_proj = [self.projection_layer(coeff) for coeff in processed_coeffs]
                processed_coeffs_list.append(processed_coeffs_proj)
            
            # Step 3: Merge coefficients across channels (reconstruct multi-channel signal)
            merged_coeffs = []
            for level in range(len(coeff_list)):
                # Collect coefficient level `level` from all channels
                channel_coeffs_level = [processed_coeffs_list[c][level] for c in range(C)]
                # Concatenate channels to form [B, T, C]
                merged_coeff_level = torch.cat(channel_coeffs_level, dim=2)
                merged_coeffs.append(merged_coeff_level)
            
            # Step 4: Reconstruct current signal by summing merged coefficients
            current_signal = torch.sum(torch.stack(merged_coeffs), dim=0)
            # Ensure signal matches input sequence length T
            current_signal = self.ensure_length(current_signal, T)
        
        # Step 5: Predict future sequence (map seq_len to pred_len)
        # Transpose to [B, C, T] for linear layer (operates on last dimension), then transpose back
        current_signal_transposed = current_signal.permute(0, 2, 1)
        pred_transposed = self.predict_layer(current_signal_transposed)
        pred = pred_transposed.permute(0, 2, 1)
        
        # Step 6: Denormalize to recover original signal scale
        dec_out = self.normalize_layers[0](pred, 'denorm')
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        Main Forward Pass: Dispatches to task-specific subroutines (only long-term forecast is supported).
        
        Args:
            x_enc (torch.Tensor): Encoder input with shape `[B, seq_len, enc_in]`.
            x_mark_enc (torch.Tensor): Encoder time markers (unused in current embedding).
            x_dec (torch.Tensor): Decoder input (unused for forecast-only mode).
            x_mark_dec (torch.Tensor): Decoder time markers (unused).
            mask (torch.Tensor, optional): Attention mask (unused). Defaults to None.
        
        Output:
            torch.Tensor: Forecast output with shape `[B, pred_len, enc_in]`.
        
        Raises:
            ValueError: If `task_name` is not 'long_term_forecast'.
        """
        if self.task_name == 'long_term_forecast':
            dec_out = self.forecast(x_enc)
            return dec_out  # Output shape: [B, pred_len, enc_in] (compatible with TILDE-Q loss)
        else:
            raise ValueError(f"Task '{self.task_name}' not implemented. Only 'long_term_forecast' is supported.")