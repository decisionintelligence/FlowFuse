import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Tuple


class DataEmbedding_inverted(nn.Module):

    def __init__(self, c_in, d_model, dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.value_embedding(x)
        return self.dropout(x)


class FullAttention(nn.Module):

    def __init__(self, attention_dropout=0.1):
        super(FullAttention, self).__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = 1. / math.sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        return V.contiguous()


class EncoderLayer(nn.Module):

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        d_keys = d_model // n_heads
        d_values = d_model // n_heads

        self.attention = FullAttention(attention_dropout=dropout)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        B, L, _ = x.shape
        H = self.n_heads

        queries = self.query_projection(x).view(B, L, H, -1)
        keys = self.key_projection(x).view(B, L, H, -1)
        values = self.value_projection(x).view(B, L, H, -1)

        out = self.attention(queries, keys, values)
        out = out.view(B, L, -1)
        new_x = self.out_projection(out)

        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y)


class AnomalyDetectionTransformer(nn.Module):

    def __init__(self, seq_len, n_features, d_model=128, d_ff=512, e_layers=2, n_heads=8,
                 dropout=0.1, activation='gelu'):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features

        self.enc_embedding = DataEmbedding_inverted(seq_len, d_model, dropout)

        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout, activation)
            for _ in range(e_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, seq_len, bias=True)

    def forward(self, x_enc):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, L, N = x_enc.shape

        enc_out = self.enc_embedding(x_enc)

        for layer in self.encoder_layers:
            enc_out = layer(enc_out)

        enc_out = self.norm(enc_out)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        dec_out = dec_out * stdev[:, 0:1, :].expand(-1, L, -1)
        dec_out = dec_out + means[:, 0:1, :].expand(-1, L, -1)

        return dec_out


class TimeTransformerReconstructionModule(nn.Module):

    def __init__(self, seq_len: int, n_features: int, device: torch.device = None, **transformer_params):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        filtered_params = {k: v for k, v in transformer_params.items()
                           if k not in ['factor', 'output_attention']}

        self.model = AnomalyDetectionTransformer(
            seq_len, n_features, **filtered_params
        ).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = x.reshape(batch_size, self.seq_len, self.n_features)
        return self.model(x)

    def compute_scores(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        self.eval()
        with torch.no_grad():
            x_reconstructed = self.forward(x)
            x = x.reshape(-1, self.seq_len, self.n_features)
            errors = (x - x_reconstructed) ** 2
            return errors.mean(dim=1)


class FrequencyTransformerReconstructionModule(nn.Module):

    def __init__(self, seq_len: int, n_features: int, device: torch.device = None,
                 fft_mode: str = "fft", **transformer_params):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.fft_mode = fft_mode

        if self.fft_mode == "fft":
            self.fft = torch.fft.fft
            self.ifft = torch.fft.ifft
            self.freq_len = seq_len
        elif self.fft_mode == "rfft":
            self.fft = torch.fft.rfft
            self.ifft = torch.fft.irfft
            self.freq_len = seq_len // 2 + 1
        else:
            raise ValueError(f"FFT mode {fft_mode} not supported. Use 'fft' or 'rfft'")

        filtered_params = {k: v for k, v in transformer_params.items()
                           if k not in ['factor', 'output_attention']}

        self.model = AnomalyDetectionTransformer(
            self.freq_len * 2, n_features, **filtered_params
        ).to(self.device)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        x = x.reshape(batch_size, self.seq_len, self.n_features)

        x_fft = self.fft(x, dim=1)
        x_freq_concat = torch.cat([x_fft.real, x_fft.imag], dim=1)

        x_freq_reconstructed = self.model(x_freq_concat)

        x_real_reconstructed = x_freq_reconstructed[:, :self.freq_len, :]
        x_imag_reconstructed = x_freq_reconstructed[:, self.freq_len:, :]
        x_fft_reconstructed = torch.complex(x_real_reconstructed, x_imag_reconstructed)

        if self.fft_mode == "rfft":
            x_reconstructed = self.ifft(x_fft_reconstructed, n=self.seq_len, dim=1)
        else:
            x_reconstructed = self.ifft(x_fft_reconstructed, dim=1).real

        return x_reconstructed, x_fft_reconstructed

    def compute_frequency_loss(self, original: torch.Tensor, reconstructed_fft: torch.Tensor) -> torch.Tensor:
        original = original.reshape(-1, self.seq_len, self.n_features)
        original_fft = self.fft(original, dim=1)
        error = (original_fft - reconstructed_fft).abs() ** 2
        return error.mean()

    def compute_scores(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        self.eval()
        with torch.no_grad():
            batch_size = 512
            error_scores = []

            for i in range(0, len(x), batch_size):
                batch = x[i:i + batch_size]
                _, reconstructed_fft = self.forward(batch)

                batch = batch.reshape(-1, self.seq_len, self.n_features)
                original_fft = self.fft(batch, dim=1)

                error = (original_fft - reconstructed_fft).abs() ** 2
                batch_errors = error.mean(dim=1)
                error_scores.append(batch_errors)

            return torch.cat(error_scores)