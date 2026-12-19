"""PyTorch architectures for SMS spam classification.

Three self-implemented networks are provided:

* ``TextCNN``: multi-kernel convolutional encoder (Kim, 2014 style).
* ``BiGRUAttention``: bidirectional GRU with additive attention pooling.
* ``HybridSpamNet``: shared embedding, multi-kernel CNN branch and
  BiGRU-attention branch, concatenated before the classifier.

All models accept padded integer token ids and return raw logits for
``CrossEntropyLoss``.  The recurrent models can also expose their attention
weights for interpretability analyses.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_filters: int = 128,
        kernel_sizes: tuple[int, ...] = (2, 3, 4, 5),
        num_classes: int = 2,
        dropout: float = 0.5,
        pad_index: int = 0,
    ) -> None:
        super().__init__()
        self.pad_index = pad_index
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_index)
        self.embed_dropout = nn.Dropout(dropout)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2)
                for k in kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(num_filters * len(kernel_sizes), 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        embedded = self.embed_dropout(embedded).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            activated = F.relu(conv(embedded))
            pooled.append(activated.max(dim=2).values)
        return torch.cat(pooled, dim=1)

    def forward(self, input_ids: torch.Tensor, lengths=None, return_attention=False):
        features = self.dropout(self.encode(input_ids))
        logits = self.classifier(features)
        if return_attention:
            zeros = input_ids.new_zeros((input_ids.size(0), input_ids.size(1)), dtype=torch.float)
            return logits, zeros
        return logits


class BiGRUAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        attention_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.5,
        pad_index: int = 0,
    ) -> None:
        super().__init__()
        self.pad_index = pad_index
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_index)
        self.embed_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attn_proj = nn.Linear(hidden_dim * 2, attention_dim)
        self.attn_score = nn.Linear(attention_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def encode(self, input_ids: torch.Tensor, return_attention: bool = False):
        embedded = self.embed_dropout(self.embedding(input_ids))
        outputs, _ = self.gru(embedded)
        mask = input_ids != self.pad_index
        scores = self.attn_score(torch.tanh(self.attn_proj(outputs))).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), outputs).squeeze(1)
        if return_attention:
            return context, weights
        return context

    def forward(self, input_ids: torch.Tensor, lengths=None, return_attention=False):
        if return_attention:
            context, weights = self.encode(input_ids, return_attention=True)
            logits = self.classifier(self.dropout(context))
            return logits, weights
        context = self.encode(input_ids)
        return self.classifier(self.dropout(context))


class HybridSpamNet(nn.Module):
    """TextCNN + BiGRU with attention-based token pooling.

    ``use_attention=False`` replaces attention with masked mean pooling and is
    used as the architecture ablation in the report.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_filters: int = 128,
        kernel_sizes: tuple[int, ...] = (2, 3, 4, 5),
        hidden_dim: int = 128,
        attention_dim: int = 128,
        fusion_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.5,
        pad_index: int = 0,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.pad_index = pad_index
        self.use_attention = use_attention
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_index)
        self.embed_dropout = nn.Dropout(dropout)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2)
                for k in kernel_sizes
            ]
        )
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        if use_attention:
            self.attn_proj = nn.Linear(hidden_dim * 2, attention_dim)
            self.attn_score = nn.Linear(attention_dim, 1)
        self.cnn_dim = num_filters * len(kernel_sizes)
        self.fusion = nn.Sequential(
            nn.Linear(self.cnn_dim + hidden_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )

    def encode(self, input_ids: torch.Tensor, return_attention: bool = False):
        embedded = self.embed_dropout(self.embedding(input_ids))
        conv_input = embedded.transpose(1, 2)
        cnn_features = torch.cat(
            [F.relu(conv(conv_input)).max(dim=2).values for conv in self.convs],
            dim=1,
        )
        gru_outputs, _ = self.gru(embedded)
        mask = input_ids != self.pad_index
        if self.use_attention:
            scores = self.attn_score(torch.tanh(self.attn_proj(gru_outputs))).squeeze(-1)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=1)
            context = torch.bmm(weights.unsqueeze(1), gru_outputs).squeeze(1)
        else:
            weights = mask.float() / mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            context = torch.bmm(weights.unsqueeze(1), gru_outputs).squeeze(1)
        features = torch.cat([cnn_features, context], dim=1)
        if return_attention:
            return features, weights
        return features

    def forward(self, input_ids: torch.Tensor, lengths=None, return_attention=False):
        if return_attention:
            features, weights = self.encode(input_ids, return_attention=True)
            return self.fusion(features), weights
        return self.fusion(self.encode(input_ids))


def build_model(name: str, **kwargs) -> nn.Module:
    if name == "textcnn":
        return TextCNN(**kwargs)
    if name == "bigru_attention":
        return BiGRUAttention(**kwargs)
    if name == "hybrid":
        return HybridSpamNet(**kwargs)
    if name == "hybrid_noattn":
        return HybridSpamNet(**kwargs, use_attention=False)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
