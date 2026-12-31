"""Transformer 的各層。類別名稱和介面是課程起始碼（內容留白），計算部分由 Claude Code 依指示實作；EndingAdapter 是課程要求之外加的。"""
import math

import torch
from torch import nn


class MultiHeadCausalSelfAttention(nn.Module):
    # softmax(QK^T / sqrt(d_head) + M) V，M 在 softmax 前擋掉未來的 key 和 padding 的 key

    def __init__(self, d_model, n_heads, dropout, causal=True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model 必須能被 n_heads 整除")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal  # 只有 causal mask 對照實驗會設成 False

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None):
        # x: [B, T, d_model]；pad_mask: [B, T]，True 是真的 token，False 是 padding
        B, T, _ = x.shape

        def split_heads(t):  # [B, T, d_model] -> [B, h, T, d_head]
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q = split_heads(self.q_proj(x))
        k = split_heads(self.k_proj(x))
        v = split_heads(self.v_proj(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # [B, h, T(query), T(key)]

        allowed = torch.ones(1, 1, T, T, dtype=torch.bool, device=x.device)
        if self.causal:
            allowed = allowed & torch.tril(allowed)  # query i 只能看 key 0..i
        if pad_mask is not None:
            allowed = allowed & pad_mask.view(B, 1, 1, T)
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)

        attn = self.attn_dropout(torch.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, -1)  # 把 head 接回去
        return self.resid_dropout(self.out_proj(out))


class FeedForward(nn.Module):
    # d_model -> d_ff -> d_model，GELU

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    # Pre-LN：x = x + Attn(LN(x))，x = x + FFN(LN(x))

    def __init__(self, d_model, n_heads, d_ff, dropout, causal=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadCausalSelfAttention(d_model, n_heads, dropout, causal=causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, pad_mask=None):
        x = x + self.attn(self.ln1(x), pad_mask)
        x = x + self.ffn(self.ln2(x))
        return x


class EndingAdapter(nn.Module):
    # M3 用的結局 adapter：x + mask * up(GELU(down(LN(x))))，只加在預測第 5 句的位置
    # up 初始化成 0，所以剛開始訓練時跟 M2 一模一樣

    def __init__(self, d_model, adapter_dim, dropout):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, adapter_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(adapter_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def zero_init(self):
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, ending_mask):
        # ending_mask: [B, T]，True 表示這個位置在預測第 5 句（含 EOS）
        delta = self.dropout(self.up(self.act(self.down(self.ln(x)))))
        return x + delta * ending_mask.unsqueeze(-1).to(x.dtype)
