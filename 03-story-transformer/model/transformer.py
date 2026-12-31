"""預測下一個 token 的小型 Transformer 語言模型。介面和 docstring 來自課程起始碼。"""

import math

import torch
from torch import nn

if __package__:
    from .layers import EndingAdapter, TransformerBlock
else:
    from layers import EndingAdapter, TransformerBlock


class StoryTransformerLM(nn.Module):
    """Autoregressive language model over a fixed token vocabulary."""

    def __init__(
        self,
        vocab_size,
        max_len,
        d_model,
        n_heads,
        n_layers,
        d_ff,
        dropout,
        pad_id,
        use_causal_mask=True,
        tie_weights=False,
        ending_adapter=False,
        adapter_dim=64,
        sep_id=None,
        n_context_sentences=4,
    ):
        """Args:
            vocab_size: Number of tokens in the vocabulary.
            max_len: Maximum supported sequence length.
            d_model: Model feature dimension; divisible by n_heads.
            n_heads: Number of attention heads per block.
            n_layers: Number of Transformer blocks.
            d_ff: Intermediate feed-forward feature dimension.
            dropout: Dropout probability in [0, 1).
            pad_id: Padding token ID in [0, vocab_size).
            use_causal_mask: False 只給 causal mask 對照實驗用。
            tie_weights: True 時輸出層和 token embedding 共用權重（M2）。
            ending_adapter: True 時在最後一個 block 後加結局 adapter（M3）。
            adapter_dim: adapter 中間層的維度。
            sep_id: SEP 的 token ID，用 ending_adapter 時一定要給。
            n_context_sentences: 前文有幾句；看過這麼多個 SEP 之後就是結局。
        """
        super().__init__()
        self.max_len = max_len
        self.pad_id = pad_id
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)  # 可學習的絕對位置編碼
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout, causal=use_causal_mask)
             for _ in range(n_layers)]
        )
        self.sep_id = sep_id
        self.n_context_sentences = n_context_sentences
        if ending_adapter:
            if sep_id is None:
                raise ValueError("ending_adapter 需要 sep_id")
            self.ending_adapter = EndingAdapter(d_model, adapter_dim, dropout)
        else:
            self.ending_adapter = None
        self.ln_f = nn.LayerNorm(d_model)  # Pre-LN 最後要再補一次 LayerNorm
        self.head = nn.Linear(d_model, vocab_size)

        self.apply(self._init_weights)
        if tie_weights:
            self.head.weight = self.token_emb.weight  # 同一個 Parameter，參數量只算一次
        if self.ending_adapter is not None:
            self.ending_adapter.zero_init()
        # 殘差分支的輸出投影再縮小 1/sqrt(2 * n_layers)，層數多時殘差流比較不會變大
        for block in self.blocks:
            for proj in (block.attn.out_proj, block.ffn.fc2):
                nn.init.normal_(proj.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))

    @staticmethod
    def _init_weights(module):
        # Linear、Embedding 用 N(0, 0.02)，bias 設 0
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        """Args:
            input_ids: LongTensor [B, T] with token IDs in [0, vocab_size),
                where 1 <= T <= max_len.

        Returns:
            Raw floating-point logits [B, T, vocab_size], without softmax.
            Position t predicts the token following input_ids[:, t].
            Future tokens and padding keys must not affect valid positions.
        """
        B, T = input_ids.shape
        if T > self.max_len:
            raise ValueError(f"序列長度 {T} 超過 max_len {self.max_len}")

        pad_mask = input_ids.ne(self.pad_id)
        positions = torch.arange(T, device=input_ids.device)
        x = self.emb_dropout(self.token_emb(input_ids) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x, pad_mask)
        if self.ending_adapter is not None:
            # 數到目前為止（含自己）出現幾個 SEP，只看過去的 token，不會偷看答案
            sep_count = input_ids.eq(self.sep_id).cumsum(dim=1)
            x = self.ending_adapter(x, sep_count >= self.n_context_sentences)
        return self.head(self.ln_f(x))


def build_model(config):
    """Return an nn.Module from a dictionary of StoryTransformerLM arguments."""
    return StoryTransformerLM(**config)
