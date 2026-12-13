import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention computed for all heads at once with PyTorch's fused
    scaled_dot_product_attention (flash / memory-efficient kernels on GPU).
    Cross-attention: queries come from x, keys/values from context.
    """
    def __init__(self, n_embed, n_heads, dropout, causal=False):
        super().__init__()
        if n_embed % n_heads != 0:
            raise ValueError("n_embed must be divisible by n_heads.")
        self.n_heads = n_heads
        self.causal = causal
        self.dropout_p = dropout
        self.query = nn.Linear(n_embed, n_embed, bias=False)
        self.key = nn.Linear(n_embed, n_embed, bias=False)
        self.value = nn.Linear(n_embed, n_embed, bias=False)
        self.projection = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x):
        batch, length, channels = x.shape
        return x.view(batch, length, self.n_heads, channels // self.n_heads).transpose(1, 2)

    def forward(self, x, context=None):
        if context is None:
            context = x

        q = self._split_heads(self.query(x))
        k = self._split_heads(self.key(context))
        v = self._split_heads(self.value(context))

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=self.causal,
        )
        batch, heads, length, head_size = out.shape
        out = out.transpose(1, 2).reshape(batch, length, heads * head_size)
        return self.dropout(self.projection(out))


class FeedForward(nn.Module):
    def __init__(self, n_embed, dropout):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.GELU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.network(x)


class EncoderBlock(nn.Module):
    def __init__(self, n_embed, n_heads, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(n_embed, n_heads, dropout, causal=False)
        self.feed_forward = FeedForward(n_embed, dropout)
        self.norm1 = nn.LayerNorm(n_embed)
        self.norm2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, n_embed, n_heads, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(n_embed, n_heads, dropout, causal=True)
        self.cross_attention = MultiHeadAttention(n_embed, n_heads, dropout, causal=False)
        self.feed_forward = FeedForward(n_embed, dropout)
        self.norm1 = nn.LayerNorm(n_embed)
        self.norm2 = nn.LayerNorm(n_embed)
        self.norm3 = nn.LayerNorm(n_embed)

    def forward(self, x, encoder_output):
        x = x + self.self_attention(self.norm1(x))
        x = x + self.cross_attention(self.norm2(x), encoder_output)
        x = x + self.feed_forward(self.norm3(x))
        return x


class BART(nn.Module):
    """
    Character-level encoder-decoder denoising Transformer.
    The encoder reads corrupted text; the autoregressive decoder reconstructs it.
    """
    def __init__(
        self,
        vocab_size,
        n_embed=128,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=2,
        dropout=0.1,
        max_positions=1600,
    ):
        super().__init__()
        self.max_positions = max_positions
        self.token_embedding = nn.Embedding(vocab_size, n_embed)
        self.position_embedding = nn.Embedding(max_positions, n_embed)

        self.encoder_blocks = nn.ModuleList([
            EncoderBlock(n_embed, n_heads, dropout)
            for _ in range(n_encoder_layers)
        ])
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(n_embed, n_heads, dropout)
            for _ in range(n_decoder_layers)
        ])

        self.encoder_norm = nn.LayerNorm(n_embed)
        self.decoder_norm = nn.LayerNorm(n_embed)
        self.language_model_head = nn.Linear(n_embed, vocab_size)

    def encode(self, source_ids):
        batch_size, source_len = source_ids.shape
        if source_len > self.max_positions:
            raise ValueError("Source sequence exceeds max_positions.")
        positions = torch.arange(source_len, device=source_ids.device)
        x = self.token_embedding(source_ids) + self.position_embedding(positions)
        for block in self.encoder_blocks:
            x = block(x)
        return self.encoder_norm(x)

    def decode(self, decoder_ids, encoder_output):
        batch_size, target_len = decoder_ids.shape
        if target_len > self.max_positions:
            raise ValueError(
                f"Decoder sequence ({target_len}) exceeds max_positions "
                f"({self.max_positions}). Increase max_positions."
            )
        positions = torch.arange(target_len, device=decoder_ids.device)
        x = self.token_embedding(decoder_ids) + self.position_embedding(positions)
        for block in self.decoder_blocks:
            x = block(x, encoder_output)
        return self.language_model_head(self.decoder_norm(x))

    def forward(self, source_ids, decoder_input_ids):
        encoder_output = self.encode(source_ids)
        return self.decode(decoder_input_ids, encoder_output)

    @torch.inference_mode()
    def generate(
        self,
        source_ids,
        bos_id,
        max_new_tokens=1500,
        forbidden_token_ids=None,
        context_window=256,
    ):
        """
        Greedy autoregressive reconstruction; returns BOS plus generated IDs.
        A sliding decoder context keeps long generation computationally manageable.
        """
        was_training = self.training
        self.eval()
        if context_window > self.max_positions:
            raise ValueError("context_window cannot exceed max_positions.")

        encoder_output = self.encode(source_ids)
        generated = torch.full(
            (source_ids.size(0), 1),
            bos_id,
            dtype=torch.long,
            device=source_ids.device,
        )

        for _ in range(max_new_tokens):
            decoder_context = generated[:, -context_window:]
            logits = self.decode(decoder_context, encoder_output)
            next_logits = logits[:, -1, :].clone()
            if forbidden_token_ids:
                next_logits[:, forbidden_token_ids] = float("-inf")
            next_id = next_logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat((generated, next_id), dim=1)

        if was_training:
            self.train()
        return generated