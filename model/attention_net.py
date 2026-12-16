"""Communication-aware Attention Policy and Q Networks for Fast-Slow MARL.

Supports:
- 8-dim / 11-dim extended node features:
  [dx, dy, visited, u, b, e, s, I_RDV, (zone_priority, fast_behavior, rf_risk)]
- 6-layer Transformer GraphEncoder + 1-layer SelfStateDecoder
- Bounded [-1, 1] collaborative feature encoding (encode_coop_feature) for DDCL
- Permutation-invariant CooperativeDecoder with fixed max_teammates padding and
  a learned null/self fallback token (preventing NaN when all teammates masked)
- Split encode_graph_and_state() -> encode_coop_feature() -> decode_with_coop()
  execution flow for decentralized CommChannel interaction.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from config.fs_config import NODE_INPUT_DIM


class SingleHeadAttention(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.input_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.value_dim = embedding_dim
        self.key_dim = self.value_dim
        self.tanh_clipping = 10.0
        self.norm_factor = 1.0 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.Tensor(self.input_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.Tensor(self.input_dim, self.key_dim))

        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            nn.init.xavier_uniform_(param)

    def forward(self, q: torch.Tensor, k: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        n_batch, n_key, n_dim = k.size()
        n_query = q.size(1)

        k_flat = k.reshape(-1, n_dim)
        q_flat = q.reshape(-1, n_dim)

        Q = torch.matmul(q_flat, self.w_query).view(n_batch, n_query, -1)
        K = torch.matmul(k_flat, self.w_key).view(n_batch, n_key, -1)

        U = self.norm_factor * torch.matmul(Q, K.transpose(1, 2))
        U = self.tanh_clipping * torch.tanh(U)

        if mask is not None:
            U = U.masked_fill(mask > 0, -1e8)
        attention = torch.log_softmax(U, dim=-1)
        return attention


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim: int, n_heads: int = 8):
        super().__init__()
        assert embedding_dim % n_heads == 0, "embedding_dim must be divisible by n_heads"
        self.n_heads = n_heads
        self.input_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.value_dim = self.embedding_dim // self.n_heads
        self.key_dim = self.value_dim
        self.norm_factor = 1.0 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.key_dim))
        self.w_value = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.value_dim))
        self.w_out = nn.Parameter(torch.Tensor(self.n_heads, self.value_dim, self.embedding_dim))

        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            nn.init.xavier_uniform_(param)

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if k is None:
            k = q
        if v is None:
            v = k

        n_batch, n_key, n_dim = k.size()
        n_query = q.size(1)
        n_value = v.size(1)

        k_flat = k.contiguous().view(-1, n_dim)
        v_flat = v.contiguous().view(-1, n_dim)
        q_flat = q.contiguous().view(-1, n_dim)

        shape_v = (self.n_heads, n_batch, n_value, -1)
        shape_k = (self.n_heads, n_batch, n_key, -1)
        shape_q = (self.n_heads, n_batch, n_query, -1)

        Q = torch.matmul(q_flat, self.w_query).view(shape_q)
        K = torch.matmul(k_flat, self.w_key).view(shape_k)
        V = torch.matmul(v_flat, self.w_value).view(shape_v)

        U = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))

        mask = None
        if attn_mask is not None:
            attn_m = attn_mask.view(1, n_batch, n_query, n_key).expand_as(U)
            mask = attn_m
        if key_padding_mask is not None:
            if key_padding_mask.dim() == 2:
                kpm = key_padding_mask.unsqueeze(1)
            else:
                kpm = key_padding_mask
            kpm = kpm.repeat(1, n_query, 1).view(1, n_batch, n_query, n_key).expand_as(U)
            mask = kpm if mask is None else (mask + kpm)

        if mask is not None:
            U = U.masked_fill(mask > 0, -1e8)

        attention = torch.softmax(U, dim=-1)
        heads = torch.matmul(attention, V)

        out = torch.mm(
            heads.permute(1, 2, 0, 3).reshape(-1, self.n_heads * self.value_dim),
            self.w_out.view(-1, self.embedding_dim),
        ).view(n_batch, n_query, self.embedding_dim)

        return out, attention


class Normalization(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.normalizer = nn.LayerNorm(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalizer(x.reshape(-1, x.size(-1))).view(*x.size())


class EncoderLayer(nn.Module):
    def __init__(self, embedding_dim: int, n_head: int):
        super().__init__()
        self.multiHeadAttention = MultiHeadAttention(embedding_dim, n_head)
        self.normalization1 = Normalization(embedding_dim)
        self.feedForward = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embedding_dim),
        )
        self.normalization2 = Normalization(embedding_dim)

    def forward(
        self,
        src: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h0 = src
        h = self.normalization1(src)
        h, _ = self.multiHeadAttention(q=h, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        h = h + h0
        h1 = h
        h = self.normalization2(h)
        h = self.feedForward(h)
        return h + h1


class DecoderLayer(nn.Module):
    def __init__(self, embedding_dim: int, n_head: int):
        super().__init__()
        self.multiHeadAttention = MultiHeadAttention(embedding_dim, n_head)
        self.normalization1 = Normalization(embedding_dim)
        self.feedForward = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embedding_dim),
        )
        self.normalization2 = Normalization(embedding_dim)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = tgt
        tgt_norm = self.normalization1(tgt)
        mem_norm = self.normalization1(memory)
        h, w = self.multiHeadAttention(
            q=tgt_norm, k=mem_norm, v=mem_norm, key_padding_mask=key_padding_mask, attn_mask=attn_mask
        )
        h = h + h0
        h1 = h
        h = self.normalization2(h)
        h = self.feedForward(h)
        return h + h1, w


class Encoder(nn.Module):
    def __init__(self, embedding_dim: int = 128, n_head: int = 8, n_layer: int = 6):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(embedding_dim, n_head) for _ in range(n_layer)])

    def forward(
        self,
        src: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            src = layer(src, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return src


class Decoder(nn.Module):
    def __init__(self, embedding_dim: int = 128, n_head: int = 8, n_layer: int = 1):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(embedding_dim, n_head) for _ in range(n_layer)])

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w = None
        for layer in self.layers:
            tgt, w = layer(tgt, memory, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return tgt, w


class GraphEncoder(nn.Module):
    def __init__(self, node_input_dim: int = NODE_INPUT_DIM, embedding_dim: int = 128, n_head: int = 8, n_layer: int = 6):
        super().__init__()
        self.initial_embedding = nn.Linear(node_input_dim, embedding_dim)
        self.encoder = Encoder(embedding_dim=embedding_dim, n_head=n_head, n_layer=n_layer)

    def forward(
        self,
        node_inputs: torch.Tensor,
        node_padding_mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        node_feature = self.initial_embedding(node_inputs)
        return self.encoder(src=node_feature, key_padding_mask=node_padding_mask, attn_mask=edge_mask)


class SelfStateDecoder(nn.Module):
    def __init__(self, embedding_dim: int = 128, n_head: int = 8):
        super().__init__()
        self.decoder = Decoder(embedding_dim=embedding_dim, n_head=n_head, n_layer=1)
        self.current_embedding = nn.Linear(embedding_dim * 2, embedding_dim)

    def forward(
        self,
        enhanced_node_feature: torch.Tensor,
        current_index: torch.Tensor,
        node_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, _, emb_dim = enhanced_node_feature.size()
        idx = current_index.long().view(bsz, 1, 1).expand(bsz, 1, emb_dim)
        current_node_feature = torch.gather(enhanced_node_feature, 1, idx)
        enhanced_current_feature, _ = self.decoder(
            current_node_feature, enhanced_node_feature, key_padding_mask=node_padding_mask
        )
        current_state_feature = self.current_embedding(
            torch.cat((enhanced_current_feature, current_node_feature), dim=-1)
        )
        return current_state_feature


class CooperativeDecoder(nn.Module):
    """Permutation-invariant cross-attention over teammate DDCL features.

    Appends a learned null/self fallback token with mask=0 so softmax never
    produces NaN even when all teammate slots are masked (1).
    """

    def __init__(self, embedding_dim: int = 128, co_feature_dim: int = 32, n_head: int = 8, max_teammates: int = 5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.co_feature_dim = co_feature_dim
        self.max_teammates = max_teammates

        self.coop_proj = nn.Linear(co_feature_dim, embedding_dim)
        self.null_coop_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        nn.init.normal_(self.null_coop_token, mean=0.0, std=0.02)
        self.decoder = Decoder(embedding_dim=embedding_dim, n_head=n_head, n_layer=1)

    def forward(
        self,
        current_state_feature: torch.Tensor,
        f_co_neighbors: Optional[torch.Tensor] = None,
        coop_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = current_state_feature.size(0)
        device = current_state_feature.device
        dtype = current_state_feature.dtype

        null_tok = self.null_coop_token.expand(bsz, 1, self.embedding_dim)
        null_mask = torch.zeros((bsz, 1, 1), device=device, dtype=dtype)

        if f_co_neighbors is None:
            coop_tokens = null_tok
            full_mask = null_mask
        else:
            proj_neighbors = self.coop_proj(f_co_neighbors)
            n_slots = proj_neighbors.size(1)
            if coop_padding_mask is None:
                n_mask = torch.zeros((bsz, 1, n_slots), device=device, dtype=dtype)
            else:
                n_mask = coop_padding_mask.to(device=device, dtype=dtype)
                if n_mask.dim() == 2:
                    n_mask = n_mask.unsqueeze(1)
            coop_tokens = torch.cat((proj_neighbors, null_tok), dim=1)
            full_mask = torch.cat((n_mask, null_mask), dim=-1)

        fused_state, attn_weights = self.decoder(
            current_state_feature, coop_tokens, key_padding_mask=full_mask
        )
        return fused_state, attn_weights


def _normalize_edge_inputs(edge_inputs: torch.Tensor, k_size: int) -> torch.Tensor:
    """Normalize edge_inputs to shape (B, k_size, 1)."""
    if edge_inputs.dim() == 2:
        return edge_inputs.long().unsqueeze(-1)
    if edge_inputs.dim() == 3:
        if edge_inputs.size(1) == 1 and edge_inputs.size(2) == k_size:
            return edge_inputs.long().permute(0, 2, 1)
        if edge_inputs.size(2) == 1:
            return edge_inputs.long()
        if edge_inputs.size(1) == 1:
            return edge_inputs.long().permute(0, 2, 1)
    raise ValueError(f"Unsupported edge_inputs shape {tuple(edge_inputs.shape)} for k_size={k_size}")


def _normalize_edge_mask(
    edge_padding_mask: Optional[torch.Tensor],
    bsz: int,
    k_size: int,
    device: torch.device,
    current_edge: Optional[torch.Tensor] = None,
    current_index: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Normalize edge_padding_mask to (B, 1, k_size) without in-place mutation."""
    if edge_padding_mask is None:
        return None
    mask = edge_padding_mask.clone().to(device=device)
    if mask.dim() == 2:
        mask = mask.unsqueeze(1)
    # Match IR2 convention: disallow staying on current node if index 0 is self,
    # unless all other candidate edges are masked.
    if current_edge is not None and current_index is not None:
        is_self = current_edge[:, 0, 0] == current_index.view(bsz).long()
        if is_self.any():
            mask[is_self, 0, 0] = 1
    else:
        mask[:, 0, 0] = 1

    all_masked = (mask == 0).sum(dim=-1, keepdim=True) == 0
    if all_masked.any():
        mask[:, :, 0:1] = torch.where(all_masked, torch.zeros_like(mask[:, :, 0:1]), mask[:, :, 0:1])
    return mask


class AttentionPolicyNet(nn.Module):
    def __init__(
        self,
        node_input_dim: int = NODE_INPUT_DIM,
        embedding_dim: int = 128,
        co_feature_dim: int = 32,
        k_size: int = 30,
        max_teammates: int = 5,
    ):
        super().__init__()
        self.node_input_dim = node_input_dim
        self.embedding_dim = embedding_dim
        self.co_feature_dim = co_feature_dim
        self.k_size = k_size
        self.max_teammates = max_teammates

        self.graph_encoder = GraphEncoder(
            node_input_dim=node_input_dim, embedding_dim=embedding_dim, n_head=8, n_layer=6
        )
        self.self_state_decoder = SelfStateDecoder(embedding_dim=embedding_dim, n_head=8)
        self.coop_feature_encoder = nn.Linear(embedding_dim, co_feature_dim)
        self.cooperative_decoder = CooperativeDecoder(
            embedding_dim=embedding_dim,
            co_feature_dim=co_feature_dim,
            n_head=8,
            max_teammates=max_teammates,
        )
        self.pointer = SingleHeadAttention(embedding_dim)

    def encode_graph(
        self,
        node_inputs: torch.Tensor,
        node_padding_mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.graph_encoder(node_inputs, node_padding_mask=node_padding_mask, edge_mask=edge_mask)

    def encode_graph_and_state(
        self,
        node_inputs: torch.Tensor,
        current_index: torch.Tensor,
        node_padding_mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enhanced_node_feature = self.encode_graph(
            node_inputs, node_padding_mask=node_padding_mask, edge_mask=edge_mask
        )
        current_state_feature = self.self_state_decoder(
            enhanced_node_feature, current_index=current_index, node_padding_mask=node_padding_mask
        )
        return enhanced_node_feature, current_state_feature

    def encode_coop_feature(self, current_state_feature: torch.Tensor) -> torch.Tensor:
        """Encode current_state_feature -> (B, co_feature_dim) bounded in [-1, 1] via tanh."""
        if current_state_feature.dim() == 3:
            feat = current_state_feature.squeeze(1)
        else:
            feat = current_state_feature
        return torch.tanh(self.coop_feature_encoder(feat))

    def decode_with_coop(
        self,
        enhanced_node_feature: torch.Tensor,
        current_state_feature: torch.Tensor,
        edge_inputs: torch.Tensor,
        edge_padding_mask: Optional[torch.Tensor] = None,
        f_co_neighbors: Optional[torch.Tensor] = None,
        coop_padding_mask: Optional[torch.Tensor] = None,
        current_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = enhanced_node_feature.size(0)
        k_actual = edge_inputs.size(-1) if edge_inputs.dim() == 3 and edge_inputs.size(1) == 1 else edge_inputs.size(1)
        current_edge = _normalize_edge_inputs(edge_inputs, k_actual)
        neighboring_feature = torch.gather(
            enhanced_node_feature, 1, current_edge.expand(bsz, current_edge.size(1), self.embedding_dim)
        )

        fused_state, _ = self.cooperative_decoder(
            current_state_feature, f_co_neighbors=f_co_neighbors, coop_padding_mask=coop_padding_mask
        )
        mask = _normalize_edge_mask(
            edge_padding_mask,
            bsz=bsz,
            k_size=current_edge.size(1),
            device=enhanced_node_feature.device,
            current_edge=current_edge,
            current_index=current_index,
        )
        logp = self.pointer(fused_state, neighboring_feature, mask=mask).squeeze(1)
        return logp

    def forward(
        self,
        node_inputs: torch.Tensor,
        edge_inputs: torch.Tensor,
        current_index: torch.Tensor,
        node_padding_mask: Optional[torch.Tensor] = None,
        edge_padding_mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
        f_co_neighbors: Optional[torch.Tensor] = None,
        coop_padding_mask: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        enhanced_node_feature, current_state_feature = self.encode_graph_and_state(
            node_inputs=node_inputs,
            current_index=current_index,
            node_padding_mask=node_padding_mask,
            edge_mask=edge_mask,
        )
        logp = self.decode_with_coop(
            enhanced_node_feature=enhanced_node_feature,
            current_state_feature=current_state_feature,
            edge_inputs=edge_inputs,
            edge_padding_mask=edge_padding_mask,
            f_co_neighbors=f_co_neighbors,
            coop_padding_mask=coop_padding_mask,
            current_index=current_index,
        )
        if return_state:
            return logp, current_state_feature
        return logp


class AttentionQNet(nn.Module):
    def __init__(
        self,
        node_input_dim: int = NODE_INPUT_DIM,
        embedding_dim: int = 128,
        co_feature_dim: int = 32,
        k_size: int = 30,
        max_teammates: int = 5,
    ):
        super().__init__()
        self.node_input_dim = node_input_dim
        self.embedding_dim = embedding_dim
        self.co_feature_dim = co_feature_dim
        self.k_size = k_size
        self.max_teammates = max_teammates

        self.graph_encoder = GraphEncoder(
            node_input_dim=node_input_dim, embedding_dim=embedding_dim, n_head=8, n_layer=6
        )
        self.self_state_decoder = SelfStateDecoder(embedding_dim=embedding_dim, n_head=8)
        self.cooperative_decoder = CooperativeDecoder(
            embedding_dim=embedding_dim,
            co_feature_dim=co_feature_dim,
            n_head=8,
            max_teammates=max_teammates,
        )
        self.action_embedding = nn.Linear(embedding_dim * 2, embedding_dim)
        self.q_values_layer = nn.Linear(embedding_dim, 1)

    def encode_graph_and_state(
        self,
        node_inputs: torch.Tensor,
        current_index: torch.Tensor,
        node_padding_mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enhanced_node_feature = self.graph_encoder(
            node_inputs, node_padding_mask=node_padding_mask, edge_mask=edge_mask
        )
        current_state_feature = self.self_state_decoder(
            enhanced_node_feature, current_index=current_index, node_padding_mask=node_padding_mask
        )
        return enhanced_node_feature, current_state_feature

    def forward(
        self,
        node_inputs: torch.Tensor,
        edge_inputs: torch.Tensor,
        current_index: torch.Tensor,
        node_padding_mask: Optional[torch.Tensor] = None,
        edge_padding_mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
        f_co_neighbors: Optional[torch.Tensor] = None,
        coop_padding_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        enhanced_node_feature, current_state_feature = self.encode_graph_and_state(
            node_inputs=node_inputs,
            current_index=current_index,
            node_padding_mask=node_padding_mask,
            edge_mask=edge_mask,
        )
        fused_state, attn_weights = self.cooperative_decoder(
            current_state_feature, f_co_neighbors=f_co_neighbors, coop_padding_mask=coop_padding_mask
        )

        bsz = enhanced_node_feature.size(0)
        k_actual = edge_inputs.size(-1) if edge_inputs.dim() == 3 and edge_inputs.size(1) == 1 else edge_inputs.size(1)
        current_edge = _normalize_edge_inputs(edge_inputs, k_actual)
        neighboring_feature = torch.gather(
            enhanced_node_feature, 1, current_edge.expand(bsz, current_edge.size(1), self.embedding_dim)
        )

        action_features = torch.cat(
            (fused_state.repeat(1, current_edge.size(1), 1), neighboring_feature), dim=-1
        )
        action_features = torch.relu(self.action_embedding(action_features))
        q_values = self.q_values_layer(action_features)

        mask = _normalize_edge_mask(
            edge_padding_mask,
            bsz=bsz,
            k_size=current_edge.size(1),
            device=enhanced_node_feature.device,
            current_edge=current_edge,
            current_index=current_index,
        )
        if mask is not None:
            mask_col = mask.permute(0, 2, 1)
            q_values = torch.where(mask_col > 0, torch.zeros_like(q_values), q_values)

        if return_attention:
            return q_values, attn_weights
        return q_values


def _transfer_ir2_backbone(
    target_net: Union[AttentionPolicyNet, AttentionQNet],
    src_sd: Dict[str, torch.Tensor],
    policy_src_sd: Optional[Dict[str, torch.Tensor]] = None,
    map_surplus_col: bool = False,
) -> Dict[str, Any]:
    """Transfer pretrained 6-dim IR2 or 8-dim FS v1 weights into 11-dim AttentionPolicyNet / AttentionQNet.

    Supports:
      1. FS v1/v2 hierarchical checkpoints (`graph_encoder.initial_embedding.weight`, e.g. 8 -> 11):
         Slices `initial_embedding.weight[:, :src_dim]`, zero-initializes `[src_dim:]`, and
         transfers all matching backbone, SelfStateDecoder, coop_feature_encoder,
         CooperativeDecoder, pointer, and Q-head weights verbatim.
      2. Native IR2 flat 6-dim checkpoints (`initial_embedding.weight`):
         Maps `[0:x, 1:y, 2:u, 3:rdv_util, 4:guidepost, 5:occupied]` ->
         `[0:dx, 1:dy, 2:visited, 3:u, 4:b(=0), 5:e, 6:s, 7:I_RDV(=0), 8..10(=0)]`,
         shifts `initial_embedding.bias` by `+0.5*(w_x + w_y)`, and zero-initializes
         CooperativeDecoder residual output projections for exact step-0 logit identity.
    """
    copied = 0
    zeroed = 0

    with torch.no_grad():
        w_dst = target_net.graph_encoder.initial_embedding.weight
        b_dst = target_net.graph_encoder.initial_embedding.bias
        dst_dim = int(w_dst.shape[1])

        if "graph_encoder.initial_embedding.weight" in src_sd:
            w_src = src_sd["graph_encoder.initial_embedding.weight"]
            b_src = src_sd["graph_encoder.initial_embedding.bias"]
            src_dim = int(w_src.shape[1])
            if src_dim > dst_dim:
                raise ValueError(
                    f"Cannot lift {src_dim}-dim checkpoint into smaller {dst_dim}-dim network"
                )
            w_dst.zero_()
            w_dst[:, :src_dim].copy_(w_src)
            b_dst.copy_(b_src)
            copied += 2

            dst_sd = target_net.state_dict()
            for k, dst_t in dst_sd.items():
                if k in (
                    "graph_encoder.initial_embedding.weight",
                    "graph_encoder.initial_embedding.bias",
                ):
                    continue
                if k in src_sd and src_sd[k].shape == dst_t.shape:
                    dst_t.copy_(src_sd[k])
                    copied += 1

            return {
                "copied_tensors": copied,
                "zeroed_residual_tensors": zeroed,
                "src_input_dim": src_dim,
                "dst_input_dim": dst_dim,
                "source_format": "fs",
            }

        if "initial_embedding.weight" not in src_sd:
            raise KeyError(
                "Unsupported checkpoint format: expected 'initial_embedding.weight' or "
                "'graph_encoder.initial_embedding.weight'"
            )

        # 1. Native IR2 initial_embedding: (128, 6) -> (128, 8|11) with exact column permutation
        w_src = src_sd["initial_embedding.weight"]
        b_src = src_sd["initial_embedding.bias"]
        src_dim = int(w_src.shape[1])
        if src_dim > dst_dim or dst_dim < 6:
            raise ValueError(
                f"Cannot lift {src_dim}-dim IR2 checkpoint into {dst_dim}-dim network"
            )

        w_dst.zero_()
        w_dst[:, 0].copy_(w_src[:, 0])  # dx <- x
        w_dst[:, 1].copy_(w_src[:, 1])  # dy <- y
        w_dst[:, 2].copy_(w_src[:, 4])  # visited <- guidepost
        w_dst[:, 3].copy_(w_src[:, 2])  # u <- node_utility
        # col 4 (b_feat): strictly zero-initialized
        w_dst[:, 5].copy_(w_src[:, 5])  # e <- occupied
        if map_surplus_col:
            w_dst[:, 6].copy_(w_src[:, 3])  # optional s <- rdv_util
        # col 7 (I_RDV) and cols 8..dst_dim-1: strictly zero-initialized
        b_shift = b_src.double() + 0.5 * w_src[:, 0].double() + 0.5 * w_src[:, 1].double()
        b_dst.copy_(b_shift.to(dtype=b_dst.dtype))
        copied += 2

        # 2. 6-layer GraphEncoder Transformer backbone: encoder.* -> graph_encoder.encoder.*
        enc_dst = target_net.graph_encoder.encoder.state_dict()
        for k, dst_t in enc_dst.items():
            src_k = f"encoder.{k}"
            if src_k in src_sd and src_sd[src_k].shape == dst_t.shape:
                dst_t.copy_(src_sd[src_k])
                copied += 1

        # 3. 1-layer SelfStateDecoder: decoder.* -> self_state_decoder.decoder.*
        dec_dst = target_net.self_state_decoder.decoder.state_dict()
        for k, dst_t in dec_dst.items():
            src_k = f"decoder.{k}"
            if src_k in src_sd and src_sd[src_k].shape == dst_t.shape:
                dst_t.copy_(src_sd[src_k])
                copied += 1

        # 4. SelfStateDecoder current_embedding (from policy_model if available)
        ce_src = src_sd if "current_embedding.weight" in src_sd else (policy_src_sd or {})
        if "current_embedding.weight" in ce_src:
            target_net.self_state_decoder.current_embedding.weight.copy_(ce_src["current_embedding.weight"])
            target_net.self_state_decoder.current_embedding.bias.copy_(ce_src["current_embedding.bias"])
            copied += 2

        # 5. Policy pointer head (AttentionPolicyNet only)
        if isinstance(target_net, AttentionPolicyNet) and "pointer.w_query" in src_sd:
            target_net.pointer.w_query.copy_(src_sd["pointer.w_query"])
            target_net.pointer.w_key.copy_(src_sd["pointer.w_key"])
            copied += 2

        # 6. Residual zero-initialization of CooperativeDecoder output projections so
        #    cooperative_decoder(x) == x at step 0 (exact identity) with live gradients
        for layer in target_net.cooperative_decoder.decoder.layers:
            layer.multiHeadAttention.w_out.zero_()
            layer.feedForward[2].weight.zero_()
            layer.feedForward[2].bias.zero_()
            zeroed += 3

    return {
        "copied_tensors": copied,
        "zeroed_residual_tensors": zeroed,
        "src_input_dim": src_dim,
        "dst_input_dim": dst_dim,
        "source_format": "ir2",
    }


def warm_start_from_ir2_checkpoint(
    policy_net: AttentionPolicyNet,
    q_net1: Optional[AttentionQNet] = None,
    q_net2: Optional[AttentionQNet] = None,
    ir2_checkpoint_path: str = "model/stage2/checkpoint.pth",
    map_location: Union[str, torch.device] = "cpu",
    map_surplus_col: bool = False,
) -> Dict[str, Any]:
    """Warm-start Bandlimit_fast_slow AttentionPolicyNet (+ Q-nets) from 6-dim IR2 or 8-dim FS checkpoint."""
    ckpt = torch.load(ir2_checkpoint_path, map_location=map_location, weights_only=False)
    policy_sd = ckpt["policy_model"]
    pol_stats = _transfer_ir2_backbone(
        policy_net, policy_sd, policy_src_sd=policy_sd, map_surplus_col=map_surplus_col
    )
    stats: Dict[str, Any] = {
        "source_path": str(ir2_checkpoint_path),
        "source_episode": int(ckpt.get("episode", 0)),
        "map_surplus_col": bool(map_surplus_col),
        "src_input_dim": int(pol_stats["src_input_dim"]),
        "dst_input_dim": int(pol_stats["dst_input_dim"]),
        "source_format": str(pol_stats["source_format"]),
        "policy": pol_stats,
    }
    if q_net1 is not None and "q_net1_model" in ckpt:
        stats["q_net1"] = _transfer_ir2_backbone(
            q_net1, ckpt["q_net1_model"], policy_src_sd=policy_sd, map_surplus_col=map_surplus_col
        )
    if q_net2 is not None and "q_net2_model" in ckpt:
        stats["q_net2"] = _transfer_ir2_backbone(
            q_net2, ckpt["q_net2_model"], policy_src_sd=policy_sd, map_surplus_col=map_surplus_col
        )
    return stats
