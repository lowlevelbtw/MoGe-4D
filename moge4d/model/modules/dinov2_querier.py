from typing import *
from numbers import Number
import importlib
import itertools
import functools
import sys
from copy import deepcopy, copy
import os

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn

from .dinov2.models.vision_transformer import DinoVisionTransformer
from .dinov2.layers.attention import Attention
from .dinov2.layers.block import Block
from .utils import wrap_module_with_gradient_checkpointing, unwrap_module, seqlens_to_cu_seqlens
from .varlen import VarlenMeta


def _select_seqs(
    packed: Tensor,
    seqlens: list[int],
    order: list[int],
) -> tuple[Tensor, list[int]]:
    """Given a packed tensor ``packed`` whose rows are the concatenation of
    ``len(seqlens)`` segments with row counts ``seqlens``, return the packed
    concatenation of the segments at positions ``order`` (in the given order)
    along with their lengths.

    Implementation: single ``torch.split`` (one C++ call, N views) + one
    ``torch.cat`` over ``len(order)`` selected views. Split is preferred over
    a python loop of slice views because per-segment overhead is lower.
    Backward is contiguous adds back to the views — no atomic contention,
    unlike ``index_select`` + ``index_add``.

    No new python↔tensor conversions are introduced: ``seqlens`` and
    ``order`` are already python lists at all callsites.
    """
    parts = list(packed.split(seqlens, dim=0))
    chunks = [parts[i] for i in order]
    out = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
    out_lens = [seqlens[i] for i in order]
    return out, out_lens


class DINOv2QuerierConditionBlock(nn.Module):
    "DINOv2 cross-attention querier block for source-target conditioning."
    def __init__(self, dinov2_block: Block, kv_types: Sequence[str]):
        super(DINOv2QuerierConditionBlock, self).__init__()
        assert all(kv in {'self', 'source', 'target'} for kv in kv_types), \
            f"kv_types must be a subset of {{'self', 'source', 'target'}}, got {kv_types}"
        self.kv_types = list(kv_types)
        num_kvs = len(self.kv_types)

        self.num_heads = dinov2_block.attn.num_heads

        qkv_bias = dinov2_block.attn.qkv.bias is not None
        qkv_in_features = dinov2_block.attn.qkv.in_features
        qkv_out_features = dinov2_block.attn.qkv.out_features
        self.attn_q = nn.Linear(qkv_in_features, qkv_out_features // 3, bias=qkv_bias)
        self.attn_kvs = nn.ModuleList([
            nn.Linear(qkv_in_features, 2 * qkv_out_features // 3, bias=qkv_bias)
            for _ in range(num_kvs)
        ])

        self.attn_proj = deepcopy(dinov2_block.attn.proj)
        self.attn_proj_drop = deepcopy(dinov2_block.attn.proj_drop)
        self.norm1_q = deepcopy(dinov2_block.norm1)
        self.norm1_kvs = nn.ModuleList([
            deepcopy(dinov2_block.norm1)
            for _ in range(num_kvs)
        ])
        self.ls1 = deepcopy(dinov2_block.ls1)
        self.norm2 = deepcopy(dinov2_block.norm2)
        self.ls2 = deepcopy(dinov2_block.ls2)
        self.mlp = deepcopy(dinov2_block.mlp)
        
    def init_weights(self, dinov2_block: Block):
        dim_q = dinov2_block.attn.qkv.out_features // 3
        self.attn_q.weight.data.copy_(dinov2_block.attn.qkv.weight.data[:dim_q, :])
        if dinov2_block.attn.qkv.bias is not None:
            self.attn_q.bias.data.copy_(dinov2_block.attn.qkv.bias.data[:dim_q])
        for attn_kv in self.attn_kvs:
            attn_kv.weight.data.copy_(dinov2_block.attn.qkv.weight.data[dim_q:, :])
            if dinov2_block.attn.qkv.bias is not None:
                attn_kv.bias.data.copy_(dinov2_block.attn.qkv.bias.data[dim_q:])
        self.attn_proj.load_state_dict(dinov2_block.attn.proj.state_dict())
        self.attn_proj_drop.load_state_dict(dinov2_block.attn.proj_drop.state_dict())
        self.norm1_q.load_state_dict(dinov2_block.norm1.state_dict())
        for norm in self.norm1_kvs:
            norm.load_state_dict(dinov2_block.norm1.state_dict())
        for submodule_name in ['ls1', 'norm2', 'ls2', 'mlp']:
            self.get_submodule(submodule_name).load_state_dict(dinov2_block.get_submodule(submodule_name).state_dict())

    def enable_gradient_checkpointing(self):
        wrap_module_with_gradient_checkpointing(self)

    @staticmethod
    def _project_encoder_per_query(
        encoder_features: Tensor,
        encoder_seqlens: list[int],
        indices: Tensor,
        norm_kv: nn.Module,
        to_kv: nn.Module,
    ) -> tuple[Tensor, list[int]]:
        """Gather encoder segments per query (in query order) and project once
        on the de-duplicated unique encoder samples, then expand back to query
        order. Avoids redundant norm + linear compute when many queries share
        the same encoder frame (e.g. all share the same source).

        Returns ``(packed_kv, per_query_lens)`` where ``packed_kv`` is the
        concatenation of the queries' segments **in query order**, and
        ``per_query_lens`` is the length list of those segments.
        """
        indices_list = indices.tolist()
        B_q = len(indices_list)
        unique_set = set(indices_list)

        # ---- Hot path: no duplicates → skip dedup, gather directly in query order.
        # Saves one split+cat (the dedup-space reorder) and avoids the dict/sort work.
        if len(unique_set) == B_q:
            segs, per_query_lens = _select_seqs(encoder_features, encoder_seqlens, indices_list)
            packed = to_kv(norm_kv(segs))
            return packed, per_query_lens

        # ---- General path: dedup unique encoder samples, project once, expand back.
        unique_list = sorted(unique_set)
        pos = {v: i for i, v in enumerate(unique_list)}
        inverse_list = [pos[v] for v in indices_list]

        # Gather unique encoder segments and project once.
        unique_segs, unique_lens = _select_seqs(encoder_features, encoder_seqlens, unique_list)
        unique_kv = to_kv(norm_kv(unique_segs))                               # (sum unique_lens, 2C)

        # Re-assemble in query order (split+cat, contention-free bwd).
        packed, per_query_lens = _select_seqs(unique_kv, unique_lens, inverse_list)
        return packed, per_query_lens

    @staticmethod
    def _concat_seqs(
        parts: list[tuple[Tensor, list[int]]],
    ) -> tuple[Tensor, list[int], Tensor, int]:
        """Concat per-query packed segments across multiple "types".

        Each part is ``(packed_t (N_t, *), seqlens_t (len B_q, python list))``,
        with packed_t laid out in query order (i.e. the concatenation of
        ``B_q`` segments of lengths ``seqlens_t``).

        Returns ``(out, seqlens, cu_seqlens, max_seqlen)`` where ``out`` is the
        per-query concatenation in **query-major, type-minor** order — exactly
        equivalent to a per-query ``torch.cat([part0_i, part1_i, ...], dim=0)``.
        """
        T = len(parts)
        B_q = len(parts[0][1])
        device = parts[0][0].device

        # Split each part into B_q query-segments (view-only, no copy).
        splits_per_type: list[list[Tensor]] = [t.split(s, dim=0) for t, s in parts]

        # Interleave: query-major, type-minor.
        chunks = [splits_per_type[t][i] for i in range(B_q) for t in range(T)]
        out = torch.cat(chunks, dim=0)

        # Per-query total KV length.
        seqlens = [sum(parts[t][1][i] for t in range(T)) for i in range(B_q)]
        max_seqlen = max(seqlens)
        cu_seqlens = seqlens_to_cu_seqlens(seqlens, device)
        return out, seqlens, cu_seqlens, max_seqlen

    @staticmethod
    def _project_encoder_per_query_batched(
        encoder_features: Tensor,   # (B_enc, N_enc, C)
        indices: Tensor,            # (Q,)
        norm_kv: nn.Module,
        to_kv: nn.Module,
    ) -> Tensor:
        """Project the encoder KV once per unique frame (dedup), then expand to
        per-query order. Returns ``(Q, N_enc, 2C)``. The batched analogue of
        :meth:`_project_encoder_per_query`: a batched encoder means every frame
        has the same ``N_enc``, so the result is a dense tensor.
        """
        unique, inverse = torch.unique(indices, return_inverse=True)
        sel = encoder_features.index_select(0, unique)                       # (U, N_enc, C)
        kv = to_kv(norm_kv(sel))                                             # (U, N_enc, 2C)
        return kv.index_select(0, inverse)                                   # (Q, N_enc, 2C)

    def _attn_batched(
        self,
        x: Tensor,                # (Q, N, C)
        encoder_features: Tensor, # (B_enc, N_enc, C)
        sources: Tensor,          # (Q,)
        targets: Tensor,       # (Q,)
    ) -> Tensor:
        """Batched cross-attention. All queries share one token count N, and a
        batched encoder gives each KV part a fixed length, so the whole block
        is a single batched ``scaled_dot_product_attention``.
        """
        Q, N, C = x.shape
        H = self.num_heads
        Dh = C // H

        q = self.attn_q(self.norm1_q(x))                                     # (Q, N, C)

        kv_parts: list[Tensor] = []
        for t, kv_type in enumerate(self.kv_types):
            norm_kv = self.norm1_kvs[t]
            to_kv = self.attn_kvs[t]
            if kv_type == 'self':
                kv_parts.append(to_kv(norm_kv(x)))                           # (Q, N, 2C)
            else:
                idx = sources if kv_type == 'source' else targets
                kv_parts.append(self._project_encoder_per_query_batched(
                    encoder_features, idx, norm_kv, to_kv,
                ))                                                          # (Q, N_enc, 2C)
        kv = torch.cat(kv_parts, dim=1)                                      # (Q, N_kv, 2C)
        N_kv = kv.shape[1]

        q = q.reshape(Q, N, H, Dh).transpose(1, 2)                          # (Q, H, N, Dh)
        k, v = kv.reshape(Q, N_kv, 2, H, Dh).permute(2, 0, 3, 1, 4).unbind(0)  # 2 x (Q, H, N_kv, Dh)
        out = F.scaled_dot_product_attention(q, k, v)                        # (Q, H, N, Dh)
        out = out.transpose(1, 2).reshape(Q, N, C)
        out = self.attn_proj_drop(self.attn_proj(out))
        return out

    def _attn_packed(
        self,
        x: Tensor,                # (N_q_total, C)
        query_varlen: VarlenMeta,
        encoder_features: Tensor,
        encoder_varlen: VarlenMeta,
        sources: Tensor,
        targets: Tensor,
    ) -> Tensor:
        """Packed cross-attention. For each query sample i the KV stream is the
        concatenation, in ``self.kv_types`` order, of
        ``[self-tokens | encoder[sources[i]] | encoder[targets[i]]]`` built
        with varlen kernels.
        """
        N_q_total, C = x.shape
        H = self.num_heads
        Dh = C // H
        query_seqlens = query_varlen.seqlens
        encoder_seqlens = encoder_varlen.seqlens

        # ---- Q ----
        q = self.attn_q(self.norm1_q(x))                                      # (N_q_total, C)

        # ---- Per-type KV: produce (packed in query order, per-query seqlens) ----
        kv_parts: list[tuple[Tensor, list[int]]] = []
        for t, kv_type in enumerate(self.kv_types):
            norm_kv = self.norm1_kvs[t]
            to_kv = self.attn_kvs[t]
            if kv_type == 'self':
                # 'self' KV is already in query order, no gather/dedup needed.
                kv_parts.append((to_kv(norm_kv(x)), list(query_seqlens)))
            else:
                idx = sources if kv_type == 'source' else targets
                kv_parts.append(self._project_encoder_per_query(
                    encoder_features, encoder_seqlens, idx, norm_kv, to_kv,
                ))

        # ---- Assemble final packed KV in query-major, type-minor order ----
        kv, _kv_seqlens, kv_cu_seqlens, kv_max_seqlen = self._concat_seqs(kv_parts)

        # ---- Reshape and varlen attention ----
        q = q.unflatten(1, (H, Dh))                                           # (N_q_total, H, Dh)
        k, v = kv.unflatten(1, (2, H, Dh)).unbind(1)                          # 2 x (N_kv_total, H, Dh)

        out = varlen_attn(
            q, k, v,
            query_varlen.cu_seqlens, kv_cu_seqlens,
            query_varlen.max_seqlen, kv_max_seqlen,
        )
        out = out.reshape(N_q_total, C)
        out = self.attn_proj_drop(self.attn_proj(out))
        return out

    def attn(
        self,
        x: Tensor,
        query_varlen: VarlenMeta | None,
        encoder_features: Tensor,
        encoder_varlen: VarlenMeta | None,
        sources: Tensor,
        targets: Tensor,
    ) -> Tensor:
        "Cross-attention, dispatched by layout to the batched or packed path."
        if x.dim() == 3:
            return self._attn_batched(x, encoder_features, sources, targets)
        return self._attn_packed(
            x, query_varlen, encoder_features, encoder_varlen, sources, targets,
        )

    def forward(
        self,
        x: Tensor,
        query_varlen: VarlenMeta | None,
        encoder_features: Tensor,
        encoder_varlen: VarlenMeta | None,
        sources: Tensor,
        targets: Tensor,
    ) -> Tensor:
        x = x + self.ls1(self.attn(
            x, query_varlen, encoder_features, encoder_varlen, sources, targets,
        ))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DINOv2QuerierSelfBlock(Block):
    """No-op subclass of the DINOv2 self-attention `Block`.

    Used as an explicit marker for `self` layers in the querier so all
    querier layers are instances of a `DINOv2Querier*Block` class. State-dict
    keys are identical to the underlying `Block`, so this is checkpoint-safe.
    """
    pass


class DINOv2QuerierGlobalBlock(nn.Module):
    """DINOv2 querier block with global cross-attention.

    Every query token attends to **all** encoder tokens (the full packed
    encoder stream is treated as a single KV sequence), implemented with
    `torch.nn.functional.scaled_dot_product_attention`.
    """

    def __init__(self, dinov2_block: Block):
        super(DINOv2QuerierGlobalBlock, self).__init__()
        self.num_heads = dinov2_block.attn.num_heads

        qkv_bias = dinov2_block.attn.qkv.bias is not None
        qkv_in_features = dinov2_block.attn.qkv.in_features
        qkv_out_features = dinov2_block.attn.qkv.out_features
        self.attn_q = nn.Linear(qkv_in_features, qkv_out_features // 3, bias=qkv_bias)
        self.attn_kv = nn.Linear(qkv_in_features, 2 * qkv_out_features // 3, bias=qkv_bias)

        self.attn_proj = deepcopy(dinov2_block.attn.proj)
        self.attn_proj_drop = deepcopy(dinov2_block.attn.proj_drop)
        self.norm1_q = deepcopy(dinov2_block.norm1)
        self.norm1_kv = deepcopy(dinov2_block.norm1)
        self.ls1 = deepcopy(dinov2_block.ls1)
        self.norm2 = deepcopy(dinov2_block.norm2)
        self.ls2 = deepcopy(dinov2_block.ls2)
        self.mlp = deepcopy(dinov2_block.mlp)

    def init_weights(self, dinov2_block: Block):
        dim_q = dinov2_block.attn.qkv.out_features // 3
        self.attn_q.weight.data.copy_(dinov2_block.attn.qkv.weight.data[:dim_q, :])
        if dinov2_block.attn.qkv.bias is not None:
            self.attn_q.bias.data.copy_(dinov2_block.attn.qkv.bias.data[:dim_q])
        self.attn_kv.weight.data.copy_(dinov2_block.attn.qkv.weight.data[dim_q:, :])
        if dinov2_block.attn.qkv.bias is not None:
            self.attn_kv.bias.data.copy_(dinov2_block.attn.qkv.bias.data[dim_q:])
        self.attn_proj.load_state_dict(dinov2_block.attn.proj.state_dict())
        self.attn_proj_drop.load_state_dict(dinov2_block.attn.proj_drop.state_dict())
        self.norm1_q.load_state_dict(dinov2_block.norm1.state_dict())
        self.norm1_kv.load_state_dict(dinov2_block.norm1.state_dict())
        for submodule_name in ['ls1', 'norm2', 'ls2', 'mlp']:
            self.get_submodule(submodule_name).load_state_dict(dinov2_block.get_submodule(submodule_name).state_dict())

    def enable_gradient_checkpointing(self):
        wrap_module_with_gradient_checkpointing(self)

    def attn(self, x: Tensor, encoder_features: Tensor) -> Tensor:
        "Global cross-attention, dispatched by layout to the batched or packed path."
        if x.dim() == 3:
            return self._attn_batched(x, encoder_features)
        return self._attn_packed(x, encoder_features)

    def _attn_batched(self, x: Tensor, encoder_features: Tensor) -> Tensor:
        "Batched: x (Q, N, C), encoder_features (B_enc, N_enc, C); one folded SDPA."
        H = self.num_heads
        Q, N, C = x.shape
        Dh = C // H
        Be, Ne = encoder_features.shape[0], encoder_features.shape[1]
        q = self.attn_q(self.norm1_q(x))                                      # (Q, N, C)
        kv = self.attn_kv(self.norm1_kv(encoder_features))                    # (Be, Ne, 2C)
        q = q.reshape(1, Q * N, H, Dh).transpose(1, 2)                        # (1, H, Q*N, Dh)
        k, v = kv.reshape(1, Be * Ne, 2, H, Dh).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)                         # (1, H, Q*N, Dh)
        out = out.transpose(1, 2).reshape(Q, N, C)
        out = self.attn_proj_drop(self.attn_proj(out))
        return out

    def _attn_packed(self, x: Tensor, encoder_features: Tensor) -> Tensor:
        "Packed: x (N_q, C), encoder_features (N_kv, C); fold all tokens into one segment."
        H = self.num_heads
        N_q, C = x.shape
        N_kv, _ = encoder_features.shape
        Dh = C // H
        q = self.attn_q(self.norm1_q(x))                                      # (N_q, C)
        kv = self.attn_kv(self.norm1_kv(encoder_features))                    # (N_kv, 2C)
        q = q.reshape(1, N_q, H, Dh).transpose(1, 2)                          # (1, H, N_q, Dh)
        k, v = kv.reshape(1, N_kv, 2, H, Dh).permute(2, 0, 3, 1, 4).unbind(0) # 2 x (1, H, N_kv, Dh)
        out = F.scaled_dot_product_attention(q, k, v)                         # (1, H, N_q, Dh)
        out = out.transpose(1, 2).reshape(N_q, C)
        out = self.attn_proj_drop(self.attn_proj(out))
        return out

    def forward(
        self,
        x: Tensor,
        encoder_features: Tensor,
    ) -> Tensor:
        x = x + self.ls1(self.attn(x, encoder_features))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class _DINOv2QuerierGroupedBlock(Block):
    """Base class for self-attention grouped by an index tensor.

    Queries that share the same ``indices[i]`` value form one varlen segment
    together. The reordering is applied to the **input features** (1x C-wide)
    rather than to QKV (3x C-wide) — and undone after ``attn.proj`` — so all
    per-token compute (norm/qkv/proj) runs on smaller tensors while attention
    still sees the grouped layout. State-dict keys are identical to the
    underlying :class:`Block`.

    Subclasses override :meth:`_pick_indices` to choose ``sources`` vs
    ``targets``.
    """

    def _pick_indices(self, sources: Tensor, targets: Tensor) -> Tensor:
        raise NotImplementedError

    @staticmethod
    def _build_grouped_permutation(
        query_seqlens: list[int],
        indices: Tensor,
    ) -> tuple[list[int], list[int]]:
        """Build the per-query permutation that buckets queries by ``indices``.

        Returns
        -------
        grouped_query_indices : list[int]
            Order in which input-order query positions appear in the grouped
            layout.
        grouped_seqlens : list[int]
            Total token count per group, used as the varlen sequence lengths
            for the attention kernel.
        """
        indices_list = indices.tolist()

        groups: dict[int, list[int]] = {}
        for qi, idx in enumerate(indices_list):
            groups.setdefault(idx, []).append(qi)

        grouped_query_indices: list[int] = []
        grouped_seqlens: list[int] = []
        for gk in sorted(groups.keys()):
            members = groups[gk]
            grouped_query_indices.extend(members)
            grouped_seqlens.append(sum(query_seqlens[qi] for qi in members))
        return grouped_query_indices, grouped_seqlens

    def _grouped_attn_packed(
        self,
        x: Tensor,
        query_seqlens: list[int],
        indices: Tensor,
    ) -> Tensor:
        """Packed grouped self-attention: norm1 → qkv → varlen self-attn → proj.

        ``x`` is ``(N_q_total, C)`` in input order. Reordering happens on the
        C-wide input here and is undone after :attr:`attn.proj`; the 3C-wide
        QKV tensor is never reshuffled.
        """
        N_q, C = x.shape
        H = self.attn.num_heads
        Dh = C // H

        grouped_query_indices, grouped_seqlens = \
            self._build_grouped_permutation(query_seqlens, indices)

        # ---- Reorder INPUT features (C-wide), not QKV (3C-wide).
        x_grouped, grouped_query_seqlens = _select_seqs(x, query_seqlens, grouped_query_indices)

        # ---- Per-token compute in grouped order (no extra cost vs. input order).
        qkv = self.attn.qkv(self.norm1(x_grouped))                            # (N_q, 3C)
        q, k, v = qkv.reshape(N_q, 3, H, Dh).unbind(1)

        cu = seqlens_to_cu_seqlens(grouped_seqlens, x.device)
        max_sl = max(grouped_seqlens)
        out = varlen_attn(q, k, v, cu, cu, max_sl, max_sl).reshape(N_q, C)
        out = self.attn.proj_drop(self.attn.proj(out))

        # ---- Undo permutation AFTER proj (still C-wide).
        inverse_order = [0] * len(grouped_query_indices)
        for pos, qi in enumerate(grouped_query_indices):
            inverse_order[qi] = pos
        out, _ = _select_seqs(out, grouped_query_seqlens, inverse_order)
        return out

    def _grouped_attn_batched(self, x: Tensor, indices: Tensor) -> Tensor:
        """Batched grouped self-attention.

        ``x`` is ``(Q, N, C)`` (every query shares N tokens). Queries are
        bucketed by ``indices`` and each group attends within itself. Groups
        have variable query counts, so the attention kernel is still varlen —
        but the per-token norm/qkv/proj run on the dense ``(Q, N, C)`` stream
        and the query reorder is a small index over the Q axis (a flatten to
        ``(Q*N, C)`` is a view feeding the kernel).
        """
        Q, N, C = x.shape
        H = self.attn.num_heads
        Dh = C // H

        # Group queries by index; each query contributes N tokens.
        grouped_query_indices, grouped_num_members = \
            self._build_grouped_permutation([1] * Q, indices)

        # Reorder INPUT (C-wide) over the Q axis, then flatten to feed qkv/attn.
        grouped_query_indices_t = torch.as_tensor(grouped_query_indices, dtype=torch.int32, device=x.device)
        x_g = x.index_select(0, grouped_query_indices_t).reshape(Q * N, C)                    # (Q*N, C)
        qkv = self.attn.qkv(self.norm1(x_g))                                 # (Q*N, 3C)
        q, k, v = qkv.reshape(Q * N, 3, H, Dh).unbind(1)

        grouped_token_seqlens = [m * N for m in grouped_num_members]
        cu = seqlens_to_cu_seqlens(grouped_token_seqlens, x.device)
        max_sl = max(grouped_token_seqlens)
        out = varlen_attn(q, k, v, cu, cu, max_sl, max_sl).reshape(Q, N, C)
        out = self.attn.proj_drop(self.attn.proj(out))

        # Undo permutation AFTER proj (over the Q axis, C-wide).
        inverse_order = [0] * Q
        for pos, qi in enumerate(grouped_query_indices):
            inverse_order[qi] = pos
        return out[inverse_order]

    def forward(
        self,
        x: Tensor,
        query_varlen: VarlenMeta | None,
        sources: Tensor,
        targets: Tensor,
        disable_grouped_attn: bool = False,
    ) -> Tensor:
        if disable_grouped_attn:
            # Fall back to plain per-query self-attention (identical to a
            # `DINOv2QuerierSelfBlock` / vanilla `Block` forward).
            return Block.forward(self, x, query_varlen)
        indices = self._pick_indices(sources, targets)
        if x.dim() == 3:
            x = x + self.ls1(self._grouped_attn_batched(x, indices))
        else:
            x = x + self.ls1(self._grouped_attn_packed(x, query_varlen.seqlens, indices))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DINOv2QuerierSourceGroupedBlock(_DINOv2QuerierGroupedBlock):
    """Self-attention grouped by ``sources``: queries that share the same
    source frame attend to each other."""

    def _pick_indices(self, sources: Tensor, targets: Tensor) -> Tensor:
        return sources


class DINOv2QuerierTargetGroupedBlock(_DINOv2QuerierGroupedBlock):
    """Self-attention grouped by ``targets``: queries that share the same
    target frame attend to each other."""

    def _pick_indices(self, sources: Tensor, targets: Tensor) -> Tensor:
        return targets


def _parse_layer_type(s: str) -> tuple[str, list[str] | None]:
    """Parse a layer_type string.

    Examples:
        'self'                   -> ('self', None)
        'global'                 -> ('global', None)
        'condition(self,source,target)' -> ('condition', ['self', 'source', 'target'])
    """
    s = s.strip()
    if '(' not in s:
        return s, None
    assert s.endswith(')'), f"Invalid layer_type syntax: {s!r}"
    name, rest = s.split('(', 1)
    args = [a.strip() for a in rest[:-1].split(',') if a.strip()]
    return name.strip(), args


def _layer_kvs_to_layer_types(layer_kvs: Sequence[str]) -> list[str]:
    "Backward-compat: convert old `layer_kvs` strings (e.g. 'self|source|target') to new `layer_types`."
    layer_types: list[str] = []
    for s in layer_kvs:
        kvs = s.split('|')
        if kvs == ['self']:
            layer_types.append('self')
        else:
            layer_types.append(f"condition({','.join(kvs)})")
    return layer_types


class DINOv2Querier(nn.Module):
    "Flexible self/cross/target attention block selection for each layer."
    backbone: DinoVisionTransformer

    def __init__(
        self,
        backbone: str,
        # New: per-layer attention block type specification.
        # Supported entries:
        #   "self"                       -- plain self-attention (original DINOv2 block)
        #   "condition(<kv1>,<kv2>,...)" -- cross-attention with given KV sources (kv in {self,source,target})
        #   "global"                     -- cross-attention to the full encoder stream (SDPA)
        #   "source_grouped"                -- self-attention grouped by source frame
        #   "target_grouped"                -- self-attention grouped by target frame
        layer_types: Sequence[str] | None = None,
        # Old (deprecated): kept for backward compatibility with existing configs.
        # A string like "self|source|target" is converted to "condition(self,source,target)";
        # "self" alone is kept as "self".
        layer_kvs: Sequence[str] | None = None,
    ):
        super(DINOv2Querier, self).__init__()

        # Resolve layer_types (with backward-compat path).
        assert (layer_types is None) != (layer_kvs is None), \
            "Provide exactly one of `layer_types` (preferred) or `layer_kvs` (deprecated)."
        if layer_types is None:
            layer_types = _layer_kvs_to_layer_types(layer_kvs)

        self.backbone_name = backbone
        backbone_loader_fn = getattr(importlib.import_module(".dinov2.hub.backbones", __package__), backbone)
        self.backbone = backbone_loader_fn(pretrained=False)
        self.num_prefix_tokens = self.backbone.num_cls_tokens + self.backbone.num_register_tokens

        self.num_backbone_layers = len(self.backbone.blocks)

        # Parse each layer_type into (name, args) and validate.
        self.layer_types: list[tuple[str, list[str] | None]] = [_parse_layer_type(s) for s in layer_types]
        assert len(self.layer_types) == self.num_backbone_layers, \
            "Number of layer_types must match number of backbone layers."

        # cross_layer_indices: layers that consume encoder features
        # (condition + global blocks both pull KV from the encoder stream).
        self.cross_layer_indices = [
            i for i, (name, _) in enumerate(self.layer_types) if name in ('condition', 'global')
        ]

        # Instantiate per-layer blocks.
        for block_idx, (name, args) in enumerate(self.layer_types):
            if name == 'self':
                # Re-tag the existing DINOv2 Block as a `DINOv2QuerierSelfBlock`
                # marker; state_dict keys are unchanged.
                self.backbone.blocks[block_idx].__class__ = DINOv2QuerierSelfBlock
            elif name == 'condition':
                assert args is not None and len(args) > 0, \
                    f"`condition` layer requires at least one kv argument, got {args!r}"
                self.backbone.blocks[block_idx] = DINOv2QuerierConditionBlock(
                    self.backbone.blocks[block_idx], kv_types=args
                )
            elif name == 'global':
                self.backbone.blocks[block_idx] = DINOv2QuerierGlobalBlock(
                    self.backbone.blocks[block_idx]
                )
            elif name == 'source_grouped':
                self.backbone.blocks[block_idx].__class__ = DINOv2QuerierSourceGroupedBlock
            elif name == 'target_grouped':
                self.backbone.blocks[block_idx].__class__ = DINOv2QuerierTargetGroupedBlock
            else:
                raise ValueError(f"Unknown layer_type name: {name!r}")

        self.register_buffer("image_mean", Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def init_weights(self, pretrained_backbone: DinoVisionTransformer | None = None, pretrained_path: str | os.PathLike | None = None):
        if pretrained_backbone is None:
            backbone_loader_fn = getattr(importlib.import_module(".dinov2.hub.backbones", __package__), self.backbone_name)
            pretrained_backbone = backbone_loader_fn(pretrained=True, pretrained_path=pretrained_path)

        self.backbone.load_state_dict(pretrained_backbone.state_dict(), strict=False)
        for block_idx, block in enumerate(self.backbone.blocks):
            if isinstance(block, (DINOv2QuerierConditionBlock, DINOv2QuerierGlobalBlock)):
                block.init_weights(pretrained_backbone.blocks[block_idx])

    def enable_gradient_checkpointing(self):
        for i in range(len(self.backbone.blocks)):
            wrap_module_with_gradient_checkpointing(self.backbone.blocks[i])

    def tokenize(
        self,
        images: Tensor | list[Tensor],
        token_shape: tuple[int, int] | list[tuple[int, int]],
    ) -> tuple[Tensor, VarlenMeta | None]:
        "Patchify and embed 0~1 RGB image to tokens. Returns (tokens, VarlenMeta | None)."
        return self.backbone.tokenize(images, token_shape, self.image_mean, self.image_std)

    def forward(
        self,
        query_images: Tensor | list[Tensor],
        query_token_shapes: tuple[int, int] | list[tuple[int, int]],
        encoder_features: list[Tensor],
        query_indices: Tensor,
        *,
        encoder_varlen: VarlenMeta | None,
        disable_source_group: bool = False,
        disable_target_group: bool = False,
    ) -> tuple[Tensor, VarlenMeta | None]:
        """Run the querier, batched or packed following the ``query_images`` type.

        Returns ``(query_features, query_varlen)``. A ``(Q, 3, H, W)``
        ``query_images`` Tensor gives a dense ``(Q, N, C)`` query stream
        (``query_varlen`` ``None``); a list of ``(3, H, W)`` tensors gives packed
        ``(N_q_total, C)``. The caller keeps this consistent with the encoder
        (both follow the same input ``images``), so a batched query always pairs
        with a batched encoder.

        ``disable_source_group`` / ``disable_target_group`` turn off the grouped
        bucketing in `source_grouped` / `target_grouped` layers respectively;
        those layers then behave as plain per-query self-attention.
        """
        sources, targets = query_indices.unbind(1)

        query_features, query_varlen = self.tokenize(query_images, query_token_shapes)

        assert (query_varlen is None) == (encoder_varlen is None), \
            "Querier and encoder must share a layout (both batched or both packed); " \
            "pass query_images / encoder features of matching type."

        for block_idx, block in enumerate(self.backbone.blocks):
            if isinstance(block, DINOv2QuerierSelfBlock):
                query_features = block(query_features, query_varlen)
            elif isinstance(block, DINOv2QuerierSourceGroupedBlock):
                query_features = block(query_features, query_varlen, sources, targets,
                                       disable_grouped_attn=disable_source_group)
            elif isinstance(block, DINOv2QuerierTargetGroupedBlock):
                query_features = block(query_features, query_varlen, sources, targets,
                                       disable_grouped_attn=disable_target_group)
            elif isinstance(block, DINOv2QuerierGlobalBlock):
                encoder_features_this_layer = encoder_features[self.cross_layer_indices.index(block_idx)]
                query_features = block(query_features, encoder_features_this_layer)
            elif isinstance(block, DINOv2QuerierConditionBlock):
                encoder_features_this_layer = encoder_features[self.cross_layer_indices.index(block_idx)]
                query_features = block(
                    query_features,
                    query_varlen,
                    encoder_features_this_layer,
                    encoder_varlen,
                    sources, targets,
                )
            else:
                raise RuntimeError(f"Unexpected querier block type {type(block).__name__} at index {block_idx}.")

        return query_features, query_varlen
