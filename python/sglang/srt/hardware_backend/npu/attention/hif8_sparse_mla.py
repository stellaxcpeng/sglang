# SPDX-License-Identifier: Apache-2.0
"""Per-forward HiF8 sparse MLA state for the Ascend KPool backend."""

import torch


class HiF8SparseMLA:
    """Own graph-stable buffers for one batch bucket, local to one backend.

    KPool selects a fixed number of valid positions for each causal row (full
    pools up to top-k, plus its tail). Layers may select different positions,
    but their counts agree. Never share a plan between draft steps or forwards.
    """

    def __init__(self, ops, device, batch_size, num_heads, capacity):
        self.ops = ops
        self.plan = torch.empty(
            ops.get_quant_sparse_flash_mla_metadata_size(device),
            dtype=torch.int32,
            device=device,
        )
        self.cu_q = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        self.used_q = torch.empty(batch_size, dtype=torch.int32, device=device)
        self.lengths = torch.empty((capacity, 1), dtype=torch.int32, device=device)
        # GLM has no attention sink. A finite logit such as 0 or 1 would add
        # softmax mass, even when only a single token is visible.
        self.sinks = torch.full(
            (num_heads,),
            torch.finfo(torch.float32).min,
            dtype=torch.float32,
            device=device,
        )
        self.signature = None
        self.last_layer = -1

    def forward(
        self,
        layer,
        q,
        cache,
        indices,
        block_table,
        query_ends,
        kv_lens,
        max_q,
        *,
        fixed_width=False,
    ):
        rows, heads, dim = q.shape
        if rows == 0:
            return q
        if heads != self.sinks.numel() or rows > self.lengths.shape[0]:
            raise ValueError("HiF8 Q exceeds the captured batch geometry")
        # Keep logical token indices. Sort padding to the right without changing
        # the indexer's output, which may also be consumed by a shared layer.
        sentinel = torch.iinfo(torch.int32).max
        indices = indices.reshape(rows, 1, -1).int()
        ordered = indices.masked_fill(indices < 0, sentinel).sort(dim=-1).values
        ordered.masked_fill_(ordered == sentinel, -1)
        topk = ordered.shape[-1]
        lengths = self.lengths[:rows]
        common = dict(
            cu_seqlens_q=self.cu_q,
            seqused_q=self.used_q,
            seqused_ori_kv=kv_lens,
            ori_topk_length=lengths,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="TND",
            layout_kv="PA_BBND",
        )
        signature = (rows, heads, dim, topk, max_q, fixed_width)
        # Capture may follow warmup on the same metadata object. Record the
        # producer again at the first layer so every replay recomputes the plan.
        if self.signature != signature or layer.layer_id <= self.last_layer:
            self.cu_q[1:].copy_(query_ends)
            self.used_q.copy_(self.cu_q[1:] - self.cu_q[:-1])
            # TND offsets span physical Q, including graph padding. seqused_q
            # carries the live query lengths (zero for inactive requests).
            if fixed_width:
                self.cu_q[1:].copy_(
                    torch.arange(
                        1, kv_lens.numel() + 1, device=q.device, dtype=torch.int32
                    )
                    * max_q
                )
            else:
                self.cu_q[-1:].fill_(rows)
            lengths.copy_((ordered >= 0).sum(dim=-1, dtype=torch.int32))
            valid = (
                torch.arange(rows, device=q.device, dtype=torch.int32) < query_ends[-1]
            )
            lengths.masked_fill_(~valid[:, None], 0)
            generated = self.ops.quant_sparse_flash_mla_metadata(
                num_heads_q=heads,
                num_heads_kv=1,
                head_dim=dim,
                batch_size=kv_lens.numel(),
                max_seqlen_q=max_q,
                max_seqlen_ori_kv=block_table.shape[1] * cache.shape[1],
                max_seqlen_cmp_kv=0,
                ori_topk=topk,
                cmp_topk=0,
                has_ori_kv=True,
                has_cmp_kv=False,
                **common,
            )
            if generated.shape != self.plan.shape:
                raise RuntimeError(
                    f"Unexpected HiF8 metadata shape {generated.shape}, expected {self.plan.shape}"
                )
            self.plan.copy_(generated)
            self.signature = signature
        self.last_layer = layer.layer_id
        query, descale = layer.scheme.quantize_query(q)
        output, _ = self.ops.quant_sparse_flash_mla(
            query,
            q_descale=descale,
            ori_kv=cache,
            ori_kv_descale=layer.scheme.k_scale,
            ori_sparse_indices=ordered,
            ori_block_table=block_table,
            metadata=self.plan,
            sinks=self.sinks,
            softmax_scale=layer.scaling,
            topk_value_mode=1,
            return_softmax_lse=False,
            **common,
        )
        # Empty rows include graph padding and unused DP slots.
        return output.masked_fill_((lengths == 0).unsqueeze(-1), 0)
