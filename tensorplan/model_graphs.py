"""ATen-structured multi-branch neural DAGs and parametric Drand graph sampler.

Models use natural sequential PyTorch forward() order (`default_order = (0, 1, ..., N-1)`),
explicit cat/upsample/pooling ops, and 3-tuple norm outputs `(out, mean, rstd)`.
`sample_drand_parametric_graph` independently varies per-stage channels, branch expansions,
and mixed FP16/FP32 bitwidths across Drand draws.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Sequence, Tuple

from .ir import GraphIR, HardwareProfile, OpNode, StorageTensor


def _tbytes(h: int, w: int, c: int, bpe: int = 2) -> int:
    return h * w * c * bpe


def _conv_flops(h: int, w: int, cin: int, cout: int, k: int = 3) -> int:
    return 2 * h * w * cin * cout * k * k


def _conv_wbytes(cin: int, cout: int, k: int = 3, wbpe: int = 2) -> int:
    return cin * cout * k * k * wbpe


def _dwconv_flops(h: int, w: int, c: int, k: int = 3) -> int:
    return 2 * h * w * c * k * k


def _dwconv_wbytes(c: int, k: int = 3, wbpe: int = 2) -> int:
    return c * k * k * wbpe


def _elem_flops(h: int, w: int, c: int, mult: int = 4) -> int:
    return h * w * c * mult


class _DAGBuilder:
    def __init__(self, graph_id: str, model_family: str, hw: HardwareProfile) -> None:
        self.graph_id = graph_id
        self.model_family = model_family
        self.hw = hw
        self._ops: List[OpNode] = []
        self._storage_size: Dict[int, int] = {}
        self._storage_prod: Dict[int, int] = {}
        self._storage_cons: Dict[int, List[int]] = {}
        self._storage_name: Dict[int, str] = {}
        self._graph_inputs: set[int] = set()
        self._graph_outputs: set[int] = set()
        self._next_sid = 0

    def add_input(self, size_bytes: int, name: str) -> int:
        sid = self._next_sid
        self._next_sid += 1
        self._storage_size[sid] = size_bytes
        self._storage_prod[sid] = -1
        self._storage_cons[sid] = []
        self._storage_name[sid] = name
        self._graph_inputs.add(sid)
        return sid

    def add_op(
        self,
        name: str,
        op_type: str,
        inputs: List[int],
        out_size_bytes: int,
        flops: int,
        weight_bytes: int = 0,
        extra_output_sizes: Sequence[int] = (),
    ) -> int:
        """Add an op emitting primary output storage_id (+ optional 0-consumer auxiliary tuple outputs)."""
        oid = len(self._ops)
        uniq_in = tuple(dict.fromkeys(inputs))
        deps = tuple(dict.fromkeys(self._storage_prod[i] for i in uniq_in if self._storage_prod[i] >= 0))
        for i in uniq_in:
            self._storage_cons[i].append(oid)

        out_sids: List[int] = []
        primary_sid = self._next_sid
        self._next_sid += 1
        self._storage_size[primary_sid] = out_size_bytes
        self._storage_prod[primary_sid] = oid
        self._storage_cons[primary_sid] = []
        self._storage_name[primary_sid] = f"{name}_out"
        out_sids.append(primary_sid)

        for aux_idx, aux_sz in enumerate(extra_output_sizes):
            asid = self._next_sid
            self._next_sid += 1
            self._storage_size[asid] = aux_sz
            self._storage_prod[asid] = oid
            self._storage_cons[asid] = []
            self._storage_name[asid] = f"{name}_aux{aux_idx}"
            out_sids.append(asid)

        self._ops.append(
            OpNode(
                op_id=oid,
                name=name,
                op_type=op_type,
                input_storages=uniq_in,
                output_storages=tuple(out_sids),
                flops=flops,
                const_weight_bytes=weight_bytes,
                deps=deps,
            )
        )
        return primary_sid

    def mark_output(self, sid: int) -> None:
        self._graph_outputs.add(sid)

    def build(self) -> GraphIR:
        """Build GraphIR in natural sequential forward() order (0, 1, ..., N-1)."""
        storages = tuple(
            StorageTensor(
                storage_id=sid,
                size_bytes=self._storage_size[sid],
                producer_op=self._storage_prod[sid],
                consumer_ops=tuple(dict.fromkeys(self._storage_cons[sid])),
                is_graph_output=(sid in self._graph_outputs),
                is_graph_input=(sid in self._graph_inputs),
                name=self._storage_name[sid],
            )
            for sid in range(self._next_sid)
        )
        return GraphIR(
            graph_id=self.graph_id,
            model_family=self.model_family,
            ops=tuple(self._ops),
            storages=storages,
            hw=self.hw,
            default_order=tuple(range(len(self._ops))),
        )


def build_diffusion_unet_graph(
    hw: HardwareProfile | None = None,
    base_res: int = 128,
    stage_chs: Tuple[int, int, int, int] = (64, 96, 128, 192),
    branch_exp_mults: Tuple[int, int] = (2, 3),  # Branch A, Branch B expansion ratios (in halves: 2=1.0x, 3=1.5x)
    stage_bpes: Tuple[int, int, int, int] = (2, 2, 2, 2),
    graph_id: str = "unet2d_diffusion_policy_128",
) -> GraphIR:
    """Multi-scale Diffusion-Policy UNet with ATen-faithful cat, native_group_norm 3-tuples & natural DFS order.

    Natural PyTorch `forward()` executes Branch A (context) -> Branch B (wide detail) -> Branch C (light
    projection) sequentially. Reordering heavy-peak branches + selective long-lived skip spilling cuts SRAM.
    """
    hw = hw or HardwareProfile("edge_robotics_sram_8mb", align_bytes=64, rho_sram=32, beta_hw=128)
    b = _DAGBuilder(graph_id, "diffusion_unet", hw)
    bpe0 = stage_bpes[0]
    x0 = b.add_input(_tbytes(base_res, base_res, 16, bpe0), "latent_in")

    res = [base_res, base_res // 2, base_res // 4, base_res // 8]
    cur = x0
    cur_c = 16
    skips: List[int] = []

    for s_idx in range(4):
        h = w = res[s_idx]
        c = stage_chs[s_idx]
        bpe = stage_bpes[s_idx]
        sname = f"s{s_idx}"

        stem = b.add_op(
            f"enc_{sname}_stem", "conv2d", [cur],
            _tbytes(h, w, c, bpe), _conv_flops(h, w, cur_c, c, 3), _conv_wbytes(cur_c, c, 3, bpe),
        )
        # Branch A: compact context branch (output c // 2)
        c_a = max(16, (c * branch_exp_mults[0]) // 2)
        c_a_out = max(16, c // 2)
        a1 = b.add_op(
            f"enc_{sname}_bA_conv1", "conv2d", [stem],
            _tbytes(h, w, c_a, bpe), _conv_flops(h, w, c, c_a, 3), _conv_wbytes(c, c_a, 3, bpe),
        )
        # ATen native_group_norm emits (out, mean, rstd) 3-tuple.
        a2 = b.add_op(
            f"enc_{sname}_bA_gn", "native_group_norm", [a1],
            _tbytes(h, w, c_a, bpe), _elem_flops(h, w, c_a, 6), c_a * 4 * bpe,
            extra_output_sizes=(32 * bpe, 32 * bpe),
        )
        a3 = b.add_op(
            f"enc_{sname}_bA_proj", "conv2d", [a2],
            _tbytes(h, w, c_a_out, bpe), _conv_flops(h, w, c_a, c_a_out, 1), _conv_wbytes(c_a, c_a_out, 1, bpe),
        )

        # Branch B: wide inverted-bottleneck branch (runs after Branch A in forward()).
        c_b = max(24, (c * branch_exp_mults[1]) // 2)
        c_b_out = max(16, c - c_a_out)
        b1 = b.add_op(
            f"enc_{sname}_bB_expand", "conv2d", [stem],
            _tbytes(h, w, c_b, bpe), _conv_flops(h, w, c, c_b, 1), _conv_wbytes(c, c_b, 1, bpe),
        )
        b2 = b.add_op(
            f"enc_{sname}_bB_dw", "depthwise_conv", [b1],
            _tbytes(h, w, c_b, bpe), _dwconv_flops(h, w, c_b, 5), _dwconv_wbytes(c_b, 5, bpe),
        )
        b3 = b.add_op(
            f"enc_{sname}_bB_proj", "conv2d", [b2],
            _tbytes(h, w, c_b_out, bpe), _conv_flops(h, w, c_b, c_b_out, 1), _conv_wbytes(c_b, c_b_out, 1, bpe),
        )

        # Explicit ATen cat buffer + fuse conv
        cat_ab = b.add_op(
            f"enc_{sname}_cat", "cat", [a3, b3],
            _tbytes(h, w, c_a_out + c_b_out, bpe), _elem_flops(h, w, c_a_out + c_b_out, 1), 0,
        )
        merged = b.add_op(
            f"enc_{sname}_fuse", "conv2d", [cat_ab],
            _tbytes(h, w, c, bpe), _conv_flops(h, w, c_a_out + c_b_out, c, 1), _conv_wbytes(c_a_out + c_b_out, c, 1, bpe),
        )
        skips.append(merged)
        if s_idx < 3:
            nh = h // 2
            cur = b.add_op(
                f"enc_{sname}_down", "strided_conv", [merged],
                _tbytes(nh, nh, c, stage_bpes[s_idx + 1]),
                _conv_flops(nh, nh, c, c, 3), _conv_wbytes(c, c, 3, bpe),
            )
            cur_c = c
        else:
            cur = merged
            cur_c = c

    # Bottleneck residual MLP block (valid ATen conv + add)
    bh, bc, bbpe = res[3], stage_chs[3], stage_bpes[3]
    m1 = b.add_op("mid_conv1", "conv2d", [cur], _tbytes(bh, bh, bc * 2, bbpe), _conv_flops(bh, bh, bc, bc * 2, 1), _conv_wbytes(bc, bc * 2, 1, bbpe))
    m2 = b.add_op("mid_dw", "depthwise_conv", [m1], _tbytes(bh, bh, bc * 2, bbpe), _dwconv_flops(bh, bh, bc * 2, 3), _dwconv_wbytes(bc * 2, 3, bbpe))
    m3 = b.add_op("mid_proj", "conv2d", [m2], _tbytes(bh, bh, bc, bbpe), _conv_flops(bh, bh, bc * 2, bc, 1), _conv_wbytes(bc * 2, bc, 1, bbpe))
    cur = b.add_op("mid_add", "add", [m3, cur], _tbytes(bh, bh, bc, bbpe), _elem_flops(bh, bh, bc, 2), 0)

    # Decoder consuming skips in reverse order (explicit aten.cat + conv2d)
    for idx in range(3, -1, -1):
        h = w = res[idx]
        c = stage_chs[idx]
        bpe = stage_bpes[idx]
        sname = f"s{idx}"
        up = b.add_op(
            f"dec_{sname}_up", "upsample_conv", [cur],
            _tbytes(h, w, c, bpe), _conv_flops(h, w, cur_c, c, 3), _conv_wbytes(cur_c, c, 3, bpe),
        )
        cat_s = b.add_op(
            f"dec_{sname}_cat", "cat", [up, skips[idx]],
            _tbytes(h, w, 2 * c, bpe), _elem_flops(h, w, 2 * c, 1), 0,
        )
        d1 = b.add_op(
            f"dec_{sname}_conv1", "conv2d", [cat_s],
            _tbytes(h, w, c, bpe), _conv_flops(h, w, 2 * c, c, 3), _conv_wbytes(2 * c, c, 3, bpe),
        )
        d2 = b.add_op(
            f"dec_{sname}_gn", "native_group_norm", [d1],
            _tbytes(h, w, c, bpe), _elem_flops(h, w, c, 6), c * 4 * bpe,
            extra_output_sizes=(32 * bpe, 32 * bpe),
        )
        cur = b.add_op(
            f"dec_{sname}_conv2", "conv2d", [d2],
            _tbytes(h, w, c, bpe), _conv_flops(h, w, c, c, 3), _conv_wbytes(c, c, 3, bpe),
        )
        cur_c = c

    out = b.add_op(
        "head_out", "conv2d", [cur],
        _tbytes(base_res, base_res, 16, bpe0), _conv_flops(base_res, base_res, cur_c, 16, 3), _conv_wbytes(cur_c, 16, 3, bpe0),
    )
    b.mark_output(out)
    return b.build()


def build_multi_camera_fpn_perception_graph(
    hw: HardwareProfile | None = None,
    base_res: int = 96,
    stage_chs: Tuple[int, int, int] = (48, 72, 96),
    stage_exps: Tuple[int, int, int] = (3, 3, 4),
    n_cams: int = 3,
    stage_bpes: Tuple[int, int, int] = (2, 2, 2),
    graph_id: str = "multicam_fpn_perception_3cam",
) -> GraphIR:
    """Multi-camera perception encoder with FPN multi-scale fusion (natural per-camera forward() order).

    Sequential per-camera execution holds earlier cameras' p3/p4/p5 skips live while later cameras
    peak. Stage-major scheduling and selective skip spilling reduce peak SRAM.
    """
    hw = hw or HardwareProfile("edge_robotics_dsp_12mb", align_bytes=64, rho_sram=32, beta_hw=128)
    b = _DAGBuilder(graph_id, "fpn_perception", hw)

    bpe0 = stage_bpes[0]
    cams = [b.add_input(_tbytes(base_res, base_res, 8, bpe0), f"cam_{c}") for c in range(n_cams)]
    cam_feats: List[List[int]] = [[] for _ in range(n_cams)]

    stages = [
        ("p3", base_res, stage_chs[0], stage_chs[0] * stage_exps[0], stage_bpes[0]),
        ("p4", base_res // 2, stage_chs[1], stage_chs[1] * stage_exps[1], stage_bpes[1]),
        ("p5", base_res // 4, stage_chs[2], stage_chs[2] * stage_exps[2], stage_bpes[2]),
    ]

    for c in range(n_cams):
        cur = cams[c]
        in_c = 8
        for sname, h, c_out, c_exp, bpe in stages:
            h1 = b.add_op(
                f"c{c}_{sname}_expand", "conv2d", [cur],
                _tbytes(h, h, c_exp, bpe), _conv_flops(h, h, in_c, c_exp, 1), _conv_wbytes(in_c, c_exp, 1, bpe),
            )
            h2 = b.add_op(
                f"c{c}_{sname}_dw", "depthwise_conv", [h1],
                _tbytes(h, h, c_exp, bpe), _dwconv_flops(h, h, c_exp, 3), _dwconv_wbytes(c_exp, 3, bpe),
            )
            h3 = b.add_op(
                f"c{c}_{sname}_proj", "conv2d", [h2],
                _tbytes(h, h, c_out, bpe), _conv_flops(h, h, c_exp, c_out, 3), _conv_wbytes(c_exp, c_out, 3, bpe),
            )
            h4 = b.add_op(
                f"c{c}_{sname}_bn", "native_batch_norm", [h3],
                _tbytes(h, h, c_out, bpe), _elem_flops(h, h, c_out, 4), c_out * 4 * bpe,
                extra_output_sizes=(c_out * bpe, c_out * bpe),
            )
            cam_feats[c].append(h4)
            cur = h4
            in_c = c_out

    # Cross-camera FPN fusion with explicit aten.cat + conv2d
    h5, c5, bpe5 = stages[2][1], stages[2][2], stages[2][4]
    h4, c4, bpe4 = stages[1][1], stages[1][2], stages[1][4]
    h3, c3, bpe3 = stages[0][1], stages[0][2], stages[0][4]

    cat_p5 = b.add_op("cat_p5", "cat", [cam_feats[c][2] for c in range(n_cams)], _tbytes(h5, h5, n_cams * c5, bpe5), _elem_flops(h5, h5, n_cams * c5, 1), 0)
    fused_p5 = b.add_op("fuse_p5", "conv2d", [cat_p5], _tbytes(h5, h5, c5, bpe5), _conv_flops(h5, h5, n_cams * c5, c5, 3), _conv_wbytes(n_cams * c5, c5, 3, bpe5))

    up_p4 = b.add_op("up_p5_to_p4", "upsample", [fused_p5], _tbytes(h4, h4, c5, bpe4), _elem_flops(h4, h4, c5, 4), 0)
    cat_p4 = b.add_op("cat_p4", "cat", [cam_feats[c][1] for c in range(n_cams)] + [up_p4], _tbytes(h4, h4, n_cams * c4 + c5, bpe4), _elem_flops(h4, h4, n_cams * c4 + c5, 1), 0)
    fused_p4 = b.add_op("fuse_p4", "conv2d", [cat_p4], _tbytes(h4, h4, c4, bpe4), _conv_flops(h4, h4, n_cams * c4 + c5, c4, 3), _conv_wbytes(n_cams * c4 + c5, c4, 3, bpe4))

    up_p3 = b.add_op("up_p4_to_p3", "upsample", [fused_p4], _tbytes(h3, h3, c4, bpe3), _elem_flops(h3, h3, c4, 4), 0)
    cat_p3 = b.add_op("cat_p3", "cat", [cam_feats[c][0] for c in range(n_cams)] + [up_p3], _tbytes(h3, h3, n_cams * c3 + c4, bpe3), _elem_flops(h3, h3, n_cams * c3 + c4, 1), 0)
    fused_p3 = b.add_op("fuse_p3", "conv2d", [cat_p3], _tbytes(h3, h3, c3, bpe3), _conv_flops(h3, h3, n_cams * c3 + c4, c3, 3), _conv_wbytes(n_cams * c3 + c4, c3, 3, bpe3))

    # Dual task heads with explicit spatial alignment upsamples & cat
    p4_to_p3 = b.add_op("head_up_p4", "upsample", [fused_p4], _tbytes(h3, h3, c4, bpe3), _elem_flops(h3, h3, c4, 4), 0)
    depth_cat = b.add_op("head_depth_cat", "cat", [fused_p3, p4_to_p3], _tbytes(h3, h3, c3 + c4, bpe3), _elem_flops(h3, h3, c3 + c4, 1), 0)
    depth_h = b.add_op("head_depth_1", "conv2d", [depth_cat], _tbytes(h3, h3, c3, bpe3), _conv_flops(h3, h3, c3 + c4, c3, 3), _conv_wbytes(c3 + c4, c3, 3, bpe3))
    depth_out = b.add_op("head_depth_out", "conv2d", [depth_h], _tbytes(h3, h3, 8, bpe3), _conv_flops(h3, h3, c3, 8, 3), _conv_wbytes(c3, 8, 3, bpe3))

    p5_to_p3 = b.add_op("head_up_p5", "upsample", [fused_p5], _tbytes(h3, h3, c5, bpe3), _elem_flops(h3, h3, c5, 4), 0)
    seg_cat = b.add_op("head_seg_cat", "cat", [fused_p3, p5_to_p3], _tbytes(h3, h3, c3 + c5, bpe3), _elem_flops(h3, h3, c3 + c5, 1), 0)
    seg_h = b.add_op("head_seg_1", "conv2d", [seg_cat], _tbytes(h3, h3, c3, bpe3), _conv_flops(h3, h3, c3 + c5, c3, 3), _conv_wbytes(c3 + c5, c3, 3, bpe3))
    seg_out = b.add_op("head_seg_out", "conv2d", [seg_h], _tbytes(h3, h3, 16, bpe3), _conv_flops(h3, h3, c3, 16, 3), _conv_wbytes(c3, 16, 3, bpe3))

    b.mark_output(depth_out)
    b.mark_output(seg_out)
    return b.build()


def build_multibranch_nas_inception_graph(
    hw: HardwareProfile | None = None,
    base_res: int = 96,
    block_chs: Tuple[int, ...] = (64, 64, 96, 96),
    path_mults: Tuple[int, int, int] = (3, 4, 2),  # Half-multipliers for paths 0, 1, 2
    block_bpes: Tuple[int, ...] = (2, 2, 2, 2),
    graph_id: str = "inception_nas_4path_edge",
) -> GraphIR:
    """4-Path Heterogeneous Inception/NAS Vision Backbone (ATen-faithful, natural sequential PyTorch DFS order)."""
    if not block_chs or len(block_chs) != len(block_bpes):
        raise ValueError("block_chs and block_bpes must be non-empty and have equal length")
    hw = hw or HardwareProfile("edge_mcu_npu_sram_6mb", align_bytes=64, rho_sram=32, beta_hw=128)
    b = _DAGBuilder(graph_id, "inception_nas", hw)
    cur_c = block_chs[0]
    bpe0 = block_bpes[0]
    cur = b.add_input(_tbytes(base_res, base_res, cur_c, bpe0), "img_in")
    h = base_res

    for blk, c in enumerate(block_chs):
        bpe = block_bpes[blk]
        if blk == len(block_chs) // 2:
            nh = max(32, h // 2)
            cur = b.add_op(
                f"b{blk}_down", "strided_conv", [cur],
                _tbytes(nh, nh, c, bpe), _conv_flops(nh, nh, cur_c, c, 3), _conv_wbytes(cur_c, c, 3, bpe),
            )
            h = nh
            cur_c = c

        c_out = max(16, c // 4)
        # Path 0: medium 3x3 branch
        c0 = max(16, (c * path_mults[0]) // 2)
        x0 = b.add_op(f"b{blk}_p0_1", "conv2d", [cur], _tbytes(h, h, c0, bpe), _conv_flops(h, h, cur_c, c0, 1), _conv_wbytes(cur_c, c0, 1, bpe))
        x1 = b.add_op(f"b{blk}_p0_2", "conv2d", [x0], _tbytes(h, h, c0, bpe), _conv_flops(h, h, c0, c0, 3), _conv_wbytes(c0, c0, 3, bpe))
        x2 = b.add_op(f"b{blk}_p0_3", "conv2d", [x1], _tbytes(h, h, c_out, bpe), _conv_flops(h, h, c0, c_out, 1), _conv_wbytes(c0, c_out, 1, bpe))

        # Path 1: heavy 5x5 factorized branch
        c1 = max(24, (c * path_mults[1]) // 2)
        y0 = b.add_op(f"b{blk}_p1_1", "conv2d", [cur], _tbytes(h, h, c1, bpe), _conv_flops(h, h, cur_c, c1, 1), _conv_wbytes(cur_c, c1, 1, bpe))
        y1 = b.add_op(f"b{blk}_p1_2", "conv2d", [y0], _tbytes(h, h, c1, bpe), _conv_flops(h, h, c1, c1, 5), _conv_wbytes(c1, c1, 5, bpe))
        y2 = b.add_op(f"b{blk}_p1_3", "conv2d", [y1], _tbytes(h, h, c_out, bpe), _conv_flops(h, h, c1, c_out, 1), _conv_wbytes(c1, c_out, 1, bpe))

        # Path 2: spatial gating branch (explicit cat before 1x1)
        c2 = max(16, (c * path_mults[2]) // 2)
        z0 = b.add_op(f"b{blk}_p2_1", "pool", [cur], _tbytes(h, h, cur_c, bpe), _elem_flops(h, h, cur_c, 9), 0)
        z1 = b.add_op(f"b{blk}_p2_2", "conv2d", [z0], _tbytes(h, h, c2, bpe), _conv_flops(h, h, cur_c, c2, 3), _conv_wbytes(cur_c, c2, 3, bpe))
        zcat = b.add_op(f"b{blk}_p2_cat", "cat", [z1, z0], _tbytes(h, h, c2 + cur_c, bpe), _elem_flops(h, h, c2 + cur_c, 1), 0)
        z2 = b.add_op(f"b{blk}_p2_3", "conv2d", [zcat], _tbytes(h, h, c_out, bpe), _conv_flops(h, h, c2 + cur_c, c_out, 1), _conv_wbytes(c2 + cur_c, c_out, 1, bpe))

        # Path 3: lightweight 1x1 projection
        w0 = b.add_op(f"b{blk}_p3_1", "conv2d", [cur], _tbytes(h, h, c_out, bpe), _conv_flops(h, h, cur_c, c_out, 1), _conv_wbytes(cur_c, c_out, 1, bpe))

        # Explicit ATen cat + 1x1 fuse
        mcat = b.add_op(f"b{blk}_cat", "cat", [x2, y2, z2, w0], _tbytes(h, h, 4 * c_out, bpe), _elem_flops(h, h, 4 * c_out, 1), 0)
        cur = b.add_op(f"b{blk}_fuse", "conv2d", [mcat], _tbytes(h, h, c, bpe), _conv_flops(h, h, 4 * c_out, c, 1), _conv_wbytes(4 * c_out, c, 1, bpe))
        cur_c = c

    # Explicit adaptive_avg_pool2d -> linear classifier head.
    last_bpe = block_bpes[-1]
    gap = b.add_op("global_avg_pool", "adaptive_avg_pool2d", [cur], _tbytes(1, 1, cur_c, last_bpe), _elem_flops(h, h, cur_c, 2), 0)
    out = b.add_op("classifier_head", "linear", [gap], _tbytes(1, 1, 1000, last_bpe), 2 * cur_c * 1000, cur_c * 1000 * last_bpe)
    b.mark_output(out)
    return b.build()


def sample_drand_parametric_graph(drand_pulse: bytes, slot_index: int, attempt: int = 0) -> GraphIR:
    """Parametric graph generator driven by a 32-byte Drand pulse.

    Independently varies per-stage channel widths, per-branch expansion ratios,
    and per-stage FP16/FP32 bitwidths so graphs are not scale-isomorphic across draws.
    """
    if isinstance(slot_index, bool) or not (0 <= slot_index <= 0xFFFFFFFF):
        raise ValueError(f"slot_index {slot_index!r} out of u32 range")
    if isinstance(attempt, bool) or not (0 <= attempt <= 0xFFFF):
        raise ValueError(f"attempt {attempt!r} out of u16 range")
    h = hashlib.sha256(
        b"TP1:param:" + drand_pulse + slot_index.to_bytes(4, "big") + attempt.to_bytes(2, "big")
    ).digest()
    family = h[0] % 3
    align = 16 if (h[1] & 1) == 0 else 64
    beta_hw = 96 + (h[2] % 5) * 16  # 96..160
    hw = HardwareProfile(name=f"drand_hw_a{align}_b{beta_hw}", align_bytes=align, rho_sram=32, beta_hw=beta_hw)
    tag = h[:4].hex()

    if family == 0:
        res = (96, 112, 128, 144)[h[3] % 4]
        # Independent per-stage channels.
        chs = (
            48 + (h[4] % 4) * 8,
            64 + (h[5] % 5) * 8,
            96 + (h[6] % 5) * 16,
            128 + (h[7] % 5) * 16,
        )
        exps = (2 + (h[8] % 2), 3 + (h[9] % 3))  # Independent Branch A & B expansions
        bpes = tuple(4 if ((h[10] >> k) & 1) and k >= 2 else 2 for k in range(4))
        return build_diffusion_unet_graph(
            hw=hw, base_res=res, stage_chs=chs, branch_exp_mults=exps, stage_bpes=bpes,
            graph_id=f"drand_unet_{tag}_r{res}",
        )
    elif family == 1:
        res = (64, 80, 96, 112)[h[3] % 4]
        chs = (
            32 + (h[4] % 4) * 8,
            48 + (h[5] % 4) * 8,
            64 + (h[6] % 5) * 16,
        )
        exps = (2 + (h[7] % 3), 2 + (h[8] % 3), 3 + (h[9] % 3))
        n_cams = 3 + (h[10] % 2)
        bpes = tuple(4 if ((h[11] >> k) & 1) and k >= 1 else 2 for k in range(3))
        return build_multi_camera_fpn_perception_graph(
            hw=hw, base_res=res, stage_chs=chs, stage_exps=exps, n_cams=n_cams, stage_bpes=bpes,
            graph_id=f"drand_fpn_{tag}_{n_cams}c_r{res}",
        )
    else:
        res = (64, 80, 96, 112)[h[3] % 4]
        n_blocks = 3 + (h[4] % 3)  # 3, 4, or 5 blocks
        chs = tuple(48 + (h[5 + k] % 5) * 16 for k in range(n_blocks))
        pmults = (2 + (h[10] % 3), 3 + (h[11] % 3), 2 + (h[12] % 2))
        bpes = tuple(4 if ((h[13] >> k) & 1) and k >= n_blocks - 1 else 2 for k in range(n_blocks))
        return build_multibranch_nas_inception_graph(
            hw=hw, base_res=res, block_chs=chs, path_mults=pmults, block_bpes=bpes,
            graph_id=f"drand_nas_{tag}_d{n_blocks}_r{res}",
        )


def get_hero_benchmark_graphs() -> List[GraphIR]:
    return [
        build_diffusion_unet_graph(),
        build_multi_camera_fpn_perception_graph(),
        build_multibranch_nas_inception_graph(),
    ]
