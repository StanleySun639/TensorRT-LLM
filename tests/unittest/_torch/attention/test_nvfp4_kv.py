# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from utils.util import getSMVersion


@pytest.mark.skipif(
    not torch.cuda.is_available() or getSMVersion() not in (100, 103, 107),
    reason="PrimsTS attention kernels require SM100, SM103, or SM107",
)
@pytest.mark.timeout(300)
def test_prims_ts_nvfp4_decode_raw_buffer_refill() -> None:
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        BatchSparseMLADecodePagedTSWrapper,
    )

    heads, topk = 16, 512
    generator = torch.Generator(device="cuda").manual_seed(181)
    packed = torch.randint(
        0, 256, (topk, 256), device="cuda", dtype=torch.uint8, generator=generator
    )
    scales = torch.exp2(
        torch.randint(-3, 0, (topk, 32), device="cuda", generator=generator).float()
    ).to(torch.float8_e4m3fn)
    cache = torch.cat((packed, scales.view(torch.uint8)), dim=-1)
    indices = torch.randperm(topk, device="cuda", generator=generator).to(torch.int32)[None]
    lengths = torch.full((1,), topk, device="cuda", dtype=torch.int32)
    query = (torch.randn(1, 1, heads, 512, device="cuda", generator=generator) * 0.25).to(
        torch.float8_e4m3fn
    )
    output = torch.empty(1, 1, heads, 512, device="cuda", dtype=torch.bfloat16)
    softmax_scale = 512**-0.5

    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        device=query.device,
        batch_size=1,
        num_qo_heads=heads,
        max_topk=topk,
        q_dtype=query.dtype,
        kv_cache_format="nvfp4",
        softmax_scale=softmax_scale,
    )
    state = wrapper.state
    assert state is not None
    cfg = state["compile_spec"].kernel.make_config()
    assert cfg.async_nvfp4_kv_gather
    assert cfg.single_raw_prefetch
    assert cfg.raw_record_stages == 1
    assert cfg.num_ctas_per_seq_kv == 2
    assert cfg.tile_size_kv == 128

    # D512 records store the even channel in the low nibble and linear block16 scales.
    e2m1 = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device="cuda",
    )
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    decoded = e2m1[nibbles].reshape(topk, 32, 16) * scales.float().unsqueeze(-1)
    selected = decoded.reshape(topk, 512)[indices[0].long()]
    scores = query[0, 0].float() @ selected.T * softmax_scale
    expected = (scores.softmax(dim=-1) @ selected).view_as(output)

    for _ in range(8):
        output.fill_(float("nan"))
        actual = wrapper.run(
            query,
            cache,
            indices,
            lengths,
            out=output,
        )
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(
            actual.float(),
            expected,
            atol=2e-2,
            rtol=2e-2,
        )
