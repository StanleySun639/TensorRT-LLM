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
from _torch.helpers import calc_diff
from utils.util import getSMVersion


@pytest.mark.skipif(
    not torch.cuda.is_available() or getSMVersion() not in (100, 103),
    reason="The test requires CUDA on SM100/SM103.",
)
@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "use_2cta_instrs,cluster_shape_mn",
    [
        pytest.param(False, (1, 1), id="single-cta"),
        pytest.param(False, (1, 2), id="multicast-cluster"),
        pytest.param(True, (2, 1), id="two-cta-mma"),
    ],
)
def test_cute_dsl_fp8_block_scale_gemm_cluster_sync(use_2cta_instrs, cluster_shape_mn):
    import cuda.bindings.driver as cuda
    import cutlass

    from tensorrt_llm._torch.cute_dsl_utils import graph_safe_cute_tensor
    from tensorrt_llm._torch.kernels.blackwell.blockwise_gemm.blockwise_gemm import (
        Sm100BlockwiseGemmKernel,
    )

    m, n, k = 256, 256, 1536
    generator = torch.Generator(device="cuda").manual_seed(173)
    a = torch.randn((m, k), generator=generator, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((n, k), generator=generator, device="cuda").to(torch.float8_e4m3fn)
    a_sf = 0.5 + torch.rand((k // 128, m), generator=generator, device="cuda")
    b_sf = (0.5 + torch.rand((n // 128, k // 128), generator=generator, device="cuda")) / k**0.5
    dequantized_a = a.double() * a_sf.t().double().repeat_interleave(128, 1)
    dequantized_b = b.double() * b_sf.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    dequantized_product = dequantized_a @ dequantized_b.t()
    output = torch.full((1, m, n), float("nan"), dtype=torch.bfloat16, device="cuda").permute(
        1, 2, 0
    )
    kernel = Sm100BlockwiseGemmKernel(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=use_2cta_instrs,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=cluster_shape_mn,
    )
    kernel.__call__(
        graph_safe_cute_tensor(a.unsqueeze(0).permute(1, 2, 0)),
        graph_safe_cute_tensor(b.unsqueeze(0).permute(1, 2, 0)),
        graph_safe_cute_tensor(output),
        graph_safe_cute_tensor(a_sf.unsqueeze(0).permute(2, 1, 0)),
        graph_safe_cute_tensor(b_sf.unsqueeze(0).permute(1, 2, 0)),
        1,
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize()
    actual = output[..., 0]
    configuration = (use_2cta_instrs, cluster_shape_mn)
    assert torch.isfinite(actual).all(), configuration
    torch.testing.assert_close(
        actual.double(),
        dequantized_product,
        rtol=1e-2,
        atol=1e-3 * dequantized_product.abs().amax().item(),
        msg=lambda msg: f"{configuration}: {msg}",
    )
    assert calc_diff(actual, dequantized_product) < 1e-5, configuration
