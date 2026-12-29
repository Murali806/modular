window.SOURCE_MANIFEST = {
  "arch": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/arch.py",
    "lines": 50,
    "sha256": "4eb08727e232a38def44ae51f5cae1b04c344e1735e17f9d0f0b530eb5961cfc",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "config": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/model_config.py",
    "lines": 227,
    "sha256": "cffd25e136c43d4544cf3e4f2bde8f7f9bf7ba49f1245cbf1eb3c44cadf9b880",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "model": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/model.py",
    "lines": 229,
    "sha256": "f74f563513a733fce2ef0573c706d91dcc7971ddc6f1bb2436bd669ac00abff6",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "block": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/minimax_m2.py",
    "lines": 771,
    "sha256": "b37c2cedbd2c67862344313f886bee3fb47e7a40b35eb7d3295166b3e5ad3bc1",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "weights": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/weight_adapters.py",
    "lines": 135,
    "sha256": "2cf99547dec9634ba731e36310a7f4560595a1a3649318eaffedbea373777150",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "attention": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/layers/attention.py",
    "lines": 484,
    "sha256": "477856d6e3aca516f44260cb97772250eb848af0a9d05eb8bd242c659ff5f920",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "rope": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/layers/rotary_embedding.py",
    "lines": 67,
    "sha256": "5e82dcf631aaaead90ac8b56fd222c8022325926fc5a6fca347b97919bb30387",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "recipe": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/recipes/minimax_m2_8x_b200.yaml",
    "lines": 23,
    "sha256": "23b95236443e9b0358c6127cc63e6ce95dcaf7f31fa770679fcb5a71230ea6cf",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "llama_model": {
    "path": "max/python/max/pipelines/architectures/llama3/model.py",
    "lines": 389,
    "sha256": "0714e4a71b348c2239ee31885ecd85c7df48af15705627f41e8a20402346f867",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "graphs": {
    "path": "max/python/max/pipelines/lib/graph_specs.py",
    "lines": 401,
    "sha256": "74a83b6c2b97cf7432d7315dffbfd12646078970364905b5c9fc89497aa314fe",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "router": {
    "path": "max/python/max/nn/moe/sigmoid_router.py",
    "lines": 177,
    "sha256": "9daff52c496cb032b91594facee6b0e15d6844a708b5d10cf63424a509500692",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "moe": {
    "path": "max/python/max/nn/moe/moe.py",
    "lines": 899,
    "sha256": "9759d5a6819deb74dc858d6f87ddd4ba8a5dc8da33aa94463d64e08a195efa0c",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "moe_fp8": {
    "path": "max/python/max/nn/moe/moe_fp8.py",
    "lines": 784,
    "sha256": "27635828b96fc4ce3edf1ac1d6eb76caccc7ddba76345216aa769c6596a8fa96",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "strategy": {
    "path": "max/python/max/nn/moe/quant_strategy.py",
    "lines": 927,
    "sha256": "8c7fc1b01ea6f879ad2e6f96bdcbd074da2ca3b64eeace6f138dc8d61a3259ab",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "ep_forward": {
    "path": "max/python/max/nn/moe/expert_parallel.py",
    "lines": 542,
    "sha256": "d59400c589121ffc439bcf766b585a04fa69b965ee953035126f09494330e5ea",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "ep_manager": {
    "path": "max/python/max/nn/comm/ep/ep_manager.py",
    "lines": 1561,
    "sha256": "7a9bda2270a3df82782e6501c4714f350a49542027ed84c5af23ca2543afa9a7",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "ep_ops": {
    "path": "max/python/max/nn/comm/ep/ep_kernels.py",
    "lines": 1752,
    "sha256": "f78ec4afb141679140e9d51a6e98e70a2ff5bf6833d18f2a7f5861ad01bfae04",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "kernels_py": {
    "path": "max/python/max/nn/kernels.py",
    "lines": 14871,
    "sha256": "d8c46efd4157332174c57c6b73caa0b9ca123d83ccb7097017d93d07958580d7",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "router_adapter": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/kernels.mojo",
    "lines": 6015,
    "sha256": "168762fdffb273db6ff52efc11f79a52acd9150170c29b59d0b6ee32ef107634",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "router_gpu": {
    "path": "max/kernels/src/nn/moe.mojo",
    "lines": 3046,
    "sha256": "8942d87b0a7a8f1cd1fa92fb7aaf69b3c136ba5d1a81e1741f09f424167a8424",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "ep_adapter": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/ep.mojo",
    "lines": 3346,
    "sha256": "5a4190735b0955b59d8944b4063c07973a9b89728f80ff80f4f8af679842b3a1",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "ep_host": {
    "path": "max/kernels/src/shmem/ep.mojo",
    "lines": 1724,
    "sha256": "ecaf9a096036daee0fd2aa9d6037884028c9b1d0fc9dad84f4398c966f76884b",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "ep_gpu": {
    "path": "max/kernels/src/shmem/ep_comm.mojo",
    "lines": 7588,
    "sha256": "81b6eadd208c82b21c797d15e9bf3a372bbccf6625756d5e143f2d5902aa1117",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "gemm_adapter": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/linalg.mojo",
    "lines": 2733,
    "sha256": "446dfb6d59d99238402d956cbb51cf9ac48ffb6a1a552553acd3173e2260da1d",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "gemm": {
    "path": "max/kernels/src/linalg/grouped_matmul_sm100_blockwise_fp8.mojo",
    "lines": 3147,
    "sha256": "b0af8761e660523eb10692fe76bf289ad5973040b6bb4fc7fdfd2a5eb31b47e1",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "scheduler": {
    "path": "max/kernels/src/linalg/grouped_matmul_tile_scheduler.mojo",
    "lines": 330,
    "sha256": "7547293a3de5408c8f9c8e82ef805ee53e507677ca8f6eb55865b7af1fae25c2",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "sm100": {
    "path": "max/kernels/src/linalg/matmul/gpu/sm100/matmul.mojo",
    "lines": 395,
    "sha256": "d9197d021c639cfc555c33ab48ae8f47fc91372be9dd4b822c10e98f2e03a30e",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "pipeline": {
    "path": "max/kernels/src/structured_kernels/pipeline.mojo",
    "lines": 858,
    "sha256": "a9285825b7a44d67b3d6d16492220c0ba37c902c87fb91718a8231b384120c6a",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "quant_adapter": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/quantization.mojo",
    "lines": 1840,
    "sha256": "a8b0fbfc63ab6dcded44a7c0de3d347c9f81cc5a88655b5b3cf3ea8bc95bcd48",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "quant_gpu": {
    "path": "max/kernels/src/linalg/fp8_quantization.mojo",
    "lines": 2389,
    "sha256": "83ac1e7bcc40e058c439f89abd4321a435067818106eb56f24fc31c9c844c35a",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  },
  "target": {
    "path": "max/mojo/max/_plugin/cuda/targets.mojo",
    "lines": 957,
    "sha256": "068cc0363adade340cacdb3252e574f737e362de0a325b623948485a3941bb3f",
    "revision": "b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3"
  }
};
