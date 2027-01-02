window.DEEP_SOURCE_MANIFEST = {
  "attention": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/layers/attention.py",
    "lines": 484,
    "sha256": "477856d6e3aca516f44260cb97772250eb848af0a9d05eb8bd242c659ff5f920",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "block": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/minimax_m2.py",
    "lines": 771,
    "sha256": "b37c2cedbd2c67862344313f886bee3fb47e7a40b35eb7d3295166b3e5ad3bc1",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "model": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/model.py",
    "lines": 229,
    "sha256": "f74f563513a733fce2ef0573c706d91dcc7971ddc6f1bb2436bd669ac00abff6",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "weights": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/weight_adapters.py",
    "lines": 135,
    "sha256": "2cf99547dec9634ba731e36310a7f4560595a1a3649318eaffedbea373777150",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "moe_fp8": {
    "path": "max/python/max/nn/moe/moe_fp8.py",
    "lines": 784,
    "sha256": "27635828b96fc4ce3edf1ac1d6eb76caccc7ddba76345216aa769c6596a8fa96",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "ep_manager": {
    "path": "max/python/max/nn/comm/ep/ep_manager.py",
    "lines": 1561,
    "sha256": "7a9bda2270a3df82782e6501c4714f350a49542027ed84c5af23ca2543afa9a7",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "gemm": {
    "path": "max/kernels/src/linalg/grouped_matmul_sm100_blockwise_fp8.mojo",
    "lines": 3147,
    "sha256": "b0af8761e660523eb10692fe76bf289ad5973040b6bb4fc7fdfd2a5eb31b47e1",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_graph": {
    "path": "max/python/max/graph/graph.py",
    "lines": 1844,
    "sha256": "1d22145baa183f535d9e707aa959b7cb833ef4c150d39e2ebccf66e24923edb4",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_graph_transfer": {
    "path": "max/python/max/graph/ops/transfer_to.py",
    "lines": 132,
    "sha256": "cf228a85d73979f4d97d8a525dc8af6329e7fcec2f0a36e8058b6f85b84074b3",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_mogg_mgp": {
    "path": "GraphCompiler/lib/Conversion/MOGGToMGP/MOGGToMGP.cpp",
    "lines": 2470,
    "sha256": "1e9cf7fbdcf2f0cee8f011dc57a13d029ad932ffb159658be351e5828870fb23",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "embedding": {
    "path": "max/python/max/nn/embedding.py",
    "lines": 258,
    "sha256": "d4384a0922dc09d51ef5baac11376f2f1332154fdb0552a1b6deb6642918c6e4",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "rope": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/layers/rotary_embedding.py",
    "lines": 67,
    "sha256": "5e82dcf631aaaead90ac8b56fd222c8022325926fc5a6fca347b97919bb30387",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "qk_rope": {
    "path": "max/kernels/src/nn/fused_qk_rope.mojo",
    "lines": 549,
    "sha256": "c718a473681a2a442b5823695b2b0b9b3208704d0fa34670e41faef37931cc5b",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "config": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/model_config.py",
    "lines": 227,
    "sha256": "cffd25e136c43d4544cf3e4f2bde8f7f9bf7ba49f1245cbf1eb3c44cadf9b880",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "router": {
    "path": "max/python/max/nn/moe/sigmoid_router.py",
    "lines": 177,
    "sha256": "9daff52c496cb032b91594facee6b0e15d6844a708b5d10cf63424a509500692",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "strategy": {
    "path": "max/python/max/nn/moe/quant_strategy.py",
    "lines": 927,
    "sha256": "8c7fc1b01ea6f879ad2e6f96bdcbd074da2ca3b64eeace6f138dc8d61a3259ab",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_linear": {
    "path": "max/python/max/nn/linear.py",
    "lines": 1178,
    "sha256": "e36ffe1bfa94155cab0a7c05b651729755fa33aad236af5d7b7d510003cb4e7d",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_q_rmo_legalize": {
    "path": "GraphCompiler/lib/RMODialect/Transforms/LegalizeRMOOps.cpp",
    "lines": 1249,
    "sha256": "72b37060a7f78f72b7b5899779d47933de50f8a487251ddbb65032799e7a721c",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_async": {
    "path": "AsyncRT/include/AsyncRT/Runtime/AsyncValue.h",
    "lines": 875,
    "sha256": "10d2e560bb44e653f73cdfac4e26af9a84fcd1c52bb08cd9867657e77ea7c01c",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_invokable": {
    "path": "MLRT/lib/GraphRT/MEFExecutor/MEFInvokable.cpp",
    "lines": 979,
    "sha256": "8016b290150483f06eabf592ede1b5c3c3a1488a4af2fcbb131acc16a95914f3",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "qkv_kernel": {
    "path": "max/kernels/src/nn/kv_cache_ragged.mojo",
    "lines": 5720,
    "sha256": "6004d8af8d8e69df3fcb59dac149440949b8a67bd054ac371a5537ec26bfcfe7",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "elementwise_gpu": {
    "path": "max/mojo/max/algorithm/backend/gpu/elementwise.mojo",
    "lines": 1078,
    "sha256": "33001af2bf24fe1108ac65f77c69174b18be0818fa5c7f9bcbc188c54ae3ae26",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_kernels": {
    "path": "max/python/max/nn/kernels.py",
    "lines": 14871,
    "sha256": "d8c46efd4157332174c57c6b73caa0b9ca123d83ccb7097017d93d07958580d7",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "router_gpu": {
    "path": "max/kernels/src/nn/moe.mojo",
    "lines": 3046,
    "sha256": "8942d87b0a7a8f1cd1fa92fb7aaf69b3c136ba5d1a81e1741f09f424167a8424",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "ep_gpu": {
    "path": "max/kernels/src/shmem/ep_comm.mojo",
    "lines": 7588,
    "sha256": "81b6eadd208c82b21c797d15e9bf3a372bbccf6625756d5e143f2d5902aa1117",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "ep_host": {
    "path": "max/kernels/src/shmem/ep.mojo",
    "lines": 1724,
    "sha256": "ecaf9a096036daee0fd2aa9d6037884028c9b1d0fc9dad84f4398c966f76884b",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "tma_state": {
    "path": "max/kernels/src/layout/tma_async.mojo",
    "lines": 4769,
    "sha256": "0d65359e86896322041a9a0de2f283898f57808ea4cd459831641c38bf23cbad",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "pipeline": {
    "path": "max/kernels/src/structured_kernels/pipeline.mojo",
    "lines": 858,
    "sha256": "a9285825b7a44d67b3d6d16492220c0ba37c902c87fb91718a8231b384120c6a",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "quant_gpu": {
    "path": "max/kernels/src/linalg/fp8_quantization.mojo",
    "lines": 2389,
    "sha256": "83ac1e7bcc40e058c439f89abd4321a435067818106eb56f24fc31c9c844c35a",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "ep_forward": {
    "path": "max/python/max/nn/moe/expert_parallel.py",
    "lines": 542,
    "sha256": "d59400c589121ffc439bcf766b585a04fa69b965ee953035126f09494330e5ea",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "gather_gpu": {
    "path": "max/kernels/src/nn/gather_scatter.mojo",
    "lines": 2191,
    "sha256": "2b5ed3d1b1d92b33f30da69886d33c307193f799be4596ad13eed6bdb5ea68a0",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "sm100_attention_body": {
    "path": "max/kernels/src/nn/attention/gpu/nvidia/sm100/kernel.mojo",
    "lines": 916,
    "sha256": "c913dc49762e153b2d8398b861ab2bd799ddf3f40518e433fb23d4cd64ba9f28",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "recipe": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/recipes/minimax_m2_8x_b200.yaml",
    "lines": 23,
    "sha256": "23b95236443e9b0358c6127cc63e6ce95dcaf7f31fa770679fcb5a71230ea6cf",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "arch": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/arch.py",
    "lines": 50,
    "sha256": "4eb08727e232a38def44ae51f5cae1b04c344e1735e17f9d0f0b530eb5961cfc",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_kernel_tokenizer": {
    "path": "max/python/max/pipelines/lib/tokenizer.py",
    "lines": 1453,
    "sha256": "29996b05cbdbb0693331f585a5f8ecfed0db3342bd818cccebd2affdef002d8b",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_weights_safetensors": {
    "path": "max/python/max/graph/weights/load_safetensors.py",
    "lines": 307,
    "sha256": "ef9c24eaf924dbe697e16c74cf10c85366c236862d5597949ebbe480bc4698f0",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_safetensors_storage": {
    "path": "GraphCompiler/lib/Support/SafeTensor/SafeTensor.cpp",
    "lines": 276,
    "sha256": "3abf726c52f4d11385f9bec73875ea2191a188499f58ed70c5849a2401b58eb5",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_nn_layer": {
    "path": "max/python/max/nn/layer/layer.py",
    "lines": 993,
    "sha256": "890391d0c50b5d19ba330fa38642e4fb33b64dbb8bb5b950ea8a680cb3ac327f",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "graphs": {
    "path": "max/python/max/pipelines/lib/graph_specs.py",
    "lines": 401,
    "sha256": "74a83b6c2b97cf7432d7315dffbfd12646078970364905b5c9fc89497aa314fe",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_graph_weight": {
    "path": "max/python/max/graph/weight.py",
    "lines": 955,
    "sha256": "a793a0d417aa898c9a232e72b1422384c017b1b1546e5c6dc10d4d260344192c",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "dp": {
    "path": "max/python/max/nn/data_parallelism/split_batch.py",
    "lines": 284,
    "sha256": "f2860a849f0678f14768248df7726db5c696ce3a9d988b6e69d8096ac5a467e3",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "quant_ops": {
    "path": "max/python/max/nn/quant_ops.py",
    "lines": 1155,
    "sha256": "6ebfc9b04991da3b103ae7daf7c3e373297d9899cb1936da2588a588419129e3",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_norm": {
    "path": "max/python/max/nn/norm/rms_norm.py",
    "lines": 145,
    "sha256": "f8d97f86f5afebb7d84e5b918f606711be63495132867629ef6264ccc2722e9f",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_rms_graph": {
    "path": "max/python/max/graph/ops/rms_norm.py",
    "lines": 153,
    "sha256": "79b435b41f36be7368681466ef2d4cd65312acb9f0fbddcaa0323f059456dae9",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_engine": {
    "path": "max/python/max/engine/api.py",
    "lines": 1565,
    "sha256": "97f0592962c1853c884c8d8145a0faf4aa9ca622262271de4b080990b47da017",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_frontend": {
    "path": "GraphCompiler/lib/FrameworkFrontend/FrameworkFrontend.cpp",
    "lines": 530,
    "sha256": "b868f959d3b486102face53b85cd3f31ab68ff139fb3345d3222194b066facc2",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_compiler": {
    "path": "GraphCompiler/lib/GraphCompiler.cpp",
    "lines": 728,
    "sha256": "1faafd01fd4dbe42b00ae48a6ccb7df85f93162890f2d6d97272bdf347693ee8",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_mo_map": {
    "path": "GraphCompiler/lib/Conversion/MOToMAP/MOToMAP.cpp",
    "lines": 800,
    "sha256": "600a4d99e45a854a92d4da99455bae4daaffae87a36ff621918d53aa5f892034",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_jit": {
    "path": "GraphCompiler/lib/MOGGDialect/Transforms/JitCompileKernels.cpp",
    "lines": 614,
    "sha256": "75e1657342c97f93c9f385d907bed0dbf316afa6a0a35ab09cb94c63b7b6b7eb",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_mef": {
    "path": "GraphCompiler/lib/MEFModel/MEFModel.cpp",
    "lines": 917,
    "sha256": "d66e6b2e8ec680b71562eabd52491de7dcc8a5de5530b4dd2c4128744bc49f92",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_device_context": {
    "path": "MLRT/lib/Driver/DeviceContext/DeviceContext.cpp",
    "lines": 2313,
    "sha256": "3897f2fcff34c6ae716389f04a783bdefe67b639b189bbeaf6b7ccf43853f147",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "batch_mm": {
    "path": "max/python/max/pipelines/architectures/minimax_m2/batch_processor.py",
    "lines": 60,
    "sha256": "ab6e958b0d4d3240241ca3255efaf36edeab315519be7dff5a9d56280225e216",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "llama_model": {
    "path": "max/python/max/pipelines/architectures/llama3/model.py",
    "lines": 389,
    "sha256": "0714e4a71b348c2239ee31885ecd85c7df48af15705627f41e8a20402346f867",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_execution": {
    "path": "max/lib/max_license/API/c/ModelExecution.cpp",
    "lines": 216,
    "sha256": "08d86cfd546619ce9fb2ded596cf97cc48ddf70598dc5981e1120e668a0021ba",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_pipeline": {
    "path": "max/python/max/pipelines/lib/pipeline_variants/text_generation.py",
    "lines": 801,
    "sha256": "8a2256eb53f5f8bd29c862a3cfa14d827de163caf80c068681f0cee25ffc6d89",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "gather_adapter": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo",
    "lines": 2666,
    "sha256": "54e31ffaebfd60b47358a3b08554458756658566902768703582334626b76c38",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "allreduce_gpu": {
    "path": "max/kernels/src/comm/allreduce.mojo",
    "lines": 2006,
    "sha256": "511d99b6479948ca22f50f20da7e3a17fff730ed94cfeff6db8aac7d34f6ea1a",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "rms_adapter": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/reductions.mojo",
    "lines": 2163,
    "sha256": "01068ad28aa0f0a9135d6bb6a15ed51975ec6b53b61e772c159b579f6b3e414b",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "rms_body": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/rowwise_normalization.mojo",
    "lines": 1357,
    "sha256": "657b985366ca771897ca7e417bf59202f7da87d853227c2500dec5685d191ae8",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "rowwise_gpu": {
    "path": "max/kernels/src/algorithm/gpu/rowwise.mojo",
    "lines": 2093,
    "sha256": "c75dd3c850aa32439c96ac6eeeca5e03882709ceb162bddd12c7ac3a25ec7d2d",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_builtin_attention": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/attention.mojo",
    "lines": 5541,
    "sha256": "ea43aa9ce886674e76d62a4cc9b51b7d14e409b2a53ead898051b82086b12383",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "norm_cache": {
    "path": "max/kernels/src/nn/kv_cache.mojo",
    "lines": 3349,
    "sha256": "118d7895d129d7b425c236367f9b890eed83d4221b978a6d377212ba4d894c10",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_mha": {
    "path": "max/kernels/src/nn/attention/gpu/mha.mojo",
    "lines": 6737,
    "sha256": "279cc004263d1f16749eab6bd8785330e94d989359bda21206e42f5a2fbd484e",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "sm100_attention": {
    "path": "max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo",
    "lines": 1649,
    "sha256": "c22a94a56e1d7f811f874abd4de1f73e9afa7d9e9cd70c705272756ba6a048cb",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "attn_load": {
    "path": "max/kernels/src/nn/attention/gpu/nvidia/sm100/load_warp.mojo",
    "lines": 1612,
    "sha256": "6fc8ff5807dcb4fc910cc1f407df4bb86e8fb35617f172d3989708a5641c40cd",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "attn_mma": {
    "path": "max/kernels/src/nn/attention/gpu/nvidia/sm100/mma_warp.mojo",
    "lines": 2243,
    "sha256": "01a1b724c1b87346f5da934feccc493d6b260662dc3e3d7cc822e8b24d54f86c",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "attn_softmax": {
    "path": "max/kernels/src/nn/attention/gpu/nvidia/sm100/softmax_warp.mojo",
    "lines": 5281,
    "sha256": "26826aab7bf20275c64ef61ae4747292385bc46d1b988a10a41329b663f6925a",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "attn_correct": {
    "path": "max/kernels/src/nn/attention/gpu/nvidia/sm100/correction_warp.mojo",
    "lines": 347,
    "sha256": "6cb642ac34168f42c48eafb679be7cc4faca423d5c57d25fd6ffd0fc1cd9423b",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "router_adapter": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/kernels.mojo",
    "lines": 6015,
    "sha256": "168762fdffb273db6ff52efc11f79a52acd9150170c29b59d0b6ee32ef107634",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "scheduler": {
    "path": "max/kernels/src/linalg/grouped_matmul_tile_scheduler.mojo",
    "lines": 330,
    "sha256": "7547293a3de5408c8f9c8e82ef805ee53e507677ca8f6eb55865b7af1fae25c2",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "gpu_memory": {
    "path": "max/mojo/max/gpu/memory/memory.mojo",
    "lines": 3604,
    "sha256": "0d23f7b8c6a7fad3fb6282e54c688b070cc747fac6d97977b9549ef6d6de69b8",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_sampler": {
    "path": "max/python/max/pipelines/sampling/sampling.py",
    "lines": 1098,
    "sha256": "7f5351486ffce2ab48c7f2f0d917723a1c45fe8bb0ec45671e3043124c723811",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_kernel_detokenizer": {
    "path": "max/python/max/serve/pipelines/incremental_detokenizer.py",
    "lines": 448,
    "sha256": "241fbda407e2184951dbced11f4817a41d06e558283fc1699d08fefaeb526b0c",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "device_mojo": {
    "path": "max/mojo/max/gpu/host/_legacy/device_context.mojo",
    "lines": 7377,
    "sha256": "2712191901559d3629d1538bbd76062b3673c73aede387b97e15485b654af674",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "l_kv_types": {
    "path": "max/kernels/src/kv_cache/types.mojo",
    "lines": 4602,
    "sha256": "5f66011397ff6503ca38ceb742c0c9551c7ef83acc8f758257c44f98b7e6cb15",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "ep_ops": {
    "path": "max/python/max/nn/comm/ep/ep_kernels.py",
    "lines": 1752,
    "sha256": "f78ec4afb141679140e9d51a6e98e70a2ff5bf6833d18f2a7f5861ad01bfae04",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "sm100_config": {
    "path": "max/kernels/src/linalg/matmul/gpu/sm100_structured/structured_kernels/config.mojo",
    "lines": 1822,
    "sha256": "b6377318080c0600856ce0334e25abda46a20eeca1fda888cc0df715c1346728",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "sm100": {
    "path": "max/kernels/src/linalg/matmul/gpu/sm100/matmul.mojo",
    "lines": 395,
    "sha256": "d9197d021c639cfc555c33ab48ae8f47fc91372be9dd4b822c10e98f2e03a30e",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "gpu_sync": {
    "path": "max/mojo/max/gpu/sync/sync.mojo",
    "lines": 902,
    "sha256": "3876f6286d2616cc070c18bafe7aa650238f3f7e18cada38c28b56e4d58143a7",
    "revision": "6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7"
  },
  "elementwise_host": {
    "path": "max/mojo/max/algorithm/functional.mojo",
    "lines": 486,
    "sha256": "8dc1eef96964774488926da356bd9180f20c4c41db08b50b9238d874d074218b",
    "revision": "c93b1bf29a639c06a9e547dd6fe41c22575b29a2"
  },
  "cuda_targets": {
    "path": "max/mojo/max/_plugin/cuda/targets.mojo",
    "lines": 957,
    "sha256": "068cc0363adade340cacdb3252e574f737e362de0a325b623948485a3941bb3f",
    "revision": "c93b1bf29a639c06a9e547dd6fe41c22575b29a2"
  },
  "simd_info": {
    "path": "Mojo/stdlib/std/sys/info.mojo",
    "lines": 1872,
    "sha256": "d007e3f21db040b4c83db15fd85838db11b9b4006953202fe2dfeb847a00b3ca",
    "revision": "c93b1bf29a639c06a9e547dd6fe41c22575b29a2"
  },
  "grid_controls": {
    "path": "max/mojo/max/gpu/primitives/grid_controls.mojo",
    "lines": 243,
    "sha256": "a5d510d57ac7ac4f1de6516f9340f5754ec30da3e9812ccf051f42c9a04c56ea",
    "revision": "c93b1bf29a639c06a9e547dd6fe41c22575b29a2"
  },
  "broadcast_graph": {
    "path": "max/python/max/graph/ops/broadcast.py",
    "lines": 105,
    "sha256": "72a014b10a74234db5538753ece926f60952349c846d85792b19e2796f824be8",
    "revision": "e81c42994d9c5aae63e53c81756bc6ed4e61b08a"
  },
  "l_graph_gather": {
    "path": "max/python/max/graph/ops/gather.py",
    "lines": 196,
    "sha256": "9e9eba6e75f4cf9b48f1f23db4893a50df4e16e832b28e50e2062ab1d8b6ec56",
    "revision": "e81c42994d9c5aae63e53c81756bc6ed4e61b08a"
  },
  "allreduce_layer": {
    "path": "max/python/max/nn/comm/allreduce.py",
    "lines": 349,
    "sha256": "db0009993cd58a6a3ba6cf5eeab4a12df7955646e581643978a813563a307b32",
    "revision": "e81c42994d9c5aae63e53c81756bc6ed4e61b08a"
  },
  "l_gather_tensor_access": {
    "path": "max/kernels/src/graph_compiler/extensibility/managed_tensor_slice.mojo",
    "lines": 2775,
    "sha256": "1deced8b89befece6d1db2349be4155d890032582aed0cbb61e0fc5464e006d0",
    "revision": "0677de46f640ca99e5e3c9c28cd31c18270b9a56"
  },
  "mojo_closures": {
    "path": "Mojo/docs/site/manual/functions/closures.mdx",
    "lines": 463,
    "sha256": "b0b2122f1f8798c9bfe66fc5f962c62a25bcc4c0b0fa4e262fecdbd700af336a",
    "revision": "d4eb363c7bc282ea7f80d11999e8e2a482d6c130"
  },
  "gather_rmo_types": {
    "path": "GraphCompiler/lib/RMODialect/RMOMOAnalogueOps.cpp",
    "lines": 1221,
    "sha256": "ce12c076a0e80bb08999ad1464508b74397d3d0a691ee431fadf327199288631",
    "revision": "ab6621d499040a55dd7fba021f639c690c8ac145"
  },
  "l_gather_epilogue_kind": {
    "path": "GraphCompiler/lib/MAPDialect/Dialect/MAPOpsLowerableToMOGG.cpp",
    "lines": 1043,
    "sha256": "80413ce3616955003fe18ddeddb50272c70b77dbb6409427091b9f819874201e",
    "revision": "ab6621d499040a55dd7fba021f639c690c8ac145"
  },
  "l_gather_mogg_ops": {
    "path": "GraphCompiler/lib/MOGGDialect/MOGGOps.cpp",
    "lines": 6123,
    "sha256": "7cea83de9bba9aa3ce2bab8e5ddfe3162c11ea986853b8248a37ce97e82bfc83",
    "revision": "ab6621d499040a55dd7fba021f639c690c8ac145"
  },
  "l_gather_lowering_state": {
    "path": "GraphCompiler/lib/Interfaces/LoweringState.cpp",
    "lines": 918,
    "sha256": "688cf957db2a02d1820d6f195c9812f2615e4013943efab494b973cf34326d9b",
    "revision": "ab6621d499040a55dd7fba021f639c690c8ac145"
  },
  "compiler_passes": {
    "path": "GraphCompiler/docs/Passes.md",
    "lines": 1891,
    "sha256": "71298bbc442d83849b9306dbcb0e489f482dfc576ff0b259407deed30db992a2",
    "revision": "ab6621d499040a55dd7fba021f639c690c8ac145"
  },
  "mgp_primitives": {
    "path": "max/kernels/src/graph_compiler/builtin_primitives/primitives.mojo",
    "lines": 3004,
    "sha256": "49ee77cabae3a87504ca4a061f4015ba7a81dc23e09be48833a923460bdc72d6",
    "revision": "ab6621d499040a55dd7fba021f639c690c8ac145"
  },
  "l_transformer": {
    "path": "max/python/max/nn/transformer/transformer.py",
    "lines": 672,
    "sha256": "58afb630572baa5b73cbd3900818ca59c59eecfd66cc42725f11f4f4bcd534fb",
    "revision": "c8490ef773c4306fe2a94f4e54eb44b40215520a"
  },
  "l_rms_numerics": {
    "path": "Mojo/stdlib/std/utils/numerics.mojo",
    "lines": 1033,
    "sha256": "463caac0f3caba3f2441b33c6a5e15ba2bc3daaf9cf134a9af5ebb09ac17c07f",
    "revision": "c8490ef773c4306fe2a94f4e54eb44b40215520a"
  },
  "l_q_mo_ops": {
    "path": "GraphCompiler/include/GraphCompiler/MODialect/MOOps.td",
    "lines": 5596,
    "sha256": "0cf3f8400e5dace9def88de0c46e45cd40a0f57dd4d677d80ce9faa18be27ed1",
    "revision": "c8490ef773c4306fe2a94f4e54eb44b40215520a"
  },
  "rowwise": {
    "path": "max/kernels/src/algorithm/rowwise.mojo",
    "lines": 1826,
    "sha256": "48bba439f13e14139dc00d325114a3af4a6db154ff5b890f01c7bc5f86a0c1e7",
    "revision": "c8490ef773c4306fe2a94f4e54eb44b40215520a"
  },
  "rms_monoids": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/monoids.mojo",
    "lines": 1482,
    "sha256": "2cc6550576333487dd1926e86311cf3525b5f44b22c6ea8ce9d752383fada079",
    "revision": "c8490ef773c4306fe2a94f4e54eb44b40215520a"
  },
  "rms_block_sum": {
    "path": "max/mojo/max/gpu/primitives/block.mojo",
    "lines": 819,
    "sha256": "303b46b1ab87ff6dc3e3bfa09a452e3248934bf238bcb281698451e208a47a79",
    "revision": "c8490ef773c4306fe2a94f4e54eb44b40215520a"
  },
  "rms_warp_sum": {
    "path": "max/mojo/max/gpu/primitives/warp.mojo",
    "lines": 1231,
    "sha256": "9499964efd44f0183263274c2c76533efac31262237b00ad08a2fd07ce9810fd",
    "revision": "c8490ef773c4306fe2a94f4e54eb44b40215520a"
  },
  "l_rms_fusion": {
    "path": "GraphCompiler/lib/MODialect/Patterns/Fusion.cpp",
    "lines": 5085,
    "sha256": "ff56cfb2af8ca8dcaaadd7ee912e0b3bfa2a96ba885d6b39377c3b313aaa4f1e",
    "revision": "c8490ef773c4306fe2a94f4e54eb44b40215520a"
  },
  "l_heads_cast": {
    "path": "max/kernels/src/internal_utils/fp8_utils.mojo",
    "lines": 185,
    "sha256": "75d5de7a13751f31a3d15c59edc0abbdac9736948310528d661cd28021c343d4",
    "revision": "f307894a6012bfb17a781b7a13390cf70ee75260"
  },
  "quant_config": {
    "path": "max/python/max/nn/quant_config.py",
    "lines": 780,
    "sha256": "aa4269807656f18da3ea2dcba32885a93d779882b3dee96f865409583b82de79",
    "revision": "f307894a6012bfb17a781b7a13390cf70ee75260"
  },
  "quant_graph_custom": {
    "path": "max/python/max/graph/ops/custom.py",
    "lines": 211,
    "sha256": "fe92b0f35a5b839fe6807be4e9982cc191a59b667af6700cca795c2817f0ca7c",
    "revision": "f307894a6012bfb17a781b7a13390cf70ee75260"
  },
  "quant_adapter": {
    "path": "max/kernels/src/graph_compiler/builtin_kernels/quantization.mojo",
    "lines": 1840,
    "sha256": "a8b0fbfc63ab6dcded44a7c0de3d347c9f81cc5a88655b5b3cf3ea8bc95bcd48",
    "revision": "f307894a6012bfb17a781b7a13390cf70ee75260"
  },
  "l_mgp_buffer_builder": {
    "path": "GraphCompiler/lib/MGPDialect/Dialect/BufferBuilder.cpp",
    "lines": 415,
    "sha256": "6deaa0829eaf92bdf657f030f1d7dce4988f22ca752d636d3a7766c0b9d4fc7c",
    "revision": "7adaded6b46d1e401c5995770615c7415c62edbb"
  },
  "mgp_buffer_reuse": {
    "path": "GraphCompiler/lib/MGPDialect/Transforms/SimpleBufferReusePass.cpp",
    "lines": 196,
    "sha256": "84435460b2b3bdc506e10cdf140310d61270d66e8366e6106455a9d7ba0ad167",
    "revision": "7adaded6b46d1e401c5995770615c7415c62edbb"
  },
  "mgp_buffer_lifetime": {
    "path": "GraphCompiler/lib/MGPDialect/Dialect/MGPBufferLifetimeAnalysis.cpp",
    "lines": 516,
    "sha256": "d29d8ac1a258723eb019572a4f6b549be13a71d5f4bbfcde61f4e42329b7a4f2",
    "revision": "7adaded6b46d1e401c5995770615c7415c62edbb"
  },
  "l_memory": {
    "path": "GraphCompiler/lib/MGPDialect/Transforms/DynamicMemoryPlanningPass.cpp",
    "lines": 234,
    "sha256": "c4d46d5b33a78399f415c3b626dace37d5ca45b394cf3e64fb630fdd6ae9e86b",
    "revision": "7adaded6b46d1e401c5995770615c7415c62edbb"
  },
  "rowwise_types": {
    "path": "max/kernels/src/algorithm/rowwise_types.mojo",
    "lines": 553,
    "sha256": "f45c5c29cbc7b1cfe6f59d8363ba9f9b440809b3c14686bf980c8699aeba2251",
    "revision": "665f4e7dd7fd4f0541fc43cb197e98a950c0bfa5"
  }
};
