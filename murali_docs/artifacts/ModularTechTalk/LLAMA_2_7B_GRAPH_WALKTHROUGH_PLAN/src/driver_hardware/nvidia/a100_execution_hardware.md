<div id="a100-sm-thread-counts" class="q-visual" aria-labelledby="a100-sm-thread-title">
<h4 id="a100-sm-thread-title">A100 at a glance · how many SMs and threads?</h4>
<p><strong>A full NVIDIA A100 has 108 physical SMs and supports up to 2,048 resident threads per SM.</strong> These counts assume the full GPU, without a MIG partition.</p>
<table>
<thead><tr><th scope="col">What you are counting</th><th scope="col">Number</th></tr></thead>
<tbody>
<tr><th scope="row">Physical SMs</th><td><strong>108</strong> Streaming Multiprocessors.</td></tr>
<tr><th scope="row">Maximum resident threads per SM</th><td><strong>2,048</strong> = 64 warps × 32 threads.</td></tr>
<tr><th scope="row">Theoretical maximum resident threads across the GPU</th><td><strong>221,184</strong> = 108 SMs × 2,048 threads/SM.</td></tr>
</tbody>
</table>
<p><strong>Resident threads have execution state allocated on an SM.</strong> They can be executing or waiting. The physical execution units serve those threads over time; the residency count does not mean 221,184 instructions execute simultaneously.</p>
<p>Your kernel's register and shared-memory requirements, together with its block size, can reduce the number of threads resident at once. A launch can contain more threads than fit at once; pending blocks run as resources become available.</p>
<p class="q-visual-caption">SOURCE · <a href="https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html">NVIDIA A100: SM count and GPU execution model</a> · <a href="https://docs.nvidia.com/cuda/ampere-tuning-guide/#occupancy">Ampere occupancy limits</a>. The GPU-wide count is calculated from the architectural limits; it is not measured occupancy.</p>
<p><a href="#q-execution-primer">Read the grid → thread hierarchy →</a> · <a href="#q-scheduler-explorer">See how resident warps are scheduled →</a></p>
</div>

**SOURCE · illustrative QKV configuration.** The examples use 512 tokens, BF16 inputs/output, FP32 accumulation, block tile 128×128, K chunk 32, warp tile 64×64, four pipeline stages, one warp K partition, no split-K and direct output stores. Return to [04a.00 · Q projection math](../../llama_2_7b/kernels/q_projection_algo_py_mojo.html#q-math-overview) for the connected calculation.

<div id="q-execution-primer" class="q-visual" aria-labelledby="q-execution-primer-title">
<h4 id="q-execution-primer-title">Grid, block, warp, thread and SM · work versus hardware</h4>
<p><strong>A kernel is a GPU function. One ordinary kernel launch creates one grid of work.</strong> The GPU schedules that grid's blocks onto its physical SMs. Launching more work reuses the same hardware.</p>
<p class="q-scroll-hint q-visual-caption">Scroll tables and the diagram sideways to see all columns.</p>
<table>
<thead><tr><th scope="col">Term</th><th scope="col">Meaning</th><th scope="col">This walkthrough</th></tr></thead>
<tbody>
<tr><th scope="row">Grid · logical</th><td>All blocks belonging to one kernel launch; its dimensions count blocks.</td><td>(96,4,1) = 384 blocks.</td></tr>
<tr><th scope="row">Block · logical</th><td>A group of threads scheduled together on one SM, with block-local shared memory and barriers.</td><td>(128,1,1) = 128 threads; computes a 128×128 output tile.</td></tr>
<tr><th scope="row">Warp · execution group</th><td>Threads from one block grouped for instruction execution. NVIDIA fixes the group width at 32; the kernel's block size determines how many groups it needs.</td><td>128/32 = 4 warps per block.</td></tr>
<tr><th scope="row">Thread · logical</th><td>One instance of the kernel program, with its own indices and values. It occupies a lane within a warp.</td><td>Thread 77 belongs to warp 2, lane 13; handles fragments of several outputs.</td></tr>
<tr><th scope="row">SM · physical</th><td>Streaming Multiprocessor: a processor containing schedulers, registers, shared memory and arithmetic units.</td><td>A full A100 has 108 SMs; each runs resident blocks.</td></tr>
</tbody>
</table>
<p><strong>Logical counts:</strong> 1 grid, 384 blocks, 4 warps/block, 128 threads/block and 49,152 threads across this launch. <strong>Physical resources:</strong> 108 SMs and their register files, memories, schedulers and execution units. <strong>Hardware rules:</strong> 32 threads/warp and the capacity limits below. A 128×128 tile describes data, while 128 threads describes workers.</p>
<h4>One grid can use many SMs; one SM can serve multiple grids</h4>
<pre tabindex="0" aria-label="Schematic assignment of blocks from two independent grids to SMs"><code>LOGICAL WORK                         PHYSICAL GPU
Launch A → Grid A: A0, A1, A2, ... ─┐
                                  ├─ scheduler ─┬─ SM 0: [A0] [A1]
Launch B → Grid B: B0, B1, B2, ... ─┘             ├─ SM 1: [A2] [B0]
                                                └─ other SMs

Work hierarchy: grid → blocks → warps → threads
Placement: all threads of one block execute on one SM
Completed block releases resources → another block can start</code></pre>
<p class="q-visual-caption">SOURCE · Schematic placement when independent launches can overlap and resources fit. A0/B0 label example blocks; order and placement vary. Grid A can compute Q/K/V together. Grid B represents another independent kernel, if present.</p>
<p><strong>Grids per SM:</strong> there is no fixed “N grids inside one SM” arrangement. An SM hosts <em>blocks</em>, potentially drawn from several grids. Dependencies can require launches to run in sequence. CUDA lists up to <strong>128 resident grids per device</strong> for SM80; this is a GPU-wide ceiling, not a per-SM allocation or a guarantee of overlap.</p>
<h4>Blocks per grid · how much work was launched</h4>
<p>Multiply the grid dimensions: <strong>96 × 4 × 1 = 384 blocks here</strong>. The chosen dimensions depend on output coverage. For an ordinary A100 launch, grid x can be at most <strong>2³¹−1</strong> blocks; y and z can each be at most <strong>65,535</strong>. A 1D grid therefore supports up to 2,147,483,647 blocks. These are launch limits; blocks become resident as resources free up.</p>
<h4>Blocks per SM · how much work can be resident at once</h4>
<p><strong>Resident</strong> means the block has resources allocated on an SM, whether its warps are ready to execute or waiting. A100's architectural ceiling is <strong>32 resident blocks per SM</strong>. The kernel's resource usage can lower it. An SM can process many more blocks over time.</p>
<table>
<thead><tr><th scope="col">A100 / SM80 limit</th><th scope="col">Scope</th><th scope="col">Effect for this kernel</th></tr></thead>
<tbody>
<tr><th scope="row">1,024 threads</th><td>Maximum in one block</td><td>Our chosen block contains 128 threads.</td></tr>
<tr><th scope="row">32 resident blocks</th><td>One SM, across its resident work</td><td>At most 32 before checking other resources.</td></tr>
<tr><th scope="row">2,048 resident threads</th><td>One SM</td><td>floor(2048/128) = 16 such blocks.</td></tr>
<tr><th scope="row">64 resident warps</th><td>One SM</td><td>floor(64/4) = 16 such blocks.</td></tr>
<tr><th scope="row">Up to 164 KiB shared memory</th><td>One SM; configured capacity matters</td><td>64 KiB/block → floor(164/64) = 2 at most.</td></tr>
<tr><th scope="row">65,536 32-bit registers</th><td>One SM</td><td>Actual allocated registers per block impose another limit.</td></tr>
</tbody>
</table>
<div class="q-residency-bound">
<strong>This configuration: at most two resident blocks per SM</strong>
<p class="q-equation">resident blocks ≤ min(32, 16, 16, 2, register limit) ≤ 2</p>
<p>Two such blocks would contain <strong>8 resident warps and 256 resident threads</strong>. The remaining grid blocks start as resources become available. This is a source-derived upper bound: shared-memory configuration, allocation overhead, compiler register use and other resident work determine the actual count.</p>
</div>
<p><strong>Resident warps and warp schedulers count different things.</strong> A100 can retain up to 64 warps on an SM and has four schedulers that issue instructions from ready warps. Being resident does not mean all those warps issue an instruction in the same cycle.</p>
<p class="q-visual-caption">SOURCE · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#thread-hierarchy">Thread hierarchy</a> · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#concurrent-kernel-execution">Concurrent launches</a> · <a href="https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#features-and-technical-specifications">SM80 limits</a> · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/ampere-tuning-guide/index.html#occupancy">Ampere residency limits</a> · [[config-shared|kernel shared-memory calculation]]</p>
<p><a href="#q-hardware-map">See the A100 SM resource diagram →</a> · <a href="../../llama_2_7b/kernels/q_projection_algo_py_mojo.html#q-tile-launch">Read this launch's tile, warp and thread calculation →</a></p>
</div>

<div id="q-hardware-map" class="q-visual" aria-labelledby="q-hardware-title">
<h4 id="q-hardware-title">Hardware example · NVIDIA A100 · Ampere / SM80</h4>
<p><strong>Use one full A100 with 108 SMs</strong> as the hardware context for this walkthrough. A100 supports the BF16 Tensor Core math and asynchronous input copies used by this generic kernel.</p>
<p class="q-visual-caption">SOURCE · Selected teaching configuration: the tile sizes below come from MatmulConfig defaults. Actual MAX dispatch can choose other configurations. No A100 execution was measured here. The 108-SM diagram assumes the full GPU, with no MIG partition.</p>
<p><a href="#q-physical-inventory">Physical parts and counts →</a> · <a href="#q-scheduler-explorer">How the two levels of scheduling work →</a></p>
<div class="q-launch-levels">
<div><strong>1 grid</strong><b>(96, 4, 1)</b><span>384 blocks for this launch</span></div>
<div><strong>Each block</strong><b>(128, 1, 1) threads</b><span>4 warps = 128 threads</span></div>
<div><strong>Each warp</strong><b>32 threads</b><span>Lane IDs 0–31</span></div>
<div><strong>Each thread</strong><b>One execution lane</b><span>Its own registers and accumulator fragments</span></div>
</div>
<p class="q-hardware-arrow">↓ GPU scheduling assigns whole blocks to available SMs ↓</p>
<div class="q-gpu-package">
<strong>A100 GPU · 108 physical Streaming Multiprocessors (SMs)</strong>
<div class="q-sm-strip"><span>SM 0</span><span>SM 1</span><span>…</span><span>SM 107</span></div>
<div class="q-sm-detail">
<strong>Zoom into one SM · schematic placement</strong>
<p>An SM is a physical processor that runs resident blocks using the resources below.</p>
<div class="q-sm-resources">
<div><strong>Registers · 256 KiB per SM</strong><p>65,536 slots × 32 bits hold thread-local values: addresses, operands and partial sums. Here each thread logically holds 128 FP32 accumulator values; compiler allocation also needs other registers.</p></div>
<div><strong>Shared memory · up to 164 KiB per SM</strong><p>Threads in a block exchange and reuse data here. This configuration uses 4 × 16 KiB = 64 KiB per block for staged A/B chunks. Waits and barriers make chunks ready before use or reuse.</p></div>
<div><strong>4 warp schedulers per SM</strong><p>Each selects a ready warp from its assigned warps and issues its next instruction. A warp waiting for data lets another ready warp progress. These schedulers serve warps from resident blocks over time.</p></div>
<div><strong>Arithmetic units per SM</strong><p>4 Tensor Cores execute matrix multiply-accumulate; BF16 products update FP32 sums here. 64 FP32 CUDA cores handle scalar float math; 64 INT32 units handle integer math such as indices. Load/store units move data.</p></div>
</div>
<p class="q-hardware-arrow">Global A/B → shared chunks → register operands → Tensor Core MMA → FP32 sums → BF16 shared tile → global C</p>
<div class="q-resident-block">
<strong>One resident block · all 128 threads run on this SM</strong>
<div class="q-hardware-warps"><span><strong>Warp 0</strong><br>threads 0–31</span><span><strong>Warp 1</strong><br>threads 32–63</span><span><strong>Warp 2</strong><br>threads 64–95</span><span><strong>Warp 3</strong><br>threads 96–127</span></div>
<p>Thread 77 → warp 2, lane 13: 77 = 2×32 + 13.</p>
</div>
<p class="q-visual-caption">An SM can host multiple blocks when registers, shared memory and thread limits permit. All four warps of one block stay together on one SM. Block-to-SM assignment and execution order are decided at runtime.</p>
<p class="q-visual-caption">Four warps per block is this kernel's choice; four schedulers per SM is A100 hardware shared by resident warps.</p>
</div>
</div>
<p><strong>Whole launch:</strong> 384 blocks × 4 warps = 1,536 warps; × 32 = <strong>49,152 logical threads</strong>. These are totals across the launch. The hardware reuses its execution resources as work progresses; a thread is not a dedicated CUDA core.</p>
<p><strong>Keep the units clear:</strong> 128×128 is a block's <em>output tile</em> (16,384 values). (128,1,1) is its <em>thread layout</em> (128 threads). Likewise, a warp's 64×64 tile is computed cooperatively by 32 threads.</p>
<p>The output shape and tile sizes determine the grid; SMs supply execution resources. <a href="../../llama_2_7b/kernels/q_projection_algo_py_mojo.html#q-tile-launch">Read the grid, warp and thread calculation →</a></p>
</div>

SOURCE · [[config|selected tile configuration]] · [[config-grid|grid and block dimensions]] · [NVIDIA A100 hardware](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) · [Ampere features](https://docs.nvidia.com/cuda/archive/12.1.0/ampere-tuning-guide/index.html) · [SMs, blocks and warps](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)

<div id="q-physical-inventory" class="q-visual" aria-labelledby="q-physical-title">
<h4 id="q-physical-title">What physically exists inside this A100?</h4>
<p><strong>Hardware context: a full A100, Ampere / SM80, with 108 enabled SMs.</strong> Use the 40 GB model for the memory diagram. The 80 GB model has more HBM capacity; a MIG partition exposes a subset of GPU resources. The GA100 die design has 128 SMs, while the A100 product enables 108.</p>
<p class="q-scroll-hint q-visual-caption">Scroll the table sideways to compare per-SM and whole-GPU counts.</p>
<table>
<thead><tr><th scope="col">Physical resource</th><th scope="col">One SM</th><th scope="col">Full A100 · 108 SMs</th><th scope="col">Purpose</th></tr></thead>
<tbody>
<tr><th scope="row">SM processors</th><td>1</td><td>108 enabled</td><td>Execute the resident blocks.</td></tr>
<tr><th scope="row">Processing partitions</th><td>4</td><td>432</td><td>Each has its own scheduler, register-file partition and execution units.</td></tr>
<tr><th scope="row">Warp schedulers / dispatch units</th><td>4 / 4</td><td>432 / 432</td><td>Select eligible warp instructions and send them to execution pipelines.</td></tr>
<tr><th scope="row">32-bit register slots</th><td>65,536 = 256 KiB</td><td>7,077,888 = 27 MiB, distributed</td><td>Hold thread values and accumulators.</td></tr>
<tr><th scope="row">FP32 CUDA cores</th><td>64</td><td>6,912</td><td>Scalar floating-point arithmetic, including fused multiply-add.</td></tr>
<tr><th scope="row">INT32 units</th><td>64</td><td>6,912</td><td>Integer arithmetic, including index calculations.</td></tr>
<tr><th scope="row">FP64 units</th><td>32</td><td>3,456</td><td>Double-precision arithmetic.</td></tr>
<tr><th scope="row">Tensor Cores</th><td>4</td><td>432</td><td>Matrix multiply-accumulate; this example uses BF16 inputs and FP32 sums.</td></tr>
<tr><th scope="row">Load/store units</th><td>32</td><td>3,456</td><td>Execute memory instructions.</td></tr>
<tr><th scope="row">Combined L1 data / shared-memory storage</th><td>192 KiB</td><td>108 local pools = 20.25 MiB</td><td>Physical on-chip storage partitioned between cache and shared memory.</td></tr>
<tr><th scope="row">Shared-memory capacity within that pool</th><td>Up to 164 KiB</td><td>108 separate allocations of capacity; no common shared-memory pool</td><td>Per-block scratch space. Capacity depends on the configured carveout.</td></tr>
<tr><th scope="row">L2 cache</th><td>Access to GPU-wide cache</td><td>40 MB</td><td>Cache global-memory traffic across SMs.</td></tr>
<tr><th scope="row">HBM device memory</th><td>Access through the memory system</td><td>40 GB in this selected model</td><td>Store weights, inputs, output tensors and other long-lived buffers.</td></tr>
</tbody>
</table>
<p class="q-visual-caption">SOURCE · Counts from NVIDIA's <a href="https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf">A100 whitepaper, Table 2 and SM diagram</a> and <a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">Ampere architecture description</a>. Whole-GPU arithmetic multiplies per-SM counts by 108. KiB = 1024 bytes; MB/GB retain NVIDIA's product labels.</p>
<pre tabindex="0" aria-label="Physical memory and execution units of an A100 SM"><code>A100 GPU + HBM package
├─ HBM: 40 GB device memory ← weights / A / C buffers
├─ Memory controllers and on-chip interconnect
├─ L2 cache: 40 MB
└─ 108 enabled SMs
   └─ one SM
      ├─ Instruction cache: stores the kernel instructions
      ├─ 192 KiB combined L1 data / shared-memory storage
      │  └─ up to 164 KiB configured for block shared memory
      └─ 4 processing partitions; EACH contains:
         ├─ 1 warp scheduler → 1 dispatch unit
         ├─ 16,384 × 32-bit register slots = 64 KiB
         ├─ 16 FP32 + 16 INT32 + 8 FP64 arithmetic units
         ├─ 1 Tensor Core + 8 load/store units
         └─ instruction cache and special-function hardware</code></pre>
<p>Special-function hardware handles operations such as approximate reciprocal and transcendental functions. Instruction caches hold code; L1/L2 caches hold data. Copy engines, PCIe/NVLink interfaces and memory controllers move data around the GPU and between devices. The table focuses on the resources used to explain this GEMM.</p>
<h4>How many “physical threads”?</h4>
<p><strong>A thread is a program instance with hardware-backed execution state.</strong> A100 can retain up to <strong>2,048 resident threads = 64 warps per SM</strong>. Across 108 SMs, the theoretical capacity is <strong>221,184 resident thread contexts</strong>, subject to each kernel's resource needs. Arithmetic pipelines serve those contexts over time.</p>
<div class="q-residency-bound">
<strong>Three different counts in this example</strong>
<p>6,912 FP32 cores: physical scalar arithmetic units.<br>221,184 thread contexts: GPU-wide architectural residency ceiling.<br>49,152 threads: logical work launched by this QKV kernel.</p>
<p>The <a href="#q-execution-primer">64 KiB/block bound</a> permits at most two of these blocks on one SM: 256 resident threads. If every SM achieved that bound, at most 27,648 threads from this grid would be resident together. Register use and other limits can reduce that number.</p>
</div>
<p>Thread 77's register values stay in its assigned register storage while its warp waits. The next instruction may use an integer unit, a load/store pipeline or Tensor Core machinery. Hardware allocation associates a warp with an SM partition; no whole CUDA core is permanently reserved for thread 77.</p>
<p class="q-visual-caption">SOURCE · <a href="https://docs.nvidia.com/cuda/ampere-tuning-guide/#occupancy">Ampere occupancy limits</a> · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#hardware-multithreading">Thread state and hardware multithreading</a>. Counts above describe capacity and source-derived bounds, with no measured occupancy.</p>
<h4>What the registers and shared memory hold here</h4>
<pre tabindex="0" aria-label="Separate roles of global memory, shared memory and registers"><code>HBM / cached global buffers
  A[512,4096] and Wstack[12288,4096]
       │ asynchronous input copies
       ▼
SM shared memory: this block's 64 KiB allocation
  4 reusable slots × (A chunk 8 KiB + B chunk 8 KiB)
       │ wait for data, then load operand fragments
       ▼
Thread register values → Tensor Core MMA → FP32 accumulator values
       │ after all 128 K chunks
       ▼
Reuse shared storage for BF16 output staging → global C[512,12288]</code></pre>
<p>The four warps hold 128 logical FP32 accumulator values per thread: <strong>128 threads × 128 values × 4 bytes = 64 KiB</strong> of accumulator values per block. Addresses and operand fragments need additional registers. The compiled register count and any spilling determine the actual allocation. The SM's <strong>256 KiB register file</strong> and its <strong>192 KiB L1/shared pool</strong> are separate physical storage; 164 KiB shared memory is a carveout of the latter.</p>
<p class="q-visual-caption">SOURCE · [[accumulators|accumulator layout]] · [[config-shared|shared-storage calculation]] · [[store-stage|output staging]]. The teaching arithmetic counts values; compiler register allocation can differ.</p>
<h4>How many multiply-accumulate units?</h4>
<p><strong>MAC</strong> means multiply-accumulate: s ← s + a×b. Floating-point fused multiply-add (FMA) counts as two FLOPs: one multiply and one add. State the precision and unit type when comparing counts.</p>
<table>
<thead><tr><th scope="col">Path</th><th scope="col">Physical units per SM</th><th scope="col">Peak arithmetic throughput per SM</th></tr></thead>
<tbody>
<tr><th scope="row">Scalar FP32 FMA</th><td>64 FP32 cores</td><td>64 FMA/clock = 128 FLOPs/clock.</td></tr>
<tr><th scope="row">Dense BF16 Tensor Core MMA</th><td>4 Tensor Cores</td><td>4 × 256 = 1,024 FMA-equivalents/clock = 2,048 FLOPs/clock.</td></tr>
</tbody>
</table>
<p>Across 108 SMs, the Tensor Core rate is <strong>110,592 dense BF16 FMA-equivalents per clock</strong>. This is a throughput count; the physical inventory lists <strong>432 Tensor Cores</strong>. One warp's 16×8×16 matrix update contains 2,048 multiply-add contributions and takes multiple cycles. A warp collectively supplies its fragments; one thread does not own a Tensor Core. This QKV example uses dense math; sparse peak rates require a different contract.</p>
<p class="q-visual-caption">SOURCE · <a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">Tensor Core rates and BF16 support</a> · <a href="https://developer.download.nvidia.cn/video/gputechconf/gtc/2020/presentations/s21730-inside-the-nvidia-ampere-architecture.pdf">NVIDIA architects' presentation: matrix instructions and cycles</a>. Peak throughput assumes enough ready work; it is distinct from instruction latency and measured kernel speed.</p>
</div>

<div id="q-scheduler-explorer" class="q-visual" aria-labelledby="q-scheduler-title">
<h4 id="q-scheduler-title">How scheduling works · launch → block admission → warp instructions</h4>
<pre tabindex="0" aria-label="Host launch, GPU block scheduling and SM warp instruction issue"><code>Host submits a kernel grid and its dependencies
       ↓ launch becomes ready
GPU work distribution: choose blocks whose resources fit on an SM
       ↓ admit a block; reserve registers, shared memory and warp slots
SM: split its threads into warps; assign warps to processing partitions
       ↓ each partition has its own warp scheduler
Check next instruction: dependencies ready? execution pipeline available?
       ├─ eligible warp → select → dispatch instruction → execution unit
       └─ waiting warp → retain state; select other eligible work
             ↑ results / memory / required synchronization complete
       ↓ all threads of a block finish
Release block resources → admit another pending block</code></pre>
<p><strong>Block scheduling chooses placement; warp scheduling chooses the next instruction to issue.</strong> The four warp schedulers are inside each SM. Each serves its assigned resident warps; hardware dependency tracking (including scoreboards) prevents an instruction from consuming a result before it is ready. If every assigned warp is blocked, that scheduler has an idle issue opportunity.</p>
<p>An A100 partition can issue a warp instruction at up to one per clock when eligible work and the required pipeline are available. Execution can take multiple cycles. Four schedulers therefore do not imply that four entire warps finish every clock. Registers hold waiting warps' state, so selecting another resident warp needs no CPU intervention or save-to-HBM step.</p>
<p class="q-visual-caption">SOURCE · <a href="https://docs.nvidia.com/nsight-compute/ProfilingGuide/#sections-and-rules">Nsight Compute: resident, eligible and issued warps</a> · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#hardware-multithreading">Hardware scheduling</a> · <a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">A100 SM partition diagram</a>. CUDA does not guarantee a fixed block order or a round-robin warp policy.</p>
<h4>Step through one scheduler's decisions</h4>
<p>A0 and B0 represent warps from two resident blocks assigned to the same scheduler in this sketch. Other warps and the other three schedulers also run. These are illustrative events at a reading pace; the sequence is not a cycle-accurate GPU simulation.</p>
<div class="q-animation-controls" hidden>
<button type="button" data-scheduler-action="back">Previous event</button>
<button type="button" data-scheduler-action="play" aria-pressed="false">Play scheduling</button>
<button type="button" data-scheduler-action="next">Next event</button>
<button type="button" data-scheduler-action="reset">Restart scheduling</button>
<span id="q-scheduler-progress">1 / 7</span>
</div>
<div class="q-scheduler-state" hidden>
<div data-scheduler-warp="a"><strong>Warp A0</strong><span></span></div>
<div data-scheduler-warp="b"><strong>Warp B0</strong><span></span></div>
<div class="q-scheduler-issue"><strong>Scheduler / dispatch</strong><span id="q-scheduler-issued"></span></div>
</div>
<ol class="q-derivation q-scheduler-events" aria-live="polite">
<li data-a="queued" data-b="queued" data-issue="Waiting for block admission"><strong>1 · Blocks are pending.</strong><p>The launch has 384 blocks. GPU work distribution considers an SM with room for blocks A and B. Assume both fit the compiled register and shared-memory requirements.</p></li>
<li data-a="eligible" data-b="eligible" data-issue="Choose an eligible instruction"><strong>2 · Blocks become resident.</strong><p>Resources are reserved and their warps are assigned. A0 and B0 now have hardware-backed state on this partition. Other pending blocks remain available for later admission.</p></li>
<li data-a="issued" data-b="eligible" data-issue="A0 → memory pipeline"><strong>3 · Issue A0's input-memory work.</strong><p>The memory system begins fetching data. A0 can execute independent instructions, but a later instruction that requires unavailable data must wait.</p></li>
<li data-a="waiting" data-b="issued" data-issue="B0 → Tensor Core pipeline"><strong>4 · Issue ready work from B0.</strong><p>A0 reaches a data dependency. B0 has ready operand fragments, so the scheduler can issue B0's matrix instruction. A0's register state remains allocated. This hides some memory latency with useful work.</p></li>
<li data-a="issued" data-b="waiting" data-issue="A0 → Tensor Core pipeline"><strong>5 · A0 becomes eligible again.</strong><p>Its required data and synchronization are complete. The scheduler can select A0's next matrix instruction when that pipeline can accept it. Here B0 is waiting on an earlier result.</p></li>
<li data-a="waiting" data-b="waiting" data-issue="No eligible warp → idle issue opportunity"><strong>6 · Both can wait.</strong><p>If these are the only assigned warps and both depend on unfinished work, this scheduler cannot issue. Other partitions may still make progress. Increasing resident work helps only when it supplies eligible instructions.</p></li>
<li data-a="finished" data-b="resident" data-issue="Block A completes → room for a pending block"><strong>7 · Resources are reused.</strong><p>After all of block A's warps finish, its block allocation can be released. Another pending block can enter the SM. A0 finishing by itself is not enough to declare the whole block complete.</p></li>
</ol>
<p><strong>For this GEMM:</strong> staged asynchronous copies bring later K chunks while ready chunks feed MMA. Copy waits and block barriers protect shared-memory reuse. The compiler supplies instructions and resource requirements; GPU scheduling decides which eligible instructions progress.</p>
<p class="q-visual-caption">SOURCE · [[prefetch|input prefetch]] · [[mma-call|matrix instruction loop]] · <a href="https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-stall-reasons">Warp waiting reasons</a>. Animation labels are a conceptual model, with no measured scheduling trace.</p>
<p><a href="#q-physical-inventory">Back to physical resource counts ↑</a> · <a href="../../llama_2_7b/kernels/q_projection_algo_py_mojo.html#q-tile-launch">Continue with the QKV tile calculation →</a></p>
</div>
