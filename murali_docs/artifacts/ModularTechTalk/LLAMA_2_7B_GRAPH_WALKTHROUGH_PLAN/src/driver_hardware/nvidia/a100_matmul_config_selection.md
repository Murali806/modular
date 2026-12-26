<p class="q-scope"><strong>SOURCE · MAX revision 610f7111836d.</strong> Full A100, 108 SMs. BF16 QKV projection, 512 tokens. Calculations follow the source; no GPU timing or occupancy measurement.</p>
<p><strong>For this example, MAX selects a 128×128 output tile, four pipeline stages and no split-K.</strong> This gives <strong>grid (96,4,1)</strong> and <strong>block (128,1,1)</strong>. Follow the selection below.</p>

<section id="a100-config-route" class="q-visual" aria-labelledby="a100-route-title">
<h4 id="a100-route-title">1 · Follow the A100 route</h4>
<pre tabindex="0" aria-label="QKV input and output shapes"><code>X[512,4096] × Wstack.T[4096,12288] → C[512,12288]
M = 512 tokens     N = 12288 Q/K/V features     K = 4096 input features</code></pre>
<p>This route assumes <code>transpose_b=True</code>, Tensor Cores enabled, static N/K and <code>MODULE_USE_VENDOR_BLAS=False</code>. BF16 passes the dtype check. The shape passes <code>M &gt; 1</code>, <code>N % 128 == 0</code>, <code>K % 32 == 0</code> and <code>K ≥ 128</code>.</p>
<pre tabindex="0" aria-label="A100 dispatch and empty tuning table"><code>_matmul_gpu_impl(M, N, K)
├─ Try the A100 tuning table
│  ├─ This loop first tries key "16_12288_4096" for M=512
│  ├─ get_dispatch_table() returns an EMPTY dictionary in this revision
│  └─ Missing key → num_pipeline_stages=0 → leave the table lookup
└─ select_config(M, N, K, ctx)
   └─ Compare supported candidates → choose one → prepare its launch</code></pre>
<p><strong>The table is currently disabled pending retuning.</strong> A missing entry returns a marker with zero stages; the dispatcher then uses the fallback. The fallback calculates scores on the host before launch. It does not benchmark every candidate.</p>
<p class="q-visual-caption">SOURCE · [[q-generic-conditions|shape checks]] · [[a100-lookup|lookup order]] · [[a100-table|empty table and retuning note]] · [[q-generic-config|fallback call]]</p>
</section>

<section id="a100-config-candidates" class="q-visual" aria-labelledby="a100-candidates-title">
<h4 id="a100-candidates-title">2 · Start with three candidates</h4>
<p><a href="puzzle_16_manual_tiling.html">See how tile multiplication works · Puzzle 16 animation with 9 × 9 matrices →</a></p>
<p><strong>BM×BN</strong> = output values per block. <strong>BK</strong> = input-feature chunk per step. <strong>S</strong> = pipeline stages holding input chunks. The source fixes these candidates; selection picks among them.</p>
<p class="q-scroll-hint q-visual-caption">Scroll the table sideways to see all columns.</p>
<table>
<thead><tr><th scope="col">Order</th><th scope="col">BM×BN×BK</th><th scope="col">S</th><th scope="col">Shared memory / block</th><th scope="col">Output tiles</th><th scope="col">Base waves</th></tr></thead>
<tbody>
<tr><th scope="row">A · first</th><td>128×128×32</td><td>4</td><td>64 KiB</td><td>4×96 = 384</td><td>ceil(384/108) = 4</td></tr>
<tr><th scope="row">B · second</th><td>64×256×32</td><td>4</td><td>80 KiB</td><td>8×48 = 384</td><td>ceil(384/108) = 4</td></tr>
<tr><th scope="row">C · third</th><td>128×256×64</td><td>3</td><td>144 KiB</td><td>4×48 = 192</td><td>ceil(192/108) = 2</td></tr>
</tbody>
</table>
<p>For these BF16 candidates, input staging is the largest shared-memory use: <strong>S × (BM×BK + BN×BK) × 2 bytes</strong>. All three fit the A100 target record's 164 KiB per SM, so this check removes none.</p>
<p><strong>Base waves</strong> = ceil(output tiles / 108). The scoring model assumes one block per SM at a time. It uses this estimate to compare candidates.</p>
<p class="q-visual-caption">SOURCE · [[config-select|candidate list and base waves]] · [[config-shared|shared-memory calculation]] · [[a100-target|A100 target record]]. KiB = 1024 bytes.</p>
</section>

<section id="a100-config-score" class="q-visual" aria-labelledby="a100-score-title">
<h4 id="a100-score-title">3 · Try split-K, calculate scores, keep the winner</h4>
<p><strong>P</strong> = split-K partitions. With P=2, two blocks compute partial sums for each output tile, then a reduction combines them. P=1 completes the tile in one block.</p>
<pre tabindex="0" aria-label="Configuration scoring formulas"><code>tiles       = ceil(M/BM) × ceil(N/BN)
base waves  = ceil(tiles / 108)
K per part  = floor(K/P)
waves       = ceil(tiles × P / 108)
score       = BM × BN × (K per part) × waves

Keep the lower score.
On equal scores, keep fewer waves.
On equal scores AND equal waves, keep the earlier candidate.</code></pre>
<p>The source applies these rules before accepting a candidate:</p>
<ol>
<li>If base waves &gt; 3, try only P=1. Otherwise, allow P=1…8.</li>
<li>Stop when K per part &lt; 1024 or K &lt; P×BK.</li>
<li>Skip a three-stage candidate with P=1.</li>
<li>Reject when waves &gt; 2 × base waves.</li>
</ol>
<p class="q-scroll-hint q-visual-caption">Scroll the table sideways to read each decision.</p>
<table>
<thead><tr><th scope="col">Candidate</th><th scope="col">P</th><th scope="col">Waves</th><th scope="col">Score</th><th scope="col">Decision for M=512, N=12288, K=4096</th></tr></thead>
<tbody>
<tr><th scope="row">A · 128×128×32</th><td>1 only</td><td>4</td><td>268,435,456</td><td><strong>Keep A.</strong> First valid candidate.</td></tr>
<tr><th scope="row">B · 64×256×32</th><td>1 only</td><td>4</td><td>268,435,456</td><td>Same score and waves. Keep A.</td></tr>
<tr><th scope="row">C · 128×256×64</th><td>1</td><td>—</td><td>—</td><td>Skip: three stages with P=1.</td></tr>
<tr><th scope="row">C · 128×256×64</th><td>2</td><td>4</td><td>268,435,456</td><td>Same score and waves. Keep A.</td></tr>
<tr><th scope="row">C · 128×256×64</th><td>3 / 4</td><td>6 / 8</td><td>—</td><td>Reject: both exceed 2×base waves = 4.</td></tr>
<tr><th scope="row">C · 128×256×64</th><td>5</td><td>—</td><td>—</td><td>Stop: floor(4096/5)=819 &lt; 1024. P=6…8 are not tried.</td></tr>
</tbody>
</table>
<p class="q-equation">A's score = 128 × 128 × 4096 × 4 = 268,435,456</p>
<p><strong>A wins because it is first among equal scores and waves.</strong> The score is an estimate of work per SM, without timing units. This selection does not prove A is the fastest possible configuration.</p>
<p class="q-visual-caption">SOURCE · [[config-select|split-K rules]] · [[config-score|score and tie handling]] · [[split-k|partial outputs and reduction]]</p>
</section>

<section id="a100-config-launch" class="q-visual" aria-labelledby="a100-launch-title">
<h4 id="a100-launch-title">4 · Convert the winner into a launch</h4>
<pre tabindex="0" aria-label="Selected config to grid and block dimensions"><code>Selected: block tile 128×128×32; warp tile 64×64×32; P=1
          four pipeline stages; one warp K partition
          │
          ├─ Grid counts output tiles and split-K partitions
          │  x = ceil(12288/128) = 96
          │  y = ceil(512/128)   = 4
          │  z = P              = 1
          │  grid_dim = (96,4,1) → 384 blocks
          │
          └─ Block counts threads
             warps   = (128/64) × (128/64) × 1 = 4
             threads = 4 × 32 = 128
             block_dim = (128,1,1)

ctx.enqueue_function(kernel, c, a, b, ...)
  grid_dim=(96,4,1), block_dim=(128,1,1), shared_mem_bytes=65536
  → GPU schedules these blocks on its 108 SMs</code></pre>
<p><strong>128×128 describes data; 128 threads do the work together.</strong> Each block loops through K in 4096/32 = 128 chunks. Total launched threads = 384×128 = 49,152. The number 108 enters the score; output coverage determines the grid.</p>
<p class="q-visual-caption">SOURCE · [[config-threads|threads per block]] · [[config-grid|grid and block dimensions]] · [[q-runtime-enqueue|launch arguments]]</p>
</section>

<section id="a100-config-residency" class="q-visual" aria-labelledby="a100-residency-title">
<h4 id="a100-residency-title">5 · Check how many blocks can fit on one SM</h4>
<pre tabindex="0" aria-label="Shared-memory stages for one block"><code>One BF16 stage:
  A tile: 128×32×2 bytes = 8 KiB
  B tile: 128×32×2 bytes = 8 KiB

Four stages: [A 8 | B 8] [A 8 | B 8] [A 8 | B 8] [A 8 | B 8] KiB
             └────────────────── 64 KiB per block ─────────────────┘

Shared-memory limit: floor(164/64) = at most 2 such blocks per SM
                    2 × 128 = at most 256 resident threads</code></pre>
<p>The helper also checks output staging and local K-reduction storage; the 64 KiB input pipeline is largest here. Registers, shared-memory allocation overhead and other resident work can lower the number of blocks that fit.</p>
<table>
<thead><tr><th scope="col">Number</th><th scope="col">What it tells us</th></tr></thead>
<tbody>
<tr><th scope="row">4 estimated waves</th><td>The selector's scoring estimate: ceil(384/108), assuming one block per SM.</td></tr>
<tr><th scope="row">At most 2 resident blocks / SM</th><td>A separate capacity bound from 64 KiB per block. Actual occupancy needs the compiled kernel's resource usage.</td></tr>
</tbody>
</table>
<p>Blocks start as resources become free. An estimated wave is not a global wait or a measured group of blocks finishing together.</p>
<p class="q-visual-caption">SOURCE · [[config-shared|scratch-space maximum]] · [[config-select|scoring assumption]] · <a href="https://docs.nvidia.com/cuda/archive/12.3.2/ampere-tuning-guide/index.html#occupancy">NVIDIA occupancy limits</a> · <a href="https://docs.nvidia.com/cuda/archive/12.3.2/ampere-tuning-guide/index.html#unified-shared-memory-l1-texture-cache">NVIDIA shared-memory capacity</a>.</p>
<p><a href="a100_execution_hardware.html#q-scheduler-explorer">See how blocks and warps get scheduled →</a></p>
</section>
