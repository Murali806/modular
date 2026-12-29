"""Section 06-C: source calls explained using the Section 07/08 QKV example."""


def links(stage, concept):
    return [
        [f"q8-{stage}", "08 · " + {
            "kernel-flow": "function flow", "launch-job": "one enqueued job",
            "output-tile": "assign the output tile", "working-storage": "working storage",
            "chunk-pipeline": "process K chunks", "mma-updates": "update running sums",
            "output-stores": "store final answers",
        }[stage]],
        ["q-" + concept, "07 · " + {
            "chunks-same-example": "same QKV example", "chunks-one-answer": "follow C[5,10]",
            "warps-four-teams": "four warp teams", "warps-every-chunk": "every warp, every chunk",
            "warps-thread-sums": "32 threads, 4096 answers", "warps-final-output": "final output",
        }[concept]],
    ]


def build_gpu_tree(algorithm, step):
    """Keep real calls, inline setup and loop checks distinguishable in one tree."""
    return algorithm("device-kernel",
        algorithm("kernel-impl",
            algorithm("swizzle", notes=["gpu7-tile"],
                lessons=links("output-tile", "chunks-same-example"), lines=[
                    "Choose which output rectangle this launched block owns.",
                    "Here: physical block_idx=(0,0) → logical (block_m,block_n)=(0,0).",
                    "row_start=0×128=0; col_start=0×128=0 → C[0:128,0:128].",
                    "Across the grid, swizzling changes tile assignment, while preserving coverage.",
                ]),
            step("gpu-warp-map", "Find this thread's warp, lane and 64×64 output region", "kernel-impl",
                "var warp_y, warp_x = udivmod(warp_id, num_warps_n)", edge="inline setup",
                notes=["gpu7-warps"], lessons=links("output-tile", "warps-four-teams"), lines=[
                    "warp_id = thread_idx.x // 32; lane_id = thread_idx.x % 32.",
                    "(warp_y,warp_x) = divmod(warp_id,2); each warp owns 4096 output positions.",
                    "Warp 0: threads   0–31  → rows  0–63,  columns  0–63.",
                    "Warp 1: threads  32–63  → rows  0–63,  columns 64–127.",
                    "Warp 2: threads  64–95  → rows 64–127, columns  0–63.",
                    "Warp 3: threads 96–127  → rows 64–127, columns 64–127.",
                    "Thread 37 → Warp 1, lane 5. C[5,10] belongs to Warp 0.",
                ]),
            algorithm("shared",
                step("gpu-external-memory", "external_memory · get the block's shared base pointer",
                    "kernel-impl", "var a_smem = external_memory[", edge="shared pointer",
                    notes=["gpu7-external-memory"], lines=[
                        "The host sets shared_mem_bytes=65536 when it enqueues this kernel.",
                        "align_of[SIMD[a_type, simd_size]]() computes the vector alignment at compile time.",
                        "external_memory[Scalar[a_type], address_space=.SHARED, ...]() returns a BF16 pointer.",
                        "Each of the block's 128 threads gets the same base for its block's allocation.",
                    ]),
                algorithm("iterator", label="TileTensorIter · advance global chunks and reuse shared slots",
                    notes=["gpu7-iterator"], edge="A / stored-W views", lines=[
                        "Chunk j uses k=32j…32j+31; j runs from 0 to 127.",
                        "Global X view: X[0:128,32j:32j+32]. Stored weight view: Wstack[0:128,32j:32j+32].",
                        "Both stored tiles are [128,32]. Logical B for multiplication is [32,128].",
                        "a_iter[] calls get(): make a tile view from ptr + offset and its layout.",
                        "a_iter._incr() advances by 32 BF16 elements along K; global row stride stays 4096.",
                        "Shared _incr() advances 4096 elements. At bound=16384 it wraps to offset 0.",
                        "next_unsafe(stage)[] selects a future slot using a copy of the iterator.",
                        "j=0 → features 0–31 / slot 0; j=4 → features 128–159 / reused slot 0.",
                    ], lessons=links("working-storage", "chunks-same-example")),
                label="Set up the block's shared input buffers and tile views", notes=["gpu7-shared"],
                lessons=links("working-storage", "warps-every-chunk"), lines=[
                    "One 64 KiB allocation per resident block holds eight tiles.",
                    "A slots: 4×128×32×2 = 32768 bytes. Stored-W slots: another 32768 bytes.",
                    "b_smem points 16384 BF16 elements (32 KiB) past a_smem, in the same allocation.",
                    "Stage s pairs A slot s with W slot s. Each holds 8 KiB, for 16 KiB per pair.",
                    "All 128 threads cooperate on this block's buffers; the buffers are shared within the block.",
                    "Each resident block has its own allocation. Wstack's full 96 MiB stays in global memory.",
                ]),
            algorithm("accumulators", label="Create this thread's FP32 accumulator fragments and fill with zero",
                notes=["gpu7-accumulators"], lessons=links("working-storage", "warps-thread-sums"), lines=[
                    "stack_allocation[..., address_space=.LOCAL](...).fill(0) creates thread-private storage.",
                    "One warp owns 64×64=4096 answers, distributed across its 32 lanes.",
                    "Its 16×8 instruction fragments form a 4×8 grid; each lane holds 4 values per fragment.",
                    "Per thread: 4×8×4 = 128 running sums. Per block: 128×128 = 16384 running sums.",
                    "Initialise once, before the K loop; every chunk adds to these same sums.",
                    "Lane 21 of Warp 0 owns the accumulator for C[5,10] in one of its fragments.",
                ]),
            algorithm("multistage-mma",
                algorithm("prefetch",
                    algorithm("copy-helper",
                        algorithm("tile-copy", notes=[], lines=[
                            "On A100, issue cp.async copies from global memory to shared memory.",
                            "Use 8 BF16 values per copy vector = 16 bytes; threads divide the tile's vectors.",
                            "Arrange shared addresses for later ldmatrix readers. Issuing a copy does not wait for it.",
                        ]), notes=["gpu7-copy"], lines=[
                            "Called for both operands in each initially staged chunk; used again during refill.",
                            "a_smem_tile is the shared destination. a_iter[] is the global source view.",
                            "a_iter.num_valid_rows bounds the copy only when a_masked is enabled.",
                            "For j=0: copy X[0:128,0:32] and Wstack[0:128,0:32], 8 KiB each.",
                            "Each thread issues four 16-byte copies for A and four more for W.",
                        ], lessons=links("chunk-pipeline", "warps-every-chunk")),
                    algorithm("copy-commit", notes=["gpu7-commit"], lines=[
                        "Each thread groups its own issued A and W copies for one chunk.",
                        "The prologue commits three groups per thread. Transfers can continue after each commit.",
                    ]), notes=["gpu7-prefetch"], edge="initial pipeline fill", lines=[
                        "Before the first calculation, prefetch stages−1 = 4−1 = 3 chunks.",
                        "Chunk 0 → slot 0; chunk 1 → slot 1; chunk 2 → slot 2. Slot 3 is initially unused.",
                        "These are three K ranges for the SAME output tile, not three separate output tiles.",
                    ], lessons=links("chunk-pipeline", "chunks-one-answer")),
                algorithm("copy-wait", notes=["gpu7-wait"], lines=[
                    "Initial call: async_copy_wait_group(4 - 2). Each thread waits for its own chunk 0 copies.",
                    "Up to two newer groups may remain pending when that thread reaches the barrier.",
                    "The same wait is used during refill to protect reads from the next shared slot.",
                ]),
                algorithm("input-barrier", notes=["gpu7-input-barrier"], lines=[
                    "Synchronise all 128 threads after the required async copies complete.",
                    "An early thread waits here for the slower threads in the same block.",
                    "After all arrive, each warp can read shared values copied by other threads.",
                ], lessons=links("chunk-pipeline", "warps-every-chunk")),
                step("gpu-local-operands", "stack_allocation · create two private operand buffers per thread",
                    "multistage-mma", "var a_reg_native = stack_allocation[", edge="local storage",
                    notes=["gpu7-local-operands"], lines=[
                        "a_reg_native and b_reg_native use address_space=.LOCAL.",
                        "One buffer position holds the current 16-feature fragments while the other receives the next.",
                        "The block's four shared slot pairs still hold full 32-feature chunks.",
                    ]),
                step("gpu-prime-registers", "Load the first 16-feature operands before entering the K loop",
                    "multistage-mma", "    comptime for i in range(k_group_size):", edge="register prefetch", lines=[
                        "Here k_group_size=1. TensorCore.load_a and _load_b_frags → load_b prime register slot 0.",
                        "Initial operands cover k=0…15. Later loop iterations prepare the next operands ahead of use.",
                        "The calls below explain those same shared-to-register helpers and the repeated MMA updates.",
                    ]),
                algorithm("k-loop",
                    step("gpu-chunk-warp-inputs", "Choose this warp's A and B regions for chunk j", "multistage-mma",
                        "    for k_tile_id in range(num_iters):", edge="per-chunk views", lines=[
                            "Warp 0: X rows  0–63 × logical B columns  0–63 → upper-left 64×64 sums.",
                            "Warp 1: X rows  0–63 × logical B columns 64–127 → upper-right sums.",
                            "Warp 2: X rows 64–127 × logical B columns  0–63 → lower-left sums.",
                            "Warp 3: X rows 64–127 × logical B columns 64–127 → lower-right sums.",
                            "Every warp uses all 32 features of this chunk: [64,32] × [32,64] adds to [64,64].",
                        ], lessons=links("chunk-pipeline", "warps-every-chunk")),
                    step("gpu-half-updates", "Process the chunk as two 16-feature register updates", "multistage-mma",
                        "    comptime num_k_mmas = BK // MMA_K",
                        step("gpu-refill", "Stage chunk j+3 and advance the shared slot when needed", "multistage-mma",
                            "                    var prefetch_tile_id = k_tile_id + num_pipeline_stages - 1", edge="overlap future copies",
                            notes=["gpu7-refill"], lines=[
                                "Each warp has loaded the current slot's last operands before reaching this point.",
                                "At j=0, prefetch chunk 3 / features 96–127 into slot 3; at j=1, chunk 4 into slot 0.",
                                "Reuse _copy_tile_to_sram → commit → wait_group(2) → barrier; advance shared iterators.",
                                "After the j=0 barrier, all four warps have finished reading slot 0.",
                                "The last chunk 0 MMA uses register fragments, so j=1 can refill slot 0 safely.",
                                "Only issue a future chunk copy if j+3 < 128. At the end, finish already staged chunks.",
                            ]),
                        algorithm("load-a", notes=["gpu7-fragments"], lines=[
                            "Read this warp's A shared tile into distributed register fragments across its 32 lanes.",
                            "For Warp 0 and chunk 0: rows 0–63; first use k=0–15, then k=16–31.",
                            "Loads also prepare the next update before the current _mma call consumes its saved operands.",
                        ]),
                        algorithm("load-b", notes=[], lines=[
                            "_load_b_frags selects the register slot and calls TensorCore.load_b.",
                            "Warp 0 uses stored Wstack rows 0–63 for the matching 16-feature K range.",
                            "Interpret those weights as logical B[16,64]; together with A[64,16], update 64×64 sums.",
                        ]),
                        algorithm("mma-wrapper",
                            algorithm("tensor-mma",
                                algorithm("intrinsic",
                                    algorithm("nvidia-mma", notes=[], lines=[
                                        "BF16 inputs + FP32 accumulators select the m16n8k16 NVIDIA matrix instruction.",
                                        "All 32 lanes supply their assigned fragments: D = A×B + C, distributed over the warp.",
                                        "An instruction adds 16 K terms to each of 16×8 output positions.",
                                        "This instruction runs inside the enqueued kernel; no further host submission occurs.",
                                    ]), notes=[], lines=[
                                        "Select the NVIDIA implementation for these operand types and fragment shapes.",
                                        "Forward the current accumulator as C and receive its updated values as D.",
                                    ]), notes=["gpu7-mma"], lines=[
                                        "For one 16-feature update: 64/16 = 4 row fragments; 64/8 = 8 column fragments.",
                                        "The 4×8 = 32 collective matrix instructions cover this warp's 64×64 answers.",
                                        "Repeat for the second half: 2×32 = 64 matrix instructions per warp per K chunk.",
                                        "For C[5,10]: add X[5,k]×Wstack[10,k] over the current 16-feature range.",
                                    ], lessons=links("mma-updates", "warps-thread-sums")),
                            notes=[], lines=[
                                "Select current A/B register slots and pass the EXISTING c_reg_tile to TensorCore.mma.",
                                "Chunk 0: k=0–15 adds its first 16 terms; k=16–31 adds its next 16 terms.",
                                "Chunk 1 adds k=32–63 to the same C[5,10] accumulator, preserving chunk 0's sum.",
                            ], lessons=links("mma-updates", "chunks-one-answer")),
                        edge="two updates per chunk", lines=[
                            "BK/MMA_K = 32/16 = 2. For chunk j, use 32j…32j+15 and 32j+16…32j+31.",
                            "Register buffers alternate so the next operands can be loaded before using the current ones.",
                            "The following helpers repeat across the loop; their prologue loads happened above.",
                        ]),
                    notes=["gpu7-keep"], edge="j=0…127", lines=[
                        "num_iters=4096/32=128. Keep the same output ownership for every iteration.",
                        "C[5,10] includes 32 terms after chunk 0, 64 after chunk 1, and all 4096 after chunk 127.",
                        "The source interleaves register prefetch, future shared copies and current MMA work.",
                    ], lessons=links("chunk-pipeline", "chunks-one-answer")),
                label="multistage_mma · load, wait and accumulate all 128 K chunks",
                notes=["gpu7-pipeline"], lessons=links("chunk-pipeline", "warps-every-chunk"), lines=[
                    "IN: shared/global input iterators and this thread's zeroed accumulator fragment.",
                    "Four warp teams repeat their [64,32] × [32,64] contributions for all K chunks.",
                    "OUT: each thread keeps its 128 completed FP32 sums; global C has not been stored yet.",
                ]),
            step("gpu-output-region", "Return with completed sums; select this warp's destination in C", "kernel-impl",
                "    var c_gmem_warp_tile = c_tt.tile[BM, BN]", edge="after K loop", lines=[
                    "All 4096 input features have contributed. num_warp_k_partitions=1 skips the warp split-K reduction.",
                    "Warp 0 → C[0:64,0:64]; Warp 1 → C[0:64,64:128].",
                    "Warp 2 → C[64:128,0:64]; Warp 3 → C[64:128,64:128].",
                    "These regions are adjacent answers. Do not add one warp's answers to another warp's answers.",
                ], lessons=links("output-stores", "warps-final-output")),
            algorithm("output-stage", notes=["gpu7-round"], lines=[
                "Convert the completed FP32 fragments to BF16 and stage them in each warp's output region.",
                "Reuse the input shared allocation: 128×128×2 = 32 KiB for the block's output staging.",
                "Staging rearranges values so threads can make wider global stores.",
                "C[5,10] was accumulated by Warp 0 lane 21; its final store can be performed by another lane.",
            ], lessons=links("output-stores", "warps-final-output")),
            algorithm("output-barrier", notes=["gpu7-output-barrier"], lines=[
                "All threads finish populating output staging before storing threads read it.",
                "This is a block synchronisation point; it neither adds warp results nor writes global C.",
            ]),
            algorithm("output-copy", notes=["gpu7-store"], lines=[
                "For the full tile, copy staged BF16 answers to each warp's destination in C.",
                "Eight BF16 values per store = 16 bytes. Warp 0 lane 9 covers C[5,8:16], including C[5,10].",
                "This block writes 4×4096 = 16384 answers into C[0:128,0:128].",
                "384 blocks × 16384 = 6291456 answers → completed C[512,12288].",
                "Q columns 0–4095; K columns 4096–8191; V columns 8192–12287.",
                "A downstream reader uses C after the execution dependency; host enqueue return alone is insufficient.",
            ], lessons=links("output-stores", "warps-final-output")),
            notes=[], lessons=links("kernel-flow", "chunks-same-example"), lines=[
                "This GPU body runs for every thread in the launched grid, with different block/thread IDs.",
                "M=512, N=12288, K=4096; BM=BN=128, BK=32; WM=WN=64; stages=4.",
                "Follow logical tile (0,0), rows/columns 0–127, and its output C[5,10] from Sections 07/08.",
                "C[5,10] = sum(k=0…4095) X[5,k]×Wstack[10,k]. All ranges in slice notation exclude the end.",
            ]),
        notes=[], lessons=links("launch-job", "warps-four-teams"), lines=[
            "HOST HANDOFF: one enqueue supplies views of X[512,4096], Wstack[12288,4096], C[512,12288].",
            "grid=(96,4,1) → 384 blocks; block=(128,1,1) → four warps; 64 KiB shared memory/block.",
            "49152 logical thread executions enter this function; blocks are scheduled as SM resources permit.",
            "The entry forwards the views to the body with both output-fusion callback flags False.",
            "Everything below executes within this launch. Calls, inline setup and loop work are labelled.",
        ])


def gpu_watch_notes(note):
    """Separate Section 06-C's (5,10) watches from Section 05's (5,130) fixture."""
    notes = {
        "gpu7-tile": note("Same first output tile as Sections 07 and 08", [
            ["physical block_idx", "(0,0)"], ["logical block_m / block_n", "0 / 0"],
            ["C tile", "C[0:128,0:128]"], ["tracked answer", "C[5,10] = Q[5,10]"],
        ], "X[0:128,0:4096] × Wstack[0:128,0:4096].T\n                    │\n                    ▼\n               C[0:128,0:128]\n               16384 answers",
        "Swizzling assigns a logical tile to each physical block. For physical (0,0), the logical tile is (0,0). Every block processes all K=4096 features in this p=1 configuration."),
        "gpu7-warps": note("Four warp teams own four output quadrants", [
            ["Warp 0", "threads 0–31 → rows 0–63, cols 0–63"],
            ["Warp 1", "threads 32–63 → rows 0–63, cols 64–127"],
            ["Warp 2", "threads 64–95 → rows 64–127, cols 0–63"],
            ["Warp 3", "threads 96–127 → rows 64–127, cols 64–127"],
            ["thread 37", "warp_id=1, lane_id=5"],
        ], "            columns 0–63    columns 64–127\n           ┌──────────────┬──────────────┐\nrows 0–63  │ Warp 0       │ Warp 1       │\n           │ C[5,10] ●    │              │\n           ├──────────────┼──────────────┤\nrows 64–127│ Warp 2       │ Warp 3       │\n           └──────────────┴──────────────┘",
        "Each team has 32 threads and owns 64×64=4096 different output positions. All four teams process all 128 K chunks for their assigned positions."),
        "gpu7-external-memory": note("The launch reserves shared memory and the kernel gets its address", [
            ["host launch", "shared_mem_bytes = 65536 per block"],
            ["alignment", "align_of[SIMD[BF16,8]]() is computed at compile time"],
            ["a_smem", "Pointer[Scalar[BF16], …, address_space=.SHARED]"],
            ["b_smem", "a_smem + 16384 BF16 elements = byte offset 32768"],
        ], """HOST
  ctx.enqueue_function(..., shared_mem_bytes=65536)
             │
GPU BLOCK    ▼
  external_memory[..., address_space=.SHARED]()
             │
             ▼
  a_smem ──→ [ A slots · 32 KiB ][ W slots · 32 KiB ]
                                ↑
                              b_smem""",
        "Threads 0 through 127 get the same base pointer within this block. The GPU provides a separate region for each resident block. The pointer refers to uninitialised memory. The async copies populate each slot before use."),
        "gpu7-shared": note("One block shares four pairs of input staging slots", [
            ["A slots", "4×128×32×2 = 32768 bytes"], ["stored-W slots", "32768 bytes"],
            ["per chunk pair", "8 KiB + 8 KiB = 16 KiB"], ["per block", "64 KiB shared among 128 threads"],
        ], """64 KiB shared allocation
    [ A0 ][ A1 ][ A2 ][ A3 ] [ W0 ][ W1 ][ W2 ][ W3 ]
    ↑                        ↑
    a_smem (byte 0)          b_smem (byte 32768)

K chunk j        0      1      2       3        4        5
K features     0–31  32–63  64–95  96–127  128–159  160–191
Slot pair        0      1      2       3        0        1""",
        "A slot is an 8 KiB slice of shared memory that holds one 128×32 BF16 tile. Pair s holds X in A[s] and stored weights in W[s]. Chunk 4 overwrites the bytes once used by chunk 0 after the warps have finished reading them. Wstack stays in global memory and supplies these slices."),
        "gpu7-iterator": note("Chunk j changes input features, while the output tile stays fixed", [
            ["j", "{{j}}"], ["K range", "{{k0}}…{{kLast}}"], ["shared slot", "{{slot}}"],
            ["global view base", "tensor base + {{k0}} BF16 elements for logical block (0,0)"],
            ["shared view base", "operand's shared base + {{slot}} × 4096 BF16 elements"],
            ["output tile", "C[0:128,0:128] for every chunk"],
        ], """X[0:128,{{k0}}:{{kEnd}}] ──────→ A slot {{slot}}
Wstack[0:128,{{k0}}:{{kEnd}}] ─→ W slot {{slot}}

Global offsets (elements)     0 → 32 → 64 → 96 → 128 → …
Shared offsets (elements)     0 → 4096 → 8192 → 12288 → 0 → …

iter[] → get() → TileTensor(ptr + offset, tile_layout)""",
        "The global iterators advance after the kernel issues each copy. Each shared iterator tracks the read position, and next_unsafe(stage) returns an advanced copy for the prefetch destination. During the prologue, the shared read position stays at slot 0 while the kernel fills slots 0–2. During the K loop, it advances after the wait and barrier."),
        "gpu7-accumulators": note("Each thread retains 128 sums across all 128 chunks", [
            ["one warp", "64×64 = 4096 sums"], ["per thread", "4096/32 = 128 FP32 sums"],
            ["per block", "4×4096 = 16384 sums"], ["C[5,10] owner", "Warp 0, lane 21"],
        ], "Warp 0\n  lane 0  → 128 running sums\n  lane 1  → 128 running sums\n  ...\n  lane 21 → 128 sums, including C[5,10]\n  ...\n  lane 31 → 128 running sums\n\nC[5,10]: 0 + chunk 0 + ... + chunk 127",
        "c_reg_tile starts at zero before the loop. These are logical accumulator values, not a measured register-allocation report. The same values persist across chunks."),
        "gpu7-pipeline": note("Follow one K chunk through input staging and warp computation", [
            ["num_iters", "4096/32 = 128"], ["j / shared slot", "{{j}} / {{slot}}"],
            ["C[5,10] before chunk", "{{carried}}"], ["after full chunk", "{{chunkAcc}}"],
        ], "global inputs → shared slot {{slot}} → warp registers\n                                           │\n                                first 16-feature MMA\n                                next  16-feature MMA\n                                           │\n                               retain C[5,10] = {{chunkAcc}}",
        "Copies and computations overlap in the real source. This dependency view follows one chunk's contribution inside the single launch. Numeric watches use synthetic teaching operands, not trained checkpoint values."),
        "gpu7-prefetch": note("Initially issue chunks 0, 1 and 2", [
            ["stages", "4"], ["initial chunks", "stages−1 = 3"],
            ["K ranges", "0–31, 32–63, 64–95"], ["first required input", "chunk 0"],
        ], "chunk 0 → slot 0 → commit group\nchunk 1 → slot 1 → commit group\nchunk 2 → slot 2 → commit group\n             │\n       wait_group(2) + barrier\n             ▼\n       read chunk 0 safely",
        "The three issued chunks all contribute to the same output tile. Slot 3 is available for the next prefetch."),
        "gpu7-copy": note("Copy the selected X and stored-W chunks into this block", [
            ["j", "{{j}}"], ["X slice", "X[0:128,{{k0}}:{{kEnd}}]"],
            ["W slice", "Wstack[0:128,{{k0}}:{{kEnd}}]"], ["size", "8 KiB per operand"],
            ["a_iter.num_valid_rows", "512 rows remain from row 0. The view covers 128 rows."],
            ["work per thread", "4 × 16-byte copies for A and 4 × 16-byte copies for W"],
        ], """_copy_tile_to_sram[async_copy_a_layout, swizzle_a, a_masked](
    a_smem_tile,       # destination in shared slot {{slot}}
    a_iter[],          # source view X[0:128,{{k0}}:{{kEnd}}]
    a_iter.num_valid_rows,
)
a_iter._incr()         # prepare the next 32-feature source view""",
        "With eight BF16 values per vector, the 128×32 tile has 512 vectors. The copy layout assigns four vectors per thread. The swizzle chooses shared destination addresses for the later ldmatrix reads. If masking is enabled, the copier uses num_valid_rows as the source bound and zero-fills vectors past it."),
        "gpu7-commit": note("Each thread commits its copies for one chunk as a group", [
            ["before commit", "This thread has issued its four A copies and four W copies"],
            ["async_copy_commit_group()", "Close this thread's group for the current chunk"],
            ["after commit", "The thread can continue while its copies complete"],
        ], """For each of the 128 threads
  issue A copies → issue W copies → commit group

Prologue groups for this thread
  chunk 0 → slot 0
  chunk 1 → slot 1
  chunk 2 → slot 2
           ↓
    wait_group(2)""",
        "Each thread has its own sequence of copy groups. All 128 threads together fill the A and W slots for the chunk."),
        "gpu7-wait": note("Make the needed async-copy group complete", [
            ["initial groups", "chunk 0, chunk 1, chunk 2"], ["wait argument", "2"],
            ["required completed group", "oldest group: chunk 0"], ["newer pending groups allowed", "up to 2"],
        ], "For each thread after the prologue\n  chunk 0 group ──→ must be complete\n  chunk 1 group ──→ may still be pending\n  chunk 2 group ──→ may still be pending\n                          │\n                   wait_group(2) returns\n                          ▼\n                      barrier()",
        "The PTX count is the maximum number of a thread's newest groups that may remain pending. When the thread returns from the initial wait, its own writes for chunk 0 are complete. The block barrier then coordinates the handoff to all readers."),
        "gpu7-input-barrier": note("All block readers wait for the cooperative input loads", [
            ["participants", "128 block threads"], ["reader teams", "4 warps"],
            ["shared values", "needed X/W chunk"], ["C[5,10]", "accumulator retained"],
        ], """Warp 0 threads finish their chunk 0 copies ─┐
Warp 1 threads finish their chunk 0 copies ─┤
Warp 2 threads finish their chunk 0 copies ─┼─ barrier()
Warp 3 threads finish their chunk 0 copies ─┘      │
                                                  ▼
                                 All four warps can read slot 0""",
        "Each thread first waits for its own required copies. Threads can arrive at the barrier at different times. Once all 128 have arrived, any warp can read the completed values that other threads helped put in shared memory."),
        "gpu7-local-operands": note("Thread-private operand fragments and running sums", [
            ["a_reg_native", "stack_allocation[..., address_space=.LOCAL](...) for X fragments"],
            ["b_reg_native", "stack_allocation[..., address_space=.LOCAL](...) for stored-W fragments"],
            ["positions per operand", "2 × k_group_size = 2"],
            ["c_reg_tile", "128 thread-private FP32 sums, initialised once"],
        ], """Block shared memory         Each thread's local storage
  A/W slot pair [32 K] ──→ operand positions [0] [1]
                                │
                                ▼
                           MMA updates c_reg_tile""",
        "The helpers load distributed operand fragments from shared memory. Each thread alternates between two positions so it can load the next 16-feature fragments before using the current ones for MMA. These are logical fragment buffers. The compiled kernel determines physical register use."),
        "gpu7-refill": note("See when slot 0 becomes safe to overwrite", [
            ["j = 0", "Last read of slot 0 puts k=16–31 operands into registers"],
            ["prefetch during j = 0", "Copy chunk 3 (k=96–127) into slot 3"],
            ["wait_group(2) + barrier()", "Make slot 1 ready and ensure every warp finished reading slot 0"],
            ["j = 1", "Copy chunk 4 (k=128–159) into the now reusable slot 0"],
        ], """j=0    Read last operands from slot 0 into registers
       Issue chunk 3 → slot 3, then commit
       Wait for chunk 1 → barrier() → advance to slot 1
       Finish chunk 0 MMA using the saved operands
                                                    ↓
j=1    Read slot 1, then refill slot 0 with chunk 4""",
        "At the j=0 barrier, every warp has passed its final shared read of chunk 0. Its last multiply still has the operands in registers. Once the block has crossed that barrier, a faster warp can help refill slot 0 during j=1 because all the old shared reads are finished."),
        "gpu7-fragments": note("Supply this warp's operands for a 16-feature update", [
            ["chunk / half", "{{j}} / {{half}}"], ["K range", "{{halfK}}…{{halfLast}}"],
            ["Warp 0 A", "64 rows × 16 features"], ["Warp 0 logical B", "16 features × 64 columns"],
        ], "A_shared / W_shared\n         │ 32 lanes load distributed fragments\n         ▼\nregister operands, k={{halfK}}…{{halfLast}}\n         │\n         ▼\nupdate the same 64×64 warp tile",
        "One hardware instruction covers 16×8 output positions for 16 K features. The warp repeats instructions across its 64×64 tile. Register loads are pipelined ahead of their use."),
        "gpu7-mma": note("Update C[5,10] while the warp updates all its answers", [
            ["tracked output", "C[5,10] = Q[5,10]"], ["K range", "{{halfK}}…{{halfLast}}"],
            ["acc before", "{{previous}}"], ["16-term contribution", "{{delta}}"], ["acc after", "{{acc}}"],
        ], "X[5,k] × Wstack[10,k]\n       k={{halfK}}…{{halfLast}}\n                │\n                ▼\nC[5,10] accumulator = {{previous}} + {{delta}} = {{acc}}\n\n4×8 instructions cover the warp's 64×64 answers\n2 halves cover this chunk's 32 K features",
        "The scalar sum follows one answer. Collective matrix instructions update the distributed warp fragments. Synthetic fixture values illustrate the arithmetic; the full QKV dimensions remain unchanged."),
        "gpu7-keep": note("Keep the earlier chunks' contributions to the same answer", [
            ["j", "{{j}}"], ["earlier chunks", "{{carried}}"], ["this chunk", "{{chunkSum}}"],
            ["after this chunk", "{{chunkAcc}}"], ["after all chunks", "{{final}}"],
        ], "C[5,10] starts at 0\n  + chunk 0:   k=0…31\n  + chunk 1:   k=32…63\n  ...\n  + chunk {{j}} → {{chunkAcc}}\n  ...\n  + chunk 127: k=4064…4095 → {{final}}",
        "Each warp repeats all 128 chunks for its own positions. Different warp tiles are adjacent answers; the additions occur across K for each individual answer."),
        "gpu7-round": note("Convert finished sums and rearrange them for wider stores", [
            ["completed K", "4096"], ["FP32 C[5,10]", "{{final}}"], ["BF16 C[5,10]", "{{rounded}}"],
            ["output staging", "128×128×2 = 32 KiB, reusing input shared storage"],
        ], "Warp 0 lane 21: FP32 {{final}}\n               │ convert / rearrange\n               ▼\nshared BF16 C[5,10] = {{rounded}}\n               │ block barrier\n               ▼\nWarp 0 lane 9 performs its 8-value store",
        "For the synthetic dense fixture, 15300 rounds to 15296 in BF16; the sparse fixture's 7.5 is exact. Output staging allows a different thread to write the completed value."),
        "gpu7-output-barrier": note("Make staged answers ready for the storing threads", [
            ["C[5,10] accumulator owner", "Warp 0, lane 21"], ["store owner", "Warp 0, lane 9"],
            ["shared value", "BF16 {{rounded}}"], ["global C", "the barrier does not write it"],
        ], "accumulator lanes → shared output\n                           │\n                        barrier\n                           │\n                       storing lanes\n                           ▼\n                        global C",
        "The block barrier coordinates shared-output producers and consumers. It does not sum results from different warps."),
        "gpu7-store": note("Write C[5,10] and the rest of this output tile", [
            ["destination", "C[0:128,0:128]"], ["store containing C[5,10]", "Warp 0 lane 9 → C[5,8:16]"],
            ["watched value", "C[5,10] = {{rounded}}"], ["block output", "16384 BF16 values / 32 KiB"],
        ], "four warp output regions\n            │ global stores\n            ▼\nC[0:128,0:128], including C[5,10] = {{rounded}}\n\n384 blocks × 16384 answers = 6291456 answers\n                          = C[512,12288]",
        "Each block fills its assigned rectangle. The row-major store layout gives lane 9 columns 8–15 and rows 1,5,9,… within Warp 0's tile, so its row-5 store includes C[5,10]."),
    }
    for item in notes.values():
        item["example"] = [5, 10]
    return notes
