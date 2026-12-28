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
                algorithm("iterator", label="TileTensorIter · advance global chunks and reuse shared slots",
                    notes=["gpu7-iterator"], edge="A / stored-W views", lines=[
                        "Chunk j uses k=32j…32j+31; j runs from 0 to 127.",
                        "Global X view: X[0:128,32j:32j+32]. Stored weight view: Wstack[0:128,32j:32j+32].",
                        "Both stored tiles are [128,32]. Logical B for multiplication is [32,128].",
                        "Global iterators advance along K; circular shared iterators wrap through slots 0,1,2,3.",
                        "j=0 → features 0–31 / slot 0; j=4 → features 128–159 / reused slot 0.",
                    ], lessons=links("working-storage", "chunks-same-example")),
                label="Set up the block's shared input buffers and tile views", notes=["gpu7-shared"],
                lessons=links("working-storage", "warps-every-chunk"), lines=[
                    "The launch supplies 64 KiB per resident block; external_memory obtains its shared base.",
                    "A slots: 4×128×32×2 = 32768 bytes. Stored-W slots: another 32768 bytes.",
                    "One chunk pair uses 8 KiB for X + 8 KiB for Wstack = 16 KiB.",
                    "All 128 threads cooperate on this block's buffers; the buffers are shared within the block.",
                    "Each resident block has its own allocation. Wstack's full 96 MiB stays in global memory.",
                ]),
            algorithm("accumulators", label="Create this thread's FP32 accumulator fragments and fill with zero",
                notes=["gpu7-accumulators"], lessons=links("working-storage", "warps-thread-sums"), lines=[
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
                            "For j=0: copy X[0:128,0:32] and Wstack[0:128,0:32], 8 KiB each.",
                            "For j=1: copy features 32–63. For j=2: copy features 64–95.",
                            "This moves input values into the block's shared slots; it performs no dot products.",
                        ], lessons=links("chunk-pipeline", "warps-every-chunk")),
                    algorithm("copy-commit", notes=[], lines=[
                        "After issuing a chunk's A/W copies, commit each thread's outstanding copies as a group.",
                        "Three initial chunk groups are issued. Commit marks a group boundary; it does not wait.",
                    ]), notes=["gpu7-prefetch"], edge="initial pipeline fill", lines=[
                        "Before the first calculation, prefetch stages−1 = 4−1 = 3 chunks.",
                        "Chunk 0 → slot 0; chunk 1 → slot 1; chunk 2 → slot 2. Slot 3 is initially unused.",
                        "These are three K ranges for the SAME output tile, not three separate output tiles.",
                    ], lessons=links("chunk-pipeline", "chunks-one-answer")),
                algorithm("copy-wait", notes=["gpu7-wait"], lines=[
                    "Initial call: async_copy_wait_group(2). The oldest needed copy group must be complete.",
                    "Up to two newer groups may remain pending; input chunk 0 is ready for the following barrier.",
                    "The same wait is used during refill to protect reads from the next shared slot.",
                ]),
                algorithm("input-barrier", notes=["gpu7-input-barrier"], lines=[
                    "Synchronise all 128 threads after the required async copies complete.",
                    "A warp may read input elements loaded by other threads in this block.",
                    "The wait handles async copy completion; this barrier coordinates the block's readers.",
                ], lessons=links("chunk-pipeline", "warps-every-chunk")),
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
                            lines=[
                                "While current operands are retained in registers, prepare later work.",
                                "At j=0, prefetch chunk 3 / features 96–127 into slot 3; at j=1, chunk 4 into slot 0.",
                                "Reuse _copy_tile_to_sram → commit → wait_group(2) → barrier; advance shared iterators.",
                                "Only issue a future chunk copy if j+3 < 128. At the end, finish already staged chunks.",
                                "This overlaps loading with computation inside the SAME kernel launch.",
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
        "gpu7-shared": note("One block shares four input staging slots", [
            ["A slots", "4×128×32×2 = 32768 bytes"], ["stored-W slots", "32768 bytes"],
            ["per chunk pair", "8 KiB + 8 KiB = 16 KiB"], ["per block", "64 KiB shared among 128 threads"],
        ], "one block's shared allocation\nA: [slot 0][slot 1][slot 2][slot 3]  32 KiB\nW: [slot 0][slot 1][slot 2][slot 3]  32 KiB\n             │\n             └─ read by the block's four warp teams",
        "The physical stored-W tile is [128 output features,32 input features]. For the multiplication, it represents logical B[32,128]. The full weight matrix remains in global memory."),
        "gpu7-iterator": note("Chunk j changes input features, while the output tile stays fixed", [
            ["j", "{{j}}"], ["K range", "{{k0}}…{{kLast}}"], ["shared slot", "{{slot}}"],
            ["output tile", "C[0:128,0:128], unchanged for all chunks"],
        ], "X[0:128,{{k0}}:{{kEnd}}] ──────→ A slot {{slot}}\nWstack[0:128,{{k0}}:{{kEnd}}] ─→ W slot {{slot}}\n                     │\n                     ▼\n            same C[0:128,0:128] sums",
        "Global iterators advance to the next K range. Circular shared iterators reuse four slots after the previous readers have safely consumed the data."),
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
        ], "global X[128,32] ─→ shared A\nglobal W[128,32] ─→ shared W\n                         │ wait + barrier\n                         ▼\n                    warp fragments",
        "The copy path swizzles shared addresses for matrix readers, while preserving values. Logical B is the transposed interpretation of stored W; a copy does not calculate an output contribution."),
        "gpu7-wait": note("Make the needed async-copy group complete", [
            ["initial groups", "chunk 0, chunk 1, chunk 2"], ["wait argument", "2"],
            ["required completed group", "oldest group: chunk 0"], ["newer pending groups allowed", "up to 2"],
        ], "commit chunk 0 ──► must be complete\ncommit chunk 1 ──► may still be pending\ncommit chunk 2 ──► may still be pending\n                         │\n                   wait_group(2) returns\n                         ▼\n                      barrier",
        "The PTX wait-group count limits the newest groups that may remain pending. It does not mean to wait for exactly two groups to complete. Refill uses the same mechanism for later chunks."),
        "gpu7-input-barrier": note("All block readers wait for the cooperative input loads", [
            ["participants", "128 block threads"], ["reader teams", "4 warps"],
            ["shared values", "needed X/W chunk"], ["C[5,10]", "accumulator retained"],
        ], "thread copies → commit → async wait\n                              │\n                all 128 threads meet at barrier\n                              ▼\n                 warps read shared input tiles",
        "A reader may use data loaded by another thread. The preceding copy wait and this block barrier together make that cooperative handoff safe."),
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
