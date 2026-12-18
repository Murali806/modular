"""One annotated listing of the source-backed, ordinary Mojo gather path."""

import html
import re

from gather_file_walkthrough import reference, source_link


ALIAS = 'llama_gather'
LINKS = {
    'registered': ('reg_gather_scatter', '    def execute[', 'struct Gather:'),
    'loaders': ('reg_gather_scatter', '        def input_fn[', 'struct Gather:'),
    'model-call': ('reg_gather_scatter', '        gather[', 'struct Gather:'),
    'direct': (ALIAS, 'def gather['),
    'callback': (ALIAS, 'def gather[', 'def _no_prefetch('),
    'impl': (ALIAS, 'def _gather_impl['),
    'worker': (ALIAS, 'def gather_elementwise_fn_wrapper['),
    'shape-registration': ('reg_gather_scatter', 'def gather_shape_fn['),
    'dispatch': ('llama_functional', 'def _elementwise_impl['),
    'cpu': ('llama_elementwise_cpu', 'def _elementwise_impl_cpu['),
    'gpu': ('llama_elementwise_gpu', 'def _elementwise_impl_gpu['),
}

INTRO = """SOURCE · ordinary gather used by the Llama embedding path.
The displayed definitions are copied from this checkout, in file order.
Imports, long API docstrings and unrelated operations are omitted;
source links open the full file.

Execution order (different from definition order below):
[[registered|registered Gather.execute]]
└─ [[loaders|build input_fn / indices_fn / output_fn]]
   └─ [[model-call|call the callback overload of gather]]
      └─ [[impl|_gather_impl]] → elementwise over output_shape
         └─ [[worker|gather_elementwise_fn_wrapper]]
            └─ read ID → form input coordinate → load values → store output

input_fn   = how to read embedding/input values at a coordinate
indices_fn = how to read an integer ID at an indices coordinate
output_fn  = how to write result values at an output coordinate
The registered wrapper supplies these callbacks, including its fused tensor
accessors. This file supplies the shared coordinate math and iteration policy.

Small example: input=[[1,2],[3,4],[5,6]], indices=[0,2], axis=0
               input_shape=[3,2], indices_shape=[2], output_shape=[2,2]
Llama:         E[32000,4096], IDs[N], axis=0 → h[N,4096]
               h[t,c] = E[IDs[t],c]; N=512 for a single 512-token prefill.

There is also a [[direct|direct TileTensor overload of gather]] earlier in the file.
It builds its own load/store callbacks and passes has_prefetch=True.
The registered model route uses the callback overload shown below and passes
has_prefetch=False. Its definition is later in the file, after the worker.
"""

# Each boundary is the first line of the next source fragment. The note belongs
# beside the preceding code; None consumes the rest of that definition.
NOTES = [
    ('_unsafe_normalize_neg_index', 1, [
        (None, """How do these brackets and vector operations work?
def f[...] declares compile-time parameters; f(...) takes runtime arguments.
SIMD[dtype,width] is a vector of width values of that element type; width=1
is one scalar lane. out_type=.int is the default result element type.

idx.lt(0) makes a per-lane mask. select(a,b) chooses a for a true lane, b otherwise.
dim_size=3:  idx=-1 → -1+3=2; idx=-3 → 0; idx=2 → 2.
cast[out_type]() converts the numerical index to the requested element type.
This helper only adjusts negatives. idx=-4 becomes -1, still invalid;
its caller must check bounds. These are index VALUES, not the axis number.
@inline(.always) requests inlining so this small helper can be folded into callers.
"""),
    ]),
    ('normalize_neg_index', 1, [
        (None, """This checked helper also validates the original index range.
comptime assert checks the element type during specialization.
all(...) requires every SIMD lane to satisfy -dim_size <= idx < dim_size.
The ordinary if checks values at execution; raises permits an Error to propagate.

The Axis constructor uses this helper with dim_size=rank:
axis=-1, rank=2 → 1; axis=2, rank=2 → Error.
The data-copy worker below uses the unsafe helper plus its own CPU/GPU checks.
"""),
    ]),
    ('Axis', 1, [
        ('    @inline(.always)\n    def __int__', """Axis is a small struct containing one Int, not the indices tensor.
var declares its stored field. out self means the constructor initializes a
new object. The one-argument constructor stores the number directly;
Axis(axis,rank) validates and normalizes it through normalize_neg_index.

The [[model-call|registered caller]] uses Axis(axis,input.rank), so the downstream
gather path receives a nonnegative axis. For Llama, Axis(0,2) stores 0.
Indexer / Intable permit indexing and Int(axis); TrivialRegisterPassable
lets this small value be passed and copied by value without owning a buffer.
"""),
        (None, """Int(axis) calls __int__; __mlir_index__ supplies the compiler index value
when the language needs an index. Both expose the stored axis number.
The omitted API docstrings are available in the full source.
"""),
    ]),
    ('gather_guards', 1, [
        (None, """Why check three groups of output dimensions?
This checks the same shape rule used in gather.py:
output_shape = input_shape[:axis] + indices_shape + input_shape[axis+1:]

input_shape=[3,2], indices_shape=[2], axis=0:
  prefix: []  | inserted dimensions: [2] | suffix: [2] → [2,2]
Passing output_shape=[2,3] fails the suffix comparison.
IndexList holds dimension sizes. Its .size is the number of dimensions:
indices_shape=[512] has .size=1, not 512.
This function checks shape/axis metadata. Actual ID bounds are checked later.
"""),
    ]),
    ('gather_elementwise_fn_wrapper', 1, [
        ('    comptime assert coords.rank', """This worker processes an output coordinate and a group of adjacent lanes.
InputFnType / IndicesFnType / OutputFnType describe callable objects.
The '&' combines requirements: copyable, register-passable, and callable with
the stated signature. The actual input_fn, indices_fn and output_fn are
runtime arguments; their types and allowed SIMD widths are specialized.

In [...] the '*' makes following parameters keyword-only; it does not unpack.
simd_width=W means load/store W data values. indices_fn[1] will read ONE ID.
element_alignment is an alignment factor forwarded to the tensor accessors.
coords is the output position; error_index_ptr is an optional CPU error slot.
"""),
        ('    # The index we are gathering.', """Which ID belongs to this output position?
The output coordinate has three chunks:
  [input prefix | indices coordinate | input suffix]
The indices coordinate is coords[axis : axis+indices_rank].

Example output coords=[1,1], axis=0, indices_rank=1:
  indices_index=[coords[0]]=[1] → read the SECOND entry of indices next.
Llama output coords=[t,c] → indices_index=[t].

DynamicCoord[.int64,rank] stores that many runtime coordinate components.
comptime for unrolls the small rank loops. j is therefore a static subscript;
the ordinary if selects the matching component using runtime axis.
replace_dynamic[i](...) writes component i; .value() extracts a component.
This avoids a dynamically selected Coord subscript that would spill it to memory.
"""),
        ('    # Build the indices for the input.', """Keep the coordinate of the ID separate from the ID value:
indices_index=[1] → indices_fn[1]([1]) → data_index=indices[1]=2.
The [1] on indices_fn requests one SIMD lane; it is not an array subscript.
data_indices will hold the corresponding coordinate in the INPUT tensor.

skip_factor = indices_rank - 1 tells us how many extra output dimensions
were inserted in place of the one gathered input dimension.
For indices_rank=1 it is 0; rank=2 → 1; scalar/rank=0 → -1.
"""),
        ('    # Load the data.', """The loop constructs every component of the input coordinate:
  before axis → preserve the output component
  at axis     → replace it with the normalized ID
  after axis  → take output component i + skip_factor

Tiny example, shown one lane at a time:
output coords | indices_index | data_index | data_indices | copied value
      [0,0]   | [0]           | 0          | [0,0]        | 1
      [0,1]   | [0]           | 0          | [0,1]        | 2
      [1,0]   | [1]           | 2          | [2,0]        | 5
      [1,1]   | [1]           | 2          | [2,1]        | 6

With indices=[-1,0], the first output row selects input row 2.
With indices=[3], row 3 is invalid for input_shape[0]=3:
CPU writes the original bad ID into the error slot and returns before loading.
The wrapper also contains debug_assert[assert_mode="safe"] for the bounds check;
the GPU path uses that assertion instead of the CPU error-reporting slot.

For scalar indices, skip_factor=-1. The comptime if guards prevent forming
impossible Coord subscripts, even for runtime branches that cannot be taken.
"""),
        (None, """This is the numerical copy: input_fn loads values; output_fn stores them
at the ORIGINAL output coordinate. The worker returns no result tensor;
output_fn writes through the output access supplied by the caller.

For Llama: IDs[t]=42, coords=[t,c] → data_indices=[42,c].
With an illustrative width W=4:
  E[42,c:c+4] → SIMD of four embedding values → h[t,c:c+4]
The actual W comes from dispatch below. One ID selects adjacent channels;
SIMD width is neither the number of token IDs nor the GPU warp size.
has_prefetch=False in the registered route removes this optional prefetch call.
"""),
    ]),
    ('_no_prefetch', 1, [
        (None, """A do-nothing callback satisfies the shared implementation's function
signature. The model path also sets has_prefetch=False, so specialization
removes the conditional call to this callback.
"""),
    ]),
    ('gather', 2, [
        ('    _gather_impl[', """This is the overload selected by [[model-call|Gather.execute]].
gather has multiple definitions: argument types/signatures select the overload.
This one accepts shapes and callback objects; the earlier overload accepts
TileTensor objects directly. The registered wrapper supplies the callbacks.

[...] specializes dtype, indices_type and target. Shape extents, Axis, callbacks
and DeviceContext arrive via (...). In (...) the '*' requires callback/context
arguments to be named. No output allocation happens in this forwarding function.
"""),
        (None, """All arguments reach _gather_impl, with has_prefetch=False and the no-op
prefetch callback. 'target="cpu"' is a DEFAULT, not a forced CPU route:
the registered wrapper explicitly forwards its selected target.
"""),
    ]),
    ('_gather_impl', 1, [
        ('    comptime target_simd_width', """This shared implementation chooses execution policy and drives iteration.
The callback types are inferred from the supplied functions. PrefetchFnType
adds a fourth callable contract; has_prefetch controls whether it is used.
The same coordinate worker can therefore operate on different tensor accessors.
"""),
        ('        # Create an error reporting location', """target_simd_width is chosen for the data dtype and compilation target:
CPU queries the current compilation target; GPU uses context.target.
Shape guards run before work is scheduled. Trace records this gather operation;
it does not copy data. The early return handles zero-element input/indices.
A rank-0 indices tensor contains one scalar; rank 0 alone does not mean empty.
"""),
        ('        @inline(.always)\n        def gather_elementwise_fn[', """The elementwise callback cannot raise a normal Error from inside its work.
CPU therefore keeps error_index=-1 as a sentinel and passes a pointer to it.
OptionalReg holds either that pointer or None; .value() unwraps it and []
dereferences it. MutPointer permits writing the bad ID through the pointer.
On the GPU specialization, the CPU-only pointer setup is removed.
An invalid ID can be reported later; the code does not promise the first bad ID.
"""),
        ('        # If we are gathering on the last dimension', """This nested function is the body that elementwise will call.
Its capture list {var axis, var input_shape, ...} retains the values/accessors
needed by that body. Capturing an accessor does not copy the embedding matrix.
idx is an output coordinate assigned by the elementwise iteration helper.

The helper supplies simd_width and alignment for each invocation. The nested
function forwards them to the coordinate worker shown earlier.
.canonicalize() gives the worker a common shape-coordinate representation;
it does not rearrange the input tensor's data.
"""),
        ('        # Check for bounds errors after elementwise operation completes', """Why use width 1 when gathering along the LAST dimension?
Adjacent output lanes can then select unrelated input positions:
  input=[[10,20,30]], indices=[2,0], axis=1 → output=[[30,10]].
A contiguous width-2 input load cannot implement that selection.

For axis=0 in E[32000,4096], adjacent output channels stay in the selected
embedding row, so the implementation requests target_simd_width instead.
[[dispatch|elementwise dispatch]] sends work to the [[cpu|CPU]] or [[gpu|GPU]] backend.
It assigns output coordinates and handles vector tails; this function does
not assume exactly one token per thread. The GPU backend enqueues device work.
"""),
        (None, """After CPU elementwise work completes, a recorded invalid ID becomes a
descriptive Error containing the ID, axis and dimension size.
The GPU specialization has no host error-slot check here and its enqueue
does not imply that the device has finished all output stores.
The gather entry returns None; the result lives in the supplied output storage.
"""),
    ]),
    ('gather_shape', 1, [
        ('    # compute and return the output shape', """This is the separately [[shape-registration|registered shape helper]].
It computes dimensions when that shape-function route is needed; it is not
an extra invocation of the numerical gather worker for every output value.
TileTensor supplies shape/layout information. output_rank is a parameter;
the rank relationship and normalized axis must agree with the input shapes.
"""),
        (None, """This reproduces the Python output_shape expression in a Mojo loop:
  input prefix + indices dimensions + input suffix
The loop bound output_rank is static; tests involving normalized_axis use
its value. The source comment explains why one comptime loop is used here.

E shape=[32000,4096], IDs shape=[N], axis=0:
  out_dim=0 → indices_shape[0]=N
  out_dim=1 → input_shape[1]=4096
  return [N,4096]
This returns dimension metadata, not the N*4096 embedding values.
"""),
    ]),
]


def function_lines(source, name, occurrence):
    """Return exact source lines, omitting only standalone API docstrings."""
    definitions = list(re.finditer(
        r'(?m)^(?:@[^\n]+\n)*(?:def|struct) (\w+)', source
    ))
    matches = [i for i, match in enumerate(definitions) if match[1] == name]
    index = matches[occurrence - 1]
    start = definitions[index].start()
    end = definitions[index + 1].start() if index + 1 < len(definitions) else len(source)
    text = source[start:end]
    first_line = source.count('\n', 0, start) + 1
    omitted = set()
    for match in re.finditer(r'(?ms)^[ \t]+""".*?"""[ \t]*(?:\n|$)', text):
        offset = text.count('\n', 0, match.start())
        omitted.update(range(offset, offset + match[0].count('\n')))
    lines = [(first_line + i, line) for i, line in enumerate(text.splitlines())
             if i not in omitted]
    while lines and (not lines[-1][1].strip() or lines[-1][1].startswith('#')):
        lines.pop()
    return lines


def highlighted_mojo(code):
    """Highlight Mojo syntax at build time; leave source bytes unchanged.

    This small, local lexer covers these pinned listings, including Mojo's
    parameter brackets and explicit captures. It is not a compiler/parser.
    Rendering needs neither a browser dependency nor an installed Mojo runtime.
    """
    keywords = {'def', 'struct', 'var', 'out', 'mut', 'ref', 'comptime', 'raises',
                'return', 'if', 'else', 'elif', 'for', 'in', 'and', 'or', 'not',
                'with', 'pass', 'assert', 'from', 'import', 'as', 'trait',
                'try', 'except', 'finally', 'raise', 'while', 'break', 'continue'}
    tokens = re.compile(
        r'(?P<comment>\#[^\n]*)'
        r'|(?P<string>"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
        r'|(?P<decorator>@[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)'
        r'|(?P<number>\b(?:0[xX][\da-fA-F_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d[\d_]*)?)\b)'
        r'|(?P<word>\b[A-Za-z_]\w*\b)'
        r'|(?P<operator>->|\.\.\.|==|!=|<=|>=|\*\*|//|[{}=+*/%<>~^|&-])'
    )
    out, cursor = [], 0
    previous_word = None
    for match in tokens.finditer(code):
        out.append(html.escape(code[cursor:match.start()], quote=False))
        value = match[0]
        kind = match.lastgroup
        if kind == 'word':
            following = code[match.end():]
            kind = ('keyword' if value in keywords else
                    'constant' if value in {'True', 'False', 'None'} else
                    'type' if previous_word in {'struct', 'trait'} or value[0].isupper() else
                    'call' if previous_word == 'def' or re.match(r'\s*[\[(]', following) else
                    'parameter' if re.match(r'\s*:(?!:)', following) else None)
            previous_word = value
        elif kind not in {'comment'}:
            previous_word = None
        escaped = html.escape(value, quote=False)
        css = {'keyword': 'mk', 'type': 'mt', 'comment': 'mc',
               'string': 'ms', 'number': 'mn', 'constant': 'mn',
               'decorator': 'md', 'call': 'mf', 'parameter': 'mp',
               'operator': 'mo'}.get(kind)
        # Short phrasing tags keep static highlighting small enough for Git.
        # The reader resets their font weight; color supplies the emphasis.
        out.append(f'<b class="{css}">{escaped}</b>' if css else escaped)
        cursor = match.end()
    out.append(html.escape(code[cursor:], quote=False))
    return ''.join(out)


def annotated_listing(
    sources, *, alias, notes, intro, links, group, anchor, label,
    opening_cell=None, inline_notes=None,
):
    """Render source-exact Mojo fragments with adjacent expandable notes."""
    source = sources[alias]['text']
    groups, output = [], []

    def opening_html(text, cell_id=None, title='GPU enqueue explanation'):
        replacements = {}

        def hold(match):
            token = f'MOJOOPEN{len(replacements)}TOKEN'
            name, value = match[1], match[2]
            if name in {'pink', 'green'}:
                css = {'pink': 'enqueue-pink', 'green': 'enqueue-green'}[name]
                replacements[token] = f'<b class="{css}">{html.escape(value, quote=False)}</b>'
            else:
                replacements[token] = reference(sources, name, value, references)
            return token

        content = re.sub(r'\[\[([a-z-]+)\|([^\]]+)\]\]', hold, text.strip())
        content = html.escape('\n'.join(('# ' + line).rstrip() for line in content.splitlines()),
                              quote=False)
        for token, replacement in replacements.items():
            content = content.replace(token, replacement)
        cell_id = cell_id or f'comment-body-{group}-opening'
        toggle = (f'<button class="comment-toggle" type="button" aria-expanded="false" '
                  f'aria-controls="{cell_id}" aria-label="Expand {html.escape(title, quote=True)}" '
                  'hidden>▶</button>')
        cell = (f'<span class="comment-body enqueue-answer" id="{cell_id}" '
                'data-expanded="false"># \'\'\'\'\n' + content
                + "\n# ''''</span>")
        return toggle, cell

    def note_html(text):
        links = {}

        def hold(match):
            token = f'MOJOGATHERLINK{len(links)}TOKEN'
            links[token] = reference(sources, match[1], match[2], references)
            return token

        text = re.sub(r'\[\[([a-z-]+)\|([^\]]+)\]\]', hold, text.strip())
        result = html.escape('\n'.join(('# ' + line).rstrip() for line in text.splitlines()), quote=False)
        for token, link in links.items():
            result = result.replace(token, link)
        return result

    def fragment(lines, toggle):
        code = '\n'.join(line for _, line in lines)
        ranges = []
        for line, _ in lines:
            if ranges and line == ranges[-1][-1] + 1:
                ranges[-1][-1] = line
            else:
                ranges.append([line, line])
        line_numbers = ','.join(str(a) if a == b else f'{a}-{b}' for a, b in ranges)
        return (f'<span class="mojo-fragment" data-lines="{line_numbers}">'
                + highlighted_mojo(code) + toggle + '</span>\n\n')

    def emit(lines, note):
        while lines and not lines[0][1].strip():
            lines = lines[1:]
        while lines and not lines[-1][1].strip():
            lines = lines[:-1]
        assert lines, 'A Mojo explanation must have a source fragment.'
        number = len(groups) + 1
        group_id = f'comment-body-{group}-{number}'
        toggle = (f'<button class="comment-toggle" type="button" '
                  f'aria-expanded="false" aria-controls="{group_id}" '
                  f'aria-label="Expand Mojo explanation {number}" hidden>▶</button>')
        start = 0
        for i, (_, line) in enumerate(lines):
            cells = (inline_notes or {}).get(line, ())
            if not cells:
                continue
            rendered = [opening_html(text, f'comment-body-{group}-{slug}', title)
                        for slug, title, text in cells]
            output.append(fragment(lines[start:i + 1], ''.join(t for t, _ in rendered)))
            output.extend(cell + '\n\n' for _, cell in rendered)
            start = i + 1
        if start < len(lines):
            output.append(fragment(lines[start:], toggle))
        else:
            output.append(toggle + '\n\n')
        link = source_link(sources, alias, lines[0][0], f'SOURCE · L{lines[0][0]}')
        output.append(f'<span class="comment-body py-comment" '
                      f'id="{group_id}" data-expanded="false">'
                      "# ''''\n# " + link + '\n' + note_html(note)
                      + "\n# ''''\n\n</span>")
        groups.append((lines, note))

    references = links
    for name, occurrence, section_notes in notes:
        remaining = function_lines(source, name, occurrence)
        for boundary, note in section_notes:
            if boundary is None:
                split = len(remaining)
            else:
                markers = boundary.splitlines()
                positions = [i for i in range(len(remaining) - len(markers) + 1)
                             if all(remaining[i + j][1].startswith(marker)
                                    for j, marker in enumerate(markers))]
                assert len(positions) == 1, (name, boundary, positions)
                split = positions[0]
            lines, remaining = remaining[:split], remaining[split:]
            if not groups:
                note = intro + '\n' + note
            emit(lines, note)
        assert not remaining, (name, 'unexplained trailing source')

    title = source_link(sources, alias, 1, sources[alias]['path'])
    header_toggle, cell = opening_html(opening_cell) if opening_cell else ('', '')
    return (f'<pre class="mojo-source unified-source" id="{anchor}">'
            '<code class="language-mojo"><span class="py-comment"># ' + title
            + '\n# ' + html.escape(label) + ' · expand ▶ beside the relevant code.'
            + header_toggle + '</span>\n\n'
            + (cell + '\n\n' if cell else '') + ''.join(output)
            + '</code></pre>')


def kernel_listing(sources):
    return annotated_listing(
        sources, alias=ALIAS, notes=NOTES, intro=INTRO, links=LINKS,
        group='mojo', anchor='mojo-gather-kernel', label='Gather implementation',
    )
