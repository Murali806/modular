**SOURCE · model construction.** `attention_norm=create_norm()` constructs the
module that a decoder block will use before attention. Follow the expression in
three steps: bind the constructor arguments, create an instance, then pass that
instance to `TransformerBlock`. The examples use Llama 2 7B's 4096-channel width.

### 1 · Expand create_norm: a configured constructor

[[branch|The Llama builder selects the RMSNorm branch]] when
`config.norm_method == "rms_norm"`. [[factory|It defines create_norm using functools.partial]]:

```python
create_norm = functools.partial(
    RMSNorm,
    config.hidden_size,
    config.norm_dtype or config.dtype,
    config.rms_norm_eps,
    multiply_before_cast=False,
)
```

`partial` retains the callable `RMSNorm` and these arguments for a later call.
The assignment creates a callable factory; calling `create_norm()` invokes the
class with the retained arguments. No arguments appear inside `create_norm()`
because this factory already supplies the required constructor parameters.

```text
create_norm                       callable factory on the host
│
├─ callable                      RMSNorm
├─ bound positional argument 0   config.hidden_size
├─ bound positional argument 1   config.norm_dtype or config.dtype
├─ bound positional argument 2   config.rms_norm_eps
└─ bound keyword argument        multiply_before_cast=False
                │ create_norm()
                ▼
RMSNorm(hidden_size, norm_dtype, rms_norm_eps, multiply_before_cast=False)
                │ class construction calls RMSNorm.__init__
                ▼
a new RMSNorm module instance
```

**Illustrative configuration:** `hidden_size=4096`, `norm_dtype=None`,
`dtype=BF16`, `rms_norm_eps=1e-5` produces the equivalent call below. These are
reading examples, not a dump of the running process's configuration.

```python
attention_norm_instance = RMSNorm(
    4096,
    DType.bfloat16,
    1e-5,
    multiply_before_cast=False,
)
```

| Constructor parameter | Where the value comes from | Effect |
|---|---|---|
| `dim` | `config.hidden_size`; 4096 here | Declares one gamma value per hidden channel. |
| `dtype` | `config.norm_dtype or config.dtype` | Uses the resolved norm dtype when present, otherwise the model dtype. |
| `eps` | `config.rms_norm_eps` | Sets the stability constant in inverse RMS. The explicit value overrides the constructor's `1e-6` default. |
| `weight_offset` | Omitted from the factory; defaults to `0.0` | Llama scales by gamma without adding a constant to gamma. |
| `multiply_before_cast` | Explicitly bound to `False` | Selects Llama's cast-then-gamma-multiply convention, overriding the class default `True`. |

**SOURCE:** [[init|RMSNorm.__init__ defines the parameters and defaults]];
[[norm-dtype|configuration resolves the norm dtype from available weights]];
[[epsilon|epsilon comes from the Hugging Face model configuration]].
[[missing-epsilon|The RMSNorm branch rejects a missing epsilon]].

### 2 · What does the new instance contain?

[[weight|RMSNorm.__init__ declares its gamma weight]] and
[[policy|stores the dimension, dtype, epsilon and numerical policy]]. With the
illustrative configuration above, think of the result as:

```text
attention_norm_instance : RMSNorm          Python module object
│
├─ weight : Weight
│  ├─ name = "weight"                      initially local to this module
│  ├─ shape = [4096]                       gamma's declared shape
│  ├─ dtype = BF16                         example resolved norm dtype
│  └─ device = DeviceRef.CPU()             declaration's initial placement
├─ dim = 4096
├─ dtype = BF16
├─ eps = 1e-5
├─ weight_offset = 0.0
└─ multiply_before_cast = False
```

This object supplies the layer's configuration and weight declaration. The
trained gamma values arrive through the separate weight-loading path:
[[gamma-values|load_state_dict retains the matching concrete weight data]].
`create_norm()` does not download a checkpoint, read a weight shard, copy gamma
to GPU memory or normalize token activations.

### 3 · Expand attention_norm=create_norm(): pass the instance into the block

[[attention-argument|The expression is a keyword argument to TransformerBlock]].
Python evaluates its right-hand side first, then passes the resulting object.
The following is an explanatory expansion of that one argument:

```python
attention_norm_instance = create_norm()

block = TransformerBlock(
    attention=attention_instance,
    mlp=mlp_instance,
    attention_norm=attention_norm_instance,
    mlp_norm=create_norm(),
    residual_multiplier=config.residual_multiplier,
)
```

The explanatory `attention_instance` and `mlp_instance` names stand for the
attention/MLP constructions in the original call. The implementation stores the
norm through [[block-storage|self.input_layernorm = attention_norm]].

```text
Llama3.__init__
└─ create_norm() → new RMSNorm instance A
   └─ TransformerBlock(..., attention_norm=A, ...)
      └─ block.input_layernorm ───────────► instance A

attention_norm       name of the constructor argument
input_layernorm      attribute that retains the same module object
weight              that module's gamma declaration
```

The block retains the module itself. It can later call the module with an
activation tensor; this argument is not a file handle or a normalized tensor.

### 4 · Each call creates a separate norm

[[layer-count|The builder constructs one block for each configured layer]].
For Llama 2 7B, each of 32 blocks gets an
[[attention-argument|attention_norm=create_norm()]] and an
[[mlp-argument|mlp_norm=create_norm()]]. [[final-argument|The model also constructs one final norm]].

```text
One configured factory: create_norm
│
├─ block 0: first call  → RMSNorm A0 → input_layernorm
│           second call → RMSNorm F0 → post_attention_layernorm
├─ block 1: first call  → RMSNorm A1 → input_layernorm
│           second call → RMSNorm F1 → post_attention_layernorm
│           ...
├─ block 31:            → RMSNorm A31 and F31
└─ final call           → RMSNorm Final

32 × 2 + 1 = 65 modules, each with its own gamma declaration.
Same constructor settings do not make these the same module or weight.
```

Once named in the model, the attention norms correspond to weights such as
`layers.0.input_layernorm.weight` and `layers.1.input_layernorm.weight` in the
normalized weight registry. [[gamma-values|Weight loading assigns the full names and associates each declaration with its trained values]].

### 5 · Where is normalization performed?

[[block-call|TransformerBlock.__call__ supplies x to self.input_layernorm]]
before passing the result to attention:

```text
Model construction                     Graph construction / later execution
──────────────────                     ────────────────────────────────────
create_norm() → RMSNorm A               x[T,4096]
                │                         │
block.input_layernorm ────────────────► A(x)
                                          │ normalized TensorValue
                                          ▼
                                     self_attn(..., normalized_x, ...)

RMSNorm output shape = input shape:
  512-token prefill: [512,4096] → [512,4096]
  one-token decode: [1,4096]   → [1,4096]
```

During graph tracing, [[norm-call|RMSNorm.__call__ checks the channel width, casts/transfers the symbolic gamma as needed]], then
[[graph-call|records ops.rms_norm(x, weight, eps, ...) in the graph]]. Later,
compiled execution computes the normalized values using the supplied activation
and retained gamma buffers. The factory does not need to construct a new norm
for every token or request.

Read the <a href="#rmsnorm-stack-startup">object/weight phase</a>,
<a href="#rmsnorm-stack-trace">graph phase</a>, and
<a href="#step-1">RMSNorm graph operation</a> in the complete walkthrough below.
