"""Explain the configured RMSNorm constructor inside the RMSNorm lesson."""
import html
import re
from pathlib import Path

from catalog import resolve
from gather_pipeline import embedded_script


REFERENCES = {
    'factory': ('llama', '            create_norm = functools.partial('),
    'branch': ('llama', '        if config.norm_method == "rms_norm":'),
    'missing-epsilon': ('llama', '                    "rms_norm_eps cannot be None for model that uses RMSNorm."'),
    'attention-argument': ('llama', '                attention_norm=create_norm(),'),
    'mlp-argument': ('llama', '                mlp_norm=create_norm(),'),
    'final-argument': ('llama', '            norm=create_norm(),'),
    'layer-count': ('llama', '            for i in range(config.num_hidden_layers)'),
    'init': ('norm', '    def __init__('),
    'weight': ('norm', '        self.weight = Weight('),
    'policy': ('norm', '        self.multiply_before_cast = multiply_before_cast'),
    'block-storage': ('transformer', '        self.input_layernorm = attention_norm'),
    'block-call': ('transformer', '            self.input_layernorm(x),'),
    'norm-call': ('norm', '    def __call__('),
    'graph-call': ('norm', '        return ops.rms_norm('),
    'gamma-values': ('nn_layer', '                self._weight_values[full_weight_name] = data'),
    'epsilon': ('config', '            rms_norm_eps = huggingface_config.rms_norm_eps'),
    'norm-dtype': ('config', '        if "layers.0.input_layernorm.weight" in normalized_state_dict:'),
}


def body(sources, md):
    text = Path(__file__).with_suffix('.md').read_text()
    links = {}

    def link(match):
        alias, needle = REFERENCES[match[1]]
        line = resolve(sources, alias, needle)['line']
        key = f'RMSNORMFACTORYREF{len(links)}END'
        title = html.escape(f'{sources[alias]["path"]}:{line}', quote=True)
        links[key] = (
            f'<a class="source-link" href="../sources.html?file={alias}&amp;line={line}" '
            f'data-source="{alias}" data-line="{line}" title="{title}">{html.escape(match[2])}</a>'
        )
        return key

    text = re.sub(r'\[\[([a-z-]+)\|([^\n]*?)\]\]', link, text)
    assert '[[' not in text, 'unresolved RMSNorm factory marker'
    rendered = md(text)
    for key, value in links.items():
        rendered = rendered.replace(key, value)
    rendered = rendered.replace('<table>', '<div class="kernel-table-scroll"><table>').replace('</table>', '</table></div>')
    return '<article id="rmsnorm-factory-body" class="kernel-reference">' + rendered + '</article>'


def cell():
    return '''<details class="kernel-step" id="rmsnorm-norm-factory" open>
<summary>Expand attention_norm=create_norm() · factory → module → attention</summary>
<div id="rmsnorm-factory-content"></div>
<noscript><p>create_norm() constructs a fresh RMSNorm(config.hidden_size, config.norm_dtype or config.dtype, config.rms_norm_eps, multiply_before_cast=False). TransformerBlock stores it as input_layernorm; normalization runs later on the input activations.</p></noscript>
<script src="rmsnorm_factory_content.js"></script>
</details>'''


def content_script(sources, md):
    return embedded_script(body(sources, md), 'rmsnorm-factory-content') + '''
(function () {
  'use strict';
  const root = document.getElementById('rmsnorm-norm-factory');
  if (!root) return;
  function reveal() {
    if (location.hash !== '#rmsnorm-norm-factory') return;
    root.open = true;
    root.scrollIntoView({block: 'start'});
  }
  reveal();
  window.addEventListener('hashchange', reveal);
  document.addEventListener('click', function (event) {
    const link = event.target.closest('a[href="#rmsnorm-norm-factory"]');
    if (link && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
      root.open = true;
      root.scrollIntoView({block: 'start'});
    }
  });
})();
'''
