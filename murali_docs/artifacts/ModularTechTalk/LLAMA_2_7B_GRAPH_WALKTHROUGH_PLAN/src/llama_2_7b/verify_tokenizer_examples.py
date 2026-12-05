#!/usr/bin/env python3
"""Reproduce small tokenizer examples with local assets; no MAX/model execution.

Requires Transformers 4.50.0, Tokenizers 0.21.4, NumPy 2.2.6 and Jinja2 3.1.6 in an isolated
environment. Downloads are separate: --assets points at the four recorded
checkpoint JSON files. --output writes a small evidence ledger.
"""
import argparse
import ast
import asyncio
from collections import Counter
import copy
from functools import cached_property, partial
import hashlib
import importlib
import json
import logging
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace, ModuleType
from typing import Protocol, runtime_checkable

import numpy as np
import jinja2
import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from transformers.utils import cached_file

from catalog import REPO, REVISION

ASSET_REVISION = '8efe6c9b93655b934e27bd9981e3ec13e55aee9d'
ASSET_BASE = f'https://huggingface.co/NousResearch/Llama-2-7b-hf/resolve/{ASSET_REVISION}/'
ASSETS = {
    'tokenizer_config.json': '37951d5a1e0c6a77f88c61f79972f17e889b62258aadff4c61eacd3fb567fe72',
    'special_tokens_map.json': '2ea88203b955648951a454e73a73967ff77ba4e79ae8ceb4400d4ab2cb040777',
    'config.json': '3c66a81e29ce617a74ff2e4055e7fb275b5c9457103864745693fbce59b368a2',
    'tokenizer.json': 'f7b50bcf6d6672eade5e43514d48e9c1e4e63a56aef7b14acdaca94ce93436f7',
}
TEMPLATE = "{{ bos_token }}[INST] {{ messages[0]['content'] }} [/INST]"


def load_bodies(path, names, namespace):
    text = subprocess.check_output(['git', 'show', f'{REVISION}:{path}'], cwd=REPO).decode()
    tree = ast.parse(text)
    selected, segments = [], {}
    for node in tree.body:
        name = getattr(node, 'name', None)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], 'id', None)
        if name not in names:
            continue
        segments[name] = hashlib.sha256(ast.get_source_segment(text, node).encode()).hexdigest()
        node = copy.deepcopy(node)
        if name == 'TextTokenizer':
            # Omit only the MAX interface inheritance; preserve every method body.
            node.bases = []
        selected.append(node)
    assert set(segments) == set(names)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *selected], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), path, 'exec'), namespace)
    return dict(path=path, sha256=hashlib.sha256(text.encode()).hexdigest(), bodies=segments)


class InputError(Exception):
    pass


class PromptTooLongError(Exception):
    pass


class EOSTracker:
    """Only records constructor arguments; not a MAX generation implementation."""
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def config(hf_config, generation_eos=2, tokenizer_impl=None):
    return SimpleNamespace(
        tokenizer_impl=tokenizer_impl, draft_model=None,
        model=SimpleNamespace(huggingface_config=SimpleNamespace(**hf_config),
                              generation_config=SimpleNamespace(eos_token_id=generation_eos)))


async def examples(folder):
    assert transformers.__version__ == '4.50.0'
    assert tokenizers.__version__ == '0.21.4'
    assert np.__version__ == '2.2.6'
    assert jinja2.__version__ == '3.1.6'
    assets = {}
    for name, expected in ASSETS.items():
        data = (folder/name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected, name
        assets[name] = dict(url=ASSET_BASE+name, bytes=len(data), sha256=expected)
    hf_config = json.loads((folder/'config.json').read_text())
    ns = dict(np=np, asyncio=asyncio, partial=partial, cached_property=cached_property,
              Counter=Counter, AutoTokenizer=AutoTokenizer, PreTrainedTokenizerBase=PreTrainedTokenizerBase,
              logger=logging.getLogger('tokenizer-example'), json=json, hashlib=hashlib,
              importlib=importlib, Path=Path, Protocol=Protocol, runtime_checkable=runtime_checkable,
              cached_file=cached_file, InputError=InputError, PromptTooLongError=PromptTooLongError,
              EOSTracker=EOSTracker)
    sources = [load_bodies('max/python/max/pipelines/lib/_chat_encoder.py',
                          ['_ENCODE_SECTIONS', 'ChatEncoder', '_why_not_eligible', 'load_chat_encoder'], ns),
               load_bodies('max/python/max/pipelines/lib/tokenizer.py',
                          ['max_tokens_to_generate', 'run_with_default_executor', 'replace_unpaired_surrogates',
                           '_encode_with', '_render_custom_chat_template', '_as_token_id_set',
                           'resolve_eos_token_ids', 'resolve_token_id_bound', 'checked_token_ids',
                           'build_eos_tracker_for_request', '_handle_decode_overflow', 'TextTokenizer'], ns)]
    Wrapper = ns['TextTokenizer']
    normal = Wrapper(str(folder), config(hf_config), max_length=4096, trust_remote_code=False)
    delegate = normal.delegate
    default = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    assert type(delegate).__name__ == 'LlamaTokenizerFast' and len(delegate) == 32000
    assert normal.max_length == delegate.model_max_length == 4096
    assert default.model_max_length == 1000000000000000019884624838656
    assert default.chat_template is None and normal._chat_encoder is None
    text_cases = []
    for text, special, expected in [('Hello',False,[15043]), ('Hello',True,[1,15043]),
                                   ('Hello world',False,[15043,3186]), ('Hello world',True,[1,15043,3186])]:
        ids = (await normal.encode(text, add_special_tokens=special)).tolist()
        assert ids == expected
        text_cases.append(dict(text=text, add_special_tokens=special, ids=ids,
                               pieces=delegate.convert_ids_to_tokens(ids)))
    templated = Wrapper(str(folder), config(hf_config), max_length=4096, chat_template=TEMPLATE)
    message = SimpleNamespace(flatten_content=lambda: {'role':'user','content':'Hello'})
    rendered = templated.apply_chat_template([message], tools=None)
    assert rendered == '<s>[INST] Hello [/INST]'
    chat_ids = (await templated._encode_chat_prompt(rendered)).tolist()
    duplicate = delegate.encode(rendered, add_special_tokens=True)
    assert chat_ids[0] == 1 and chat_ids.count(1) == 1
    assert duplicate[:2] == [1,1]
    limits = []
    for maximum, prompt, requested, expected in [(4096,512,128,128),(4096,4000,256,96),
                                               (2048,512,2000,1536),(4096,4096,None,0)]:
        result = ns['max_tokens_to_generate'](prompt,maximum,requested)
        assert result == expected
        limits.append(dict(max_length=maximum,prompt_tokens=prompt,max_new_tokens=requested,
                           generation_budget=result,context_max_length=prompt+result))
    limited = Wrapper(str(folder),config(hf_config),max_length=2)
    try:
        await limited.encode('Hello world')
    except PromptTooLongError:
        rejected = dict(max_length=2,prompt_tokens=3,error='PromptTooLongError',truncated=False)
    else:
        raise AssertionError('Oversized prompt was not rejected')
    bounds = []
    for ids, accepted in [([0,1,31999],True),([-1],False),([32000],False)]:
        try:
            result = (await normal.encode(ids)).tolist()
            assert accepted and result == ids
        except InputError:
            assert not accepted
        bounds.append(dict(ids=ids,accepted=accepted))
    eos = ns['resolve_eos_token_ids'](delegate.eos_token_id,config(hf_config))
    extra_eos = ns['resolve_eos_token_ids'](delegate.eos_token_id,config(hf_config,generation_eos=[2,13]))
    assert eos == {2} and extra_eos == {2,13}
    params = SimpleNamespace(ignore_eos=True,stop_token_ids=None,stop=None)
    tracker = await normal.create_eos_tracker(SimpleNamespace(sampling_params=params))
    assert tracker.eos_token_ids == set()
    assert delegate.decode([2],skip_special_tokens=False) == '</s>'
    assert delegate.decode([2],skip_special_tokens=True) == ''
    assert delegate.decode([13]) == '\n'
    fixed = Wrapper(str(folder),config(hf_config),max_length=4096,enable_llama_whitespace_fix=True)
    assert normal._enable_llama_whitespace_fix is False and fixed._enable_llama_whitespace_fix is True
    assert fixed._llama_whitespace_fix_dummy_token_id == 33
    before, after = await normal.decode([350]), await fixed.decode([350])
    assert before == 'B' and after == ' B'

    # Controlled compatible fixture: the loaded backend's canonical JSON.
    # It is distinct from the downloaded checkpoint JSON and is never committed.
    fixture = folder/'compatible-fixture'; fixture.mkdir(exist_ok=True)
    canonical = delegate.backend_tokenizer.to_str().encode()
    (fixture/'tokenizer.json').write_bytes(canonical)
    canonical_hash = hashlib.sha256(canonical).hexdigest()
    class Encoder:
        def tokenizer_json_sha256(self):
            return canonical_hash
        def encode(self,text):
            ids=delegate.encode(text,add_special_tokens=False)
            return struct.pack('<'+'I'*len(ids),*ids)
    class WrongHash(Encoder):
        def tokenizer_json_sha256(self):
            return '0'*64
    module=ModuleType('tokenizer_example_encoder'); module.Encoder=Encoder; module.WrongHash=WrongHash
    sys.modules[module.__name__]=module
    loader=ns['load_chat_encoder']; why=ns['_why_not_eligible']
    assert loader(None,delegate,str(folder),None) is None
    assert loader('missing_example:Encoder',delegate,str(folder),None) is None
    assert why(Encoder(),delegate,str(fixture),None) is None
    active=loader('tokenizer_example_encoder:Encoder',delegate,str(fixture),None)
    assert active is not None
    assert (ns['_encode_with'](active,'Hello world')).tolist() == [15043,3186]
    assert loader('tokenizer_example_encoder:WrongHash',delegate,str(fixture),None) is None
    class OriginalHash(Encoder):
        def tokenizer_json_sha256(self):
            return ASSETS['tokenizer.json']
    original_reason=why(OriginalHash(),delegate,str(folder),None)
    assert original_reason == 'the HuggingFace tokenizer does not encode as its tokenizer.json'
    saved=json.loads((folder/'tokenizer.json').read_text())
    loaded=json.loads(delegate.backend_tokenizer.to_str())
    differing=[key for key in ns['_ENCODE_SECTIONS'] if loaded.get(key)!=saved.get(key)]
    assert differing == ['model']
    return dict(result='PASS',evidence='CPU-RUN',source_revision=REVISION,
                asset_revision=ASSET_REVISION,model_mirror='NousResearch/Llama-2-7b-hf',
                versions=dict(transformers=transformers.__version__,tokenizers=tokenizers.__version__,numpy=np.__version__,jinja2=jinja2.__version__),
                assets=assets,source_bodies=sources,
                startup=dict(delegate_class=type(delegate).__name__,vocab_size=len(delegate),bos_token_id=1,eos_token_id=2,
                             model_max_length_metadata=default.model_max_length,model_position_limit=hf_config['max_position_embeddings'],
                             caller_max_length=4096,effective_max_length=normal.max_length,checkpoint_chat_template=default.chat_template),
                text_cases=text_cases,chat=dict(template=TEMPLATE,rendered=rendered,ids=chat_ids,
                                              duplicate_bos_ids=duplicate,scope='Single user-turn formatting demonstration'),
                limits=limits,oversized_prompt=rejected,bounds=bounds,
                whitespace=dict(id=350,ordinary=before,with_fix=after,dummy_token_id=33,dummy_decoded=delegate.decode([33])),
                eos=dict(default_ids=sorted(eos),illustrative_newline_policy_ids=sorted(extra_eos),
                         ignore_eos_ids=sorted(tracker.eos_token_ids),decode_eos_visible='</s>',decode_eos_skipped=''),
                encoder=dict(unset=None,missing=None,compatible_fixture_selected=True,
                             fixture_sha256=canonical_hash,fixture_ids=[15043,3186],wrong_hash_selected=False,
                             original_mirror_reason=original_reason,original_mirror_differing_sections=differing),
                limits_of_run='Local tokenizer and unchanged MAX helper bodies only. MAX interface inheritance omitted; exceptions/EOSTracker use stand-ins. No native engine, model weights, inference, performance measurement or remote encoder was run.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=asyncio.run(examples(args.assets.resolve()))
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(result=report['result'],delegate=report['startup']['delegate_class'],
                          text_cases=len(report['text_cases']),limit_cases=len(report['limits']),
                          output=str(args.output))))


if __name__ == '__main__':
    main()
