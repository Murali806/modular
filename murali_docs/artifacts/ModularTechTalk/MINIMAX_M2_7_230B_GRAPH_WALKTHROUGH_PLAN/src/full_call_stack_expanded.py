"""Expand the lifecycle at its real calls, with source-linked control-flow steps.

The authoring catalog selects routines deliberately. We read statements from
the source instead of reconstructing their code. Comments explain the selected
MiniMax case; source guards remain visible as guards, not asserted execution.
"""
import ast
import json
import re
from deep_build import HERE, ROOT, BASE, FILES, parse_outline, comments_from, prose


def walk(node):
    yield node
    for child in node['children']:
        yield from walk(child)


def find(root, target):
    ident, _, needle = target.partition('::')
    base = next((n for n in walk(root) if n['ident'] == ident), None)
    if base is None:
        raise ValueError(f'Missing expansion parent {ident}')
    if needle:
        hits = [n for n in walk(base) if needle in n['label']]
        if not hits:
            raise ValueError(f'Missing callee location {target}')
        return hits[0]
    return base


def node(label, *, alias=None, line=None):
    item = dict(label=label, ident='', children=[])
    if alias:
        item.update(source_alias=alias, source_line=line)
    return item


def sentence(text):
    text = re.sub(r'\s+', ' ', text.strip())
    # Source text remains visible at the linked exact line. The tree shows one
    # operation/control statement, not its entire multiline argument list.
    if len(text) > 220:
        text = text[:217] + '…'
    if re.search(r'enqueue_function|enqueue_kernel', text):
        kind = '{GPU:SUBMIT GPU ENTRY}'
    elif re.search(r'barrier|wait_group|wait_all|commit_group|fence|acquire_wait|publish_peer|producer_acquire|consumer_wait|consumer_release|producer_commit', text):
        kind = '{SYNC:ORDER / SYNCHRONIZE}'
    elif re.search(r'enqueue_create_buffer|enqueue_copy|external_memory|stack_allocation|allocate|createOutputStorage', text):
        kind = '{MEM:STORAGE / VIEW}'
    elif re.match(r'(?:comptime )?(?:if |elif |else:|match |case |while )', text):
        kind = 'Guard'
    elif re.match(r'(?:comptime )?for ', text):
        kind = 'Loop'
    elif re.match(r'(?:async )?def ', text):
        kind = 'Callback definition'
    elif text.startswith('return'):
        kind = 'Return'
    elif text.startswith(('raise ', 'assert ', 'comptime assert')):
        kind = 'Check'
    elif re.match(r'(?:var |comptime )?[\w.\[\], :]+=', text):
        kind = 'Set / derive'
    else:
        kind = 'Step'
    return kind+' · `'+text.replace('`', "'")+'`'


def python_body(text, qualified):
    tree = ast.parse(text)
    current = tree
    for name in qualified.split('.'):
        current = next(n for n in current.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name)
    lines = text.splitlines()
    def one(stmt):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return None
        start = stmt.lineno
        child_lists = []
        if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.FunctionDef, ast.AsyncFunctionDef)):
            child_lists.append(stmt.body)
            end = stmt.body[0].lineno-1 if stmt.body else stmt.end_lineno
        elif isinstance(stmt, ast.Match):
            end = start
        else:
            end = stmt.end_lineno
        label = sentence('\n'.join(lines[start-1:end]))
        out = dict(label=label, ident='', children=[], source_line=start)
        for block in child_lists:
            out['children'].extend(n for s in block if (n := one(s)) is not None)
        if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try)) and stmt.orelse:
            alt=node('Guard · `else`')
            alt['children']=[n for s in stmt.orelse if (n:=one(s)) is not None]
            out['children'].append(alt)
        if isinstance(stmt, ast.Match):
            for case in stmt.cases:
                alt=node('Guard · `case '+ast.unparse(case.pattern)+'`')
                alt['children']=[n for s in case.body if (n:=one(s)) is not None]
                out['children'].append(alt)
        if isinstance(stmt, ast.Try):
            for handler in stmt.handlers:
                alt=node('Guard · exception '+(ast.unparse(handler.type) if handler.type else 'handler'))
                alt['children']=[n for s in handler.body if (n:=one(s)) is not None]
                out['children'].append(alt)
            if stmt.finalbody:
                alt=node('Finally · release/cleanup path')
                alt['children']=[n for s in stmt.finalbody if (n:=one(s)) is not None]
                out['children'].append(alt)
        return out
    return current.lineno,[n for s in current.body if (n:=one(s)) is not None]


def mojo_body(text, qualified):
    lines=text.splitlines()
    qualified, _, exact_line = qualified.partition('@')
    scopes=qualified.split('.')
    lo,hi,level=0,len(lines),-1
    for part in scopes:
        matches=[i for i in range(lo,hi) if re.match(r'\s*(?:def|struct|class)\s+'+re.escape(part)+r'(?=[\[(: ])',lines[i])]
        if exact_line and part == scopes[-1]:
            matches=[i for i in matches if i+1 == int(exact_line)]
        if len(matches)!=1:
            raise ValueError(f'Expected one Mojo definition {qualified}, found {len(matches)} in scope')
        lo=matches[0]
        level=len(lines[lo])-len(lines[lo].lstrip())
        signature_end=next(i for i in range(lo,hi) if lines[i].rstrip().endswith(':'))
        hi=next((i for i in range(signature_end+1,hi)
                 if lines[i].strip() and not lines[i].lstrip().startswith(('#','@'))
                 and len(lines[i])-len(lines[i].lstrip())<=level),hi)
    signature_end=next(i for i in range(lo,hi) if lines[i].rstrip().endswith(':'))
    statements=[]; buf=[]; start=0; indent=0; balance=0; triple=False
    for i in range(signature_end+1,hi):
        raw=lines[i]; stripped=raw.strip()
        if '"""' in stripped:
            if stripped.count('"""')%2: triple=not triple
            continue
        if triple or not stripped or stripped.startswith(('#','@')):
            continue
        if not buf:
            start=i+1;indent=len(raw)-len(raw.lstrip())
        buf.append(stripped)
        clean=re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', '', stripped.split('#',1)[0])
        balance+=sum(clean.count(x) for x in '([{')-sum(clean.count(x) for x in ')]}')
        if balance<=0:
            statements.append((indent,start,' '.join(buf)));buf=[];balance=0
    root=node('');stack=[(-1,root)]
    for indent,line,stmt in statements:
        while stack[-1][0]>=indent:stack.pop()
        child=node(sentence(stmt));child['source_line']=line
        stack[-1][1]['children'].append(child)
        stack.append((indent,child))
    return lo+1,root['children']


def expand(root, comments):
    # Hand-authored teaching branches explain ownership, values and selected
    # path before the source's exact control flow is expanded below them.
    raw=(HERE/'full_call_stack_expansions.tree').read_text()
    for part in re.split(r'^@@ ',raw,flags=re.M)[1:]:
        target,body=part.split('\n',1)
        find(root,target.strip())['children'].extend(parse_outline(body)['children'])
    for ident,notes in comments_from(HERE/'full_call_stack_expansions.md').items():
        comments.setdefault(ident,[]).extend(notes)
    specs=json.loads((HERE/'full_call_stack_routines.json').read_text())
    audit=[]
    for spec in specs:
        alias=spec['file']; text=(ROOT/FILES[alias]).read_text()
        fn=python_body if FILES[alias].endswith('.py') else mojo_body
        line,children=fn(text,spec['routine'])
        item=node(spec['title'],alias=alias,line=line)
        item['ident']=spec['id'];item['children']=children
        for child in walk(item):
            if 'source_line' in child:child['source_alias']=alias
        find(root,spec['under'])['children'].append(item)
        comments.setdefault(spec['id'],[]).append(('Watch · '+spec['watch_title'],prose(spec['watch'])))
        audit.append(dict(id=spec['id'],file=FILES[alias],routine=spec['routine'],line=line,statements=len(list(walk(item)))-1))
    (BASE/'evidence/expanded_routine_inventory.json').write_text(json.dumps(audit,indent=2)+'\n')
