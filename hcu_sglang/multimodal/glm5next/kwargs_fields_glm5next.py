# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
import builtins
from contextlib import nullcontext
from dataclasses import dataclass
from functools import reduce
from inspect import Parameter, getsource, isfunction, signature, unwrap
from symtable import symtable
from textwrap import dedent
from types import ModuleType
from typing import NamedTuple


_POSITIONAL_KINDS = (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
_KEYWORD_KINDS = (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)


def _keyword_parameters(function):
    return {
        name
        for name, param in signature(function).parameters.items()
        if param.kind in _KEYWORD_KINDS
    }


def _target_names(target):
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_target_names(item) for item in target.elts))
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return set()


def _string_key(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _const_truth(node):
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = _const_truth(node.operand)
        return None if value is None else not value
    if isinstance(node, ast.BoolOp):
        short_circuit = isinstance(node.op, ast.Or)
        unknown = False
        for expr in node.values:
            value = _const_truth(expr)
            if value == short_circuit:
                return value
            unknown |= value is None
        return None if unknown else not short_circuit
    return None


@dataclass(frozen=True)
class _AliasMap:
    shadowed: frozenset[str] = frozenset()
    removed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _LocalMap:
    keys: frozenset[str] = frozenset()


@dataclass(frozen=True, eq=False)
class _DictCellRef:
    pass


@dataclass(frozen=True)
class _KeysView:
    mapping: object


@dataclass(frozen=True)
class _Context:
    value: object


@dataclass(frozen=True)
class _SequenceVal:
    items: tuple


@dataclass(frozen=True)
class _ClassRef:
    cls: type
    instance: bool = False


@dataclass(frozen=True)
class _SuperRef:
    start: type
    receiver: type


@dataclass(frozen=True)
class _BoolVal:
    truth: bool


class _Method(NamedTuple):
    function: object
    owner: object = None
    receiver: object = None
    class_receiver: bool = False


@dataclass(eq=False)
class _CallableRef:
    method: _Method = None
    local_def: object = None
    scope: object = None
    closure_env: dict = None
    defaults: dict = None
    explicit_receiver: int = 0
    bound_alias: object = None
    bound_attr: str = None
    special: object = None


@dataclass(frozen=True)
class _UnionVal:
    variants: tuple


def _variants(value):
    return value.variants if isinstance(value, _UnionVal) else (value,)


def _join_value(left, right):
    if left == right:
        return left
    choices = list(dict.fromkeys((*_variants(left), *_variants(right))))
    for kind, fields in ((_AliasMap, ("shadowed", "removed")), (_LocalMap, ("keys",))):
        maps = [item for item in choices if isinstance(item, kind)]
        if maps:
            choices = [item for item in choices if not isinstance(item, kind)]
            choices.append(
                kind(
                    *(
                        frozenset.intersection(*(getattr(item, field) for item in maps))
                        for field in fields
                    )
                )
            )
    return choices[0] if len(choices) == 1 else _UnionVal(tuple(choices))


class _State(dict):
    def __init__(self, values=(), *, store=None):
        super().__init__(values)
        self.store = {} if store is None else store

    def copy(self):
        return _State(self, store=self.store.copy())

    def replace(self, state):
        if state is self:
            return
        self.clear()
        self.update(state)
        if self.store is not state.store:
            self.store.clear()
            self.store.update(state.store)

    def allocate(self, payload):
        cell = _DictCellRef()
        self.store[cell] = payload
        return cell

    def payload(self, value):
        return reduce(
            _join_value,
            (
                self.store.get(item) if isinstance(item, _DictCellRef) else item
                for item in _variants(value)
            ),
        )

    def write(self, target, operation):
        choices = _variants(target)
        for cell in choices:
            if isinstance(cell, _DictCellRef):
                old = self.store[cell]
                updated = operation(old)
                self.store[cell] = (
                    updated if len(choices) == 1 else _join_value(old, updated)
                )

    def freeze(self, value):
        if isinstance(value, _DictCellRef):
            return self.freeze(self.store[value])
        if isinstance(value, _UnionVal):
            return frozenset(self.freeze(item) for item in value.variants)
        if isinstance(value, _SequenceVal):
            return tuple(self.freeze(item) for item in value.items)
        if isinstance(value, _KeysView):
            return (_KeysView, self.freeze(value.mapping))
        if isinstance(value, _Context):
            return (_Context, self.freeze(value.value))
        if isinstance(value, _CallableRef):
            return (
                value.method,
                id(value.local_def),
                value.special,
                value.bound_attr,
                self.freeze(value.bound_alias),
            )
        return value


def _join_env(*states):
    names = set().union(*(state.keys() for state in states))
    store = {}
    for state in states:
        for cell, payload in state.store.items():
            store[cell] = (
                _join_value(store[cell], payload) if cell in store else payload
            )
    return _State(
        {
            name: reduce(_join_value, (state.get(name) for state in states))
            for name in names
        },
        store=store,
    )


def _mask(mapping, keys):
    if isinstance(mapping, _UnionVal):
        return reduce(_join_value, (_mask(item, keys) for item in mapping.variants))
    if isinstance(mapping, _AliasMap):
        return _AliasMap(mapping.shadowed | keys, mapping.removed - keys)
    if isinstance(mapping, _LocalMap):
        return _LocalMap(mapping.keys | keys)
    return None


def _without(mapping, keys):
    if isinstance(mapping, _UnionVal):
        return reduce(_join_value, (_without(item, keys) for item in mapping.variants))
    if isinstance(mapping, _AliasMap):
        return _AliasMap(mapping.shadowed | keys, mapping.removed | keys)
    if isinstance(mapping, _LocalMap):
        return _LocalMap(mapping.keys - keys)
    return None


def _overlay(left, right):
    if isinstance(right, _UnionVal):
        return reduce(_join_value, (_overlay(left, item) for item in right.variants))
    if isinstance(right, _AliasMap):
        if right.removed:
            if isinstance(left, _UnionVal):
                return reduce(
                    _join_value, (_overlay(item, right) for item in left.variants)
                )
            if isinstance(left, _AliasMap):
                restored = right.removed - left.shadowed
                return _AliasMap(
                    right.shadowed - restored, right.removed & left.removed
                )
            if isinstance(left, _LocalMap):
                return _AliasMap(right.shadowed, right.removed - left.keys)
        return right
    if isinstance(right, _LocalMap):
        return _mask(left, right.keys) if left is not None else right
    return left


def _stmt_may_raise(node):
    if isinstance(node, (ast.Raise, ast.Assert, ast.AugAssign, ast.Delete)):
        return True
    if isinstance(node, (ast.If, ast.While)):
        roots = [node.test]
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        roots = [node.iter]
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        return True
    elif hasattr(ast, "Match") and isinstance(node, ast.Match):
        roots = [node.subject]
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        roots = [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]
    elif isinstance(node, ast.ClassDef):
        return True
    else:
        roots = list(ast.iter_child_nodes(node))
    effectful = (
        ast.Call,
        ast.Attribute,
        ast.Subscript,
        ast.BinOp,
        ast.Compare,
        ast.Starred,
    )
    return any(
        isinstance(item, effectful)
        for root in roots
        if isinstance(root, ast.expr)
        for item in ast.walk(root)
    )


def _truth(node, value=None):
    if isinstance(value, _BoolVal):
        return value.truth
    if isinstance(value, _UnionVal):
        values = {_truth(node, item) for item in value.variants}
        return next(iter(values)) if len(values) == 1 else None
    return _const_truth(node)


def _find_method(receiver, name, *, after=None):
    mro = receiver.__mro__
    if after is not None:
        if after not in mro:
            return None
        mro = mro[mro.index(after) + 1 :]
    for owner in mro:
        if name in vars(owner):
            method = vars(owner)[name]
            if isinstance(method, staticmethod):
                return _Method(method.__func__, owner)
            if isinstance(method, classmethod):
                return _Method(method.__func__, owner, receiver, True)
            return _Method(method, owner, receiver)
    return None


def _is_transformers(module):
    return module == "transformers" or module.startswith("transformers.")


def _locals(source, filename, name, fallback):
    try:
        table = next(
            table
            for table in symtable(source, filename, "exec").get_children()
            if table.get_name() == name
        )
        return table.get_locals()
    except (SyntaxError, StopIteration):
        return fallback


def _local_parameters(args):
    groups = (
        (args.posonlyargs, Parameter.POSITIONAL_ONLY),
        (args.args, Parameter.POSITIONAL_OR_KEYWORD),
        ((args.vararg,) if args.vararg else (), Parameter.VAR_POSITIONAL),
        (args.kwonlyargs, Parameter.KEYWORD_ONLY),
        ((args.kwarg,) if args.kwarg else (), Parameter.VAR_KEYWORD),
    )
    return [Parameter(arg.arg, kind) for arguments, kind in groups for arg in arguments]


class _FieldDiscovery:
    def __init__(self, *, config=False, metadata=()):
        self.config = config
        self.metadata = set(metadata)
        self.fields = set()
        self.active = set()
        self.instance_attributes = {}

    def read(self, value, key, env):
        for variant in _variants(value):
            mapping = variant.mapping if isinstance(variant, _KeysView) else variant
            if key is not None and any(
                isinstance(item, _AliasMap) and key not in item.shadowed
                for item in _variants(env.payload(mapping))
            ):
                self.fields.add(key)

    def bind(self, params, args, keywords, unpack, env):
        positional = [param.name for param in params if param.kind in _POSITIONAL_KINDS]
        supplied = set(positional[: len(args)]) | keywords.keys()
        named = {param.name for param in params if param.kind in _KEYWORD_KINDS}
        payload = env.payload(unpack)
        for mapping in _variants(payload):
            if isinstance(mapping, _AliasMap):
                self.fields.update(named - supplied - mapping.shadowed)
        env.update(zip(positional, args))
        env.update((name, value) for name, value in keywords.items() if name in named)
        for param in params:
            if param.kind == Parameter.VAR_KEYWORD:
                keys = frozenset(keywords.keys() - named)
                rest = (
                    _without(payload, frozenset(named))
                    if payload is not None
                    else _LocalMap()
                )
                env[param.name] = env.allocate(_overlay(rest, _LocalMap(keys)))

    @staticmethod
    def call_key(target, args, keywords, unpack, env):
        return (
            target,
            tuple(env.freeze(value) for value in args),
            frozenset((name, env.freeze(value)) for name, value in keywords.items()),
            env.freeze(unpack),
        )

    def visit(self, method, *, env, unpack=None, args=(), keywords=None):
        if method is None or not isfunction(method.function):
            return None
        function = unwrap(method.function)
        if not isfunction(function):
            return None
        keywords = keywords or {}
        target = (function.__code__, method.owner, method.receiver)
        key = self.call_key(target, args, keywords, unpack, env)
        if key in self.active:
            return None
        self.active.add(key)
        try:
            return self.function_body(method, function, args, keywords, unpack, env)
        finally:
            self.active.remove(key)

    def function_body(self, method, function, args, keywords, unpack, caller):
        params = list(signature(function).parameters.values())
        receiver = (
            params.pop(0).name if method.receiver is not None and params else None
        )
        env = _State(store=caller.store)
        if receiver is not None:
            env[receiver] = _ClassRef(
                method.receiver, instance=not method.class_receiver
            )
        self.bind(params, args, keywords, unpack, env)
        if _is_transformers(function.__module__):
            if (
                any(
                    isinstance(item, _AliasMap)
                    for item in _variants(env.payload(unpack))
                )
                and method.receiver is not None
            ):
                self.visit_transformers(method, function.__name__, unpack, env, args)
            elif (
                self.config
                and function.__name__ == "__init__"
                and method.receiver is not None
            ):
                self.visit_transformers(method, "__init__", unpack, env, args)
            return None
        try:
            source = dedent(getsource(function))
            definition = ast.parse(source).body[0]
        except (OSError, TypeError, SyntaxError, IndexError):
            return None
        if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        code = function.__code__
        locals_ = _locals(
            source,
            code.co_filename,
            definition.name,
            code.co_varnames + code.co_cellvars,
        )
        body = _Body(self, method, receiver, function, locals_)
        body.block(definition.body, env)
        return body.returned

    def local_body(self, ref, args, keywords, unpack, closure, caller):
        node = ref.local_def
        key = self.call_key(id(node), args, keywords, unpack, caller)
        if key in self.active:
            return None
        self.active.add(key)
        try:
            params = _local_parameters(node.args)
            parent = ref.scope
            name = "lambda" if isinstance(node, ast.Lambda) else node.name
            locals_ = _locals(
                ast.unparse(node),
                "<loader helper>",
                name,
                tuple(param.name for param in params),
            )
            env = _State(
                ((key, value) for key, value in closure.items() if key not in locals_),
                store=caller.store,
            )
            env.update(ref.defaults)
            self.bind(params, args, keywords, unpack, env)
            receiver = (
                parent.receiver_name if parent.receiver_name not in locals_ else None
            )
            body = _Body(self, parent.method, receiver, parent.function, locals_)
            if isinstance(node, ast.Lambda):
                return body.expr(node.body, env)
            body.block(node.body, env)
            return body.returned
        finally:
            self.active.remove(key)

    def visit_transformers(self, method, name, unpack, env, args):
        cls = method.receiver
        if name == "from_pretrained":
            if self.config:
                self.visit(
                    _find_method(cls, "get_config_dict"),
                    unpack=unpack,
                    args=(None,),
                    env=env,
                )
                self.visit(
                    _find_method(cls, "from_dict"), unpack=unpack, args=(None,), env=env
                )
            else:
                self.visit(
                    _find_method(cls, "_from_pretrained"),
                    unpack=unpack,
                    args=(None, None, None),
                    env=env,
                )
        elif name == "from_dict" and self.config:
            fields = self.metadata.copy()
            if args:
                for part in _variants(env.payload(args[0])):
                    if isinstance(part, _LocalMap):
                        fields.update(part.keys)
            self.visit(
                _find_method(cls, "__init__"),
                unpack=env.allocate(_LocalMap(frozenset(fields))),
                env=env,
            )
            fields.update(self.instance_attributes.get(cls, ()))
            fields.update(
                key
                for base in cls.__mro__
                for key, value in vars(base).items()
                if not key.startswith("_") and not callable(value)
            )
            mapping = getattr(cls, "attribute_map", {})
            fields.update(mapping.get(field, field) for field in fields.copy())
            fields.update(
                alias for alias, target in mapping.items() if target in fields
            )
            for field in fields:
                self.read(unpack, field, env)
        elif name == "_from_pretrained":
            self.visit(_find_method(cls, "__init__"), unpack=unpack, env=env)
        elif name == "__init__":
            self.visit(
                _find_method(cls, "__init__", after=method.owner),
                unpack=unpack,
                env=env,
            )


class _Body:
    def __init__(self, discovery, method, receiver_name, function, locals_):
        self.discovery = discovery
        self.method = method
        self.receiver_name = receiver_name
        self.function = function
        self.locals = locals_
        self.comprehension_bindings = set()
        self.returns = []
        self.exception_states = []

    @property
    def returned(self):
        return reduce(_join_value, self.returns) if self.returns else None

    def lookup(self, name):
        if name in self.locals or name in self.comprehension_bindings:
            return None
        freevars = self.function.__code__.co_freevars
        if name in freevars:
            try:
                return self.function.__closure__[freevars.index(name)].cell_contents
            except ValueError:
                return None
        return self.function.__globals__.get(name, vars(builtins).get(name))

    def block(self, statements, env):
        for node in statements:
            if self.exception_states and _stmt_may_raise(node):
                for states in self.exception_states:
                    states.append(env.copy())
            after, stops = self.statement(node, env)
            env.replace(after)
            if stops:
                return env, True
        return env, False

    def statement(self, node, env):
        if isinstance(node, ast.Assert):
            self.guard(node.test, env, valid=True)
            return env, _const_truth(node.test) is False
        if isinstance(node, ast.If):
            if self.assertion_branch(node.body):
                self.guard(node.test, env, valid=False)
                if _const_truth(node.test) is True:
                    return env, True
                return self.block(node.orelse, env)
            truth = _truth(node.test, self.expr(node.test, env))
            if truth is not None:
                return self.block(node.body if truth else node.orelse, env)
            return self.merge(
                self.block(node.body, env.copy()),
                self.block(node.orelse, env.copy()),
            )
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            return self.loop(node, env)
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                value = self.expr(item.context_expr, env)
                bound = reduce(
                    _join_value,
                    (
                        part.value if isinstance(part, _Context) else None
                        for part in _variants(value)
                    ),
                )
                self.assign(item.optional_vars, bound, env)
            return self.block(node.body, env)
        if isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            return self.try_block(node, env)
        if hasattr(ast, "Match") and isinstance(node, ast.Match):
            return self.match_block(node, env)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            if node.value is not None:
                value = self.expr(node.value, env)
                targets = (
                    node.targets if isinstance(node, ast.Assign) else (node.target,)
                )
                for target in targets:
                    self.assign(target, value, env)
            return env, False
        if isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Subscript):
                self.change_item(node.target, env, rhs=node.value, read=True)
            else:
                target = self.expr(node.target, env)
                value = self.expr(node.value, env)
                if isinstance(node.op, ast.BitOr):
                    env.write(target, lambda old: _overlay(old, env.payload(value)))
                else:
                    self.assign(node.target, None, env)
            return env, False
        if isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    self.change_item(target, env, read=True, remove=True)
                else:
                    self.assign(target, None, env)
        elif isinstance(node, ast.Return):
            self.returns.append(self.expr(node.value, env))
        else:
            self.expr(node, env)
        return env, isinstance(node, (ast.Return, ast.Raise, ast.Break, ast.Continue))

    @staticmethod
    def assertion_branch(statements):
        if len(statements) != 1 or not isinstance(statements[0], ast.Raise):
            return False
        error = statements[0].exc
        error = error.func if isinstance(error, ast.Call) else error
        return isinstance(error, ast.Name) and error.id == "AssertionError"

    def guard(self, node, env, *, valid, present=frozenset()):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self.guard(node.operand, env, valid=not valid, present=present)
        elif isinstance(node, ast.BoolOp):
            facts = set(present)

            def evaluate(expr, state):
                self.guard(expr, state, valid=valid, present=facts)
                facts.update(
                    self.present_facts(expr, isinstance(node.op, ast.And), state)
                )

            self.boolean(node, env, evaluate)
        elif isinstance(node, ast.Compare):
            self.comparison(node, env, valid=valid, present=present)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and self.lookup(node.func.id) is bool
            and len(node.args) == 1
            and not node.keywords
        ):
            self.guard(node.args[0], env, valid=valid, present=present)
        else:
            self.guard_operand(node, env, valid, present, allow_subscript=False)

    def present_facts(self, node, truth, env):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.present_facts(node.operand, not truth, env)
        if isinstance(node, ast.BoolOp) and truth == isinstance(node.op, ast.And):
            return set().union(
                *(self.present_facts(part, truth, env) for part in node.values)
            )
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = node.ops[0]
            key = _string_key(node.left)
            if (
                key is not None
                and isinstance(op, (ast.In, ast.NotIn))
                and truth == isinstance(op, ast.In)
            ):
                target = node.comparators[0]
                if (
                    isinstance(target, ast.Call)
                    and isinstance(target.func, ast.Attribute)
                    and target.func.attr == "keys"
                    and not (target.args or target.keywords)
                ):
                    target = target.func.value
                return {(self.guard_target(target, env), key)}
        return set()

    @staticmethod
    def guard_target(node, env):
        if isinstance(node, ast.Name):
            value = env.get(node.id)
            if isinstance(value, _KeysView):
                value = value.mapping
            if isinstance(value, _DictCellRef):
                return value
        return ast.dump(node)

    @staticmethod
    def merge(*exits):
        surviving = [env for env, stops in exits if not stops]
        return _join_env(*(surviving or [env for env, _ in exits])), not surviving

    def loop(self, node, env):
        local = env.copy()
        if isinstance(node, ast.While):
            if _truth(node.test, self.expr(node.test, local)) is False:
                return self.block(node.orelse, local)
        else:
            iterable = self.expr(node.iter, local)
            elements = []
            for variant in _variants(iterable):
                elements.extend(
                    variant.items if isinstance(variant, _SequenceVal) else (None,)
                )
            if not elements:
                return self.block(node.orelse, local)
            self.assign(node.target, reduce(_join_value, elements), local)
        body, _ = self.block(node.body, local)
        after, _ = self.block(node.orelse, _join_env(env, body))
        return _join_env(env, body, after), False

    def try_block(self, node, env):
        states = []
        pending = len(self.returns)
        self.exception_states.append(states)
        try:
            body, body_stops = self.block(node.body, env.copy())
        finally:
            self.exception_states.pop()
        exits = [(body, True) if body_stops else self.block(node.orelse, body.copy())]
        if states:
            may_env = _join_env(*states)
            for handler in node.handlers:
                local = may_env.copy()
                self.expr(handler.type, local)
                local.pop(handler.name, None)
                after, stops = self.block(handler.body, local)
                after.pop(handler.name, None)
                exits.append((after, stops))
        merged, stops = self.merge(*exits)
        if not node.finalbody:
            return merged, stops
        final_start = len(self.returns)
        all_paths = _join_env(*states, *(state for state, _ in exits))
        final, final_stops = self.block(node.finalbody, all_paths)
        if final_stops:
            del self.returns[pending:final_start]
            return final, True
        after, final_stops = self.block(node.finalbody, merged)
        return after, stops or final_stops

    def match_block(self, node, env):
        subject = self.expr(node.subject, env)
        exits = []
        for case in node.cases:
            local = env.copy()
            for item in ast.walk(case.pattern):
                if isinstance(item, (ast.MatchAs, ast.MatchStar)):
                    local.pop(item.name, None)
                elif isinstance(item, ast.MatchMapping):
                    local.pop(item.rest, None)
            local.update(self.pattern_values(case.pattern, subject, local))
            guard = _truth(case.guard, self.expr(case.guard, local))
            if guard is not False:
                exits.append(self.block(case.body, local))
            if (case.guard is None or guard is True) and self.irrefutable(case.pattern):
                return self.merge(*exits)
        return self.merge(*exits, (env, False))

    def pattern_values(self, pattern, subject, env):
        if isinstance(pattern, ast.MatchAs):
            values = self.pattern_values(pattern.pattern, subject, env)
            if pattern.name is not None:
                values[pattern.name] = subject
            return values
        if isinstance(pattern, ast.MatchOr):
            branches = [
                self.pattern_values(branch, subject, env) for branch in pattern.patterns
            ]
            names = set().union(*(branch.keys() for branch in branches))
            return {
                name: reduce(_join_value, (branch.get(name) for branch in branches))
                for name in names
            }
        if isinstance(pattern, ast.MatchMapping):
            keys = frozenset(
                key for item in pattern.keys if (key := _string_key(item)) is not None
            )
            for key in keys:
                self.discovery.read(subject, key, env)
            if pattern.rest is not None:
                return {
                    pattern.rest: env.allocate(_without(env.payload(subject), keys))
                }
        return {}

    def irrefutable(self, pattern):
        if isinstance(pattern, ast.MatchAs):
            return pattern.pattern is None or self.irrefutable(pattern.pattern)
        if isinstance(pattern, ast.MatchOr):
            return any(self.irrefutable(branch) for branch in pattern.patterns)
        return False

    def assign(self, target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            values = [
                self.unpack_target(target.elts, part) for part in _variants(value)
            ]
            for item, candidates in zip(target.elts, zip(*values)):
                bound = reduce(_join_value, candidates)
                self.assign(
                    item.value if isinstance(item, ast.Starred) else item, bound, env
                )
            return
        if isinstance(target, ast.Subscript):
            self.change_item(target, env)
            return
        if isinstance(target, ast.Attribute):
            receiver = self.expr(target.value, env)
            if (
                self.discovery.config
                and isinstance(receiver, _ClassRef)
                and receiver.instance
            ):
                self.discovery.instance_attributes.setdefault(receiver.cls, set()).add(
                    target.attr
                )
            return
        self.expr(target, env)
        for name in _target_names(target):
            env[name] = None

    @staticmethod
    def unpack_target(targets, value):
        if not isinstance(value, _SequenceVal):
            return [None] * len(targets)
        items = value.items
        for index, target in enumerate(targets):
            if isinstance(target, ast.Starred):
                suffix = len(targets) - index - 1
                if len(items) >= index + suffix:
                    end = len(items) - suffix
                    return (
                        *items[:index],
                        _SequenceVal(items[index:end]),
                        *items[end:],
                    )
                return [None] * len(targets)
        return items if len(items) == len(targets) else [None] * len(targets)

    def change_item(self, target, env, *, rhs=None, read=False, remove=False):
        mapping = self.expr(target.value, env)
        self.expr(target.slice, env)
        key = _string_key(target.slice)
        if read:
            self.discovery.read(mapping, key, env)
        self.expr(rhs, env)
        if key is not None:
            operation = _without if remove else _mask
            env.write(mapping, lambda payload: operation(payload, frozenset({key})))

    def expr(self, node, env):
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return (
                env[node.id]
                if node.id in env
                else self.reference_value(self.lookup(node.id))
            )
        if isinstance(node, ast.Constant):
            return None if node.value is None else _BoolVal(bool(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            truth = _truth(node.operand, self.expr(node.operand, env))
            return None if truth is None else _BoolVal(not truth)
        if isinstance(node, (ast.Tuple, ast.List)):
            return _SequenceVal(tuple(self.expr(part, env) for part in node.elts))
        if isinstance(node, ast.Attribute):
            return self.attribute(node, env)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return self.local_reference(node, env)
        if isinstance(node, ast.ClassDef):
            for value in (
                *node.decorator_list,
                *node.bases,
                *(kw.value for kw in node.keywords),
            ):
                self.expr(value, env)
            env.pop(node.name, None)
            return None
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            self.comprehension(node, env)
            return None
        if isinstance(node, ast.NamedExpr):
            value = self.expr(node.value, env)
            self.assign(node.target, value, env)
            return value
        if isinstance(node, ast.IfExp):
            truth = _truth(node.test, self.expr(node.test, env))
            if truth is not None:
                return self.expr(node.body if truth else node.orelse, env)
            then, other = env.copy(), env.copy()
            result = _join_value(
                self.expr(node.body, then), self.expr(node.orelse, other)
            )
            env.replace(_join_env(then, other))
            return result
        if isinstance(node, ast.BoolOp):
            return self.boolean(node, env, self.expr)
        if isinstance(node, ast.Call):
            return self.call(node, env)
        if isinstance(node, ast.Compare):
            self.comparison(node, env)
            return None
        if isinstance(node, ast.Subscript):
            mapping = self.expr(node.value, env)
            self.expr(node.slice, env)
            if isinstance(node.ctx, ast.Load):
                self.discovery.read(mapping, _string_key(node.slice), env)
                if (
                    isinstance(mapping, _SequenceVal)
                    and isinstance(node.slice, ast.Constant)
                    and type(node.slice.value) is int
                ):
                    index = node.slice.value
                    if -len(mapping.items) <= index < len(mapping.items):
                        return mapping.items[index]
            return None
        if isinstance(node, ast.Dict):
            return self.mapping_literal(node, env)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left = env.payload(self.expr(node.left, env))
            right = env.payload(self.expr(node.right, env))
            return env.allocate(_overlay(left, right))
        for child in ast.iter_child_nodes(node):
            self.expr(child, env)
        return None

    def local_reference(self, node, env):
        for decorator in getattr(node, "decorator_list", ()):
            self.expr(decorator, env)
        defaults = {}
        positional = node.args.posonlyargs + node.args.args
        offset = len(positional) - len(node.args.defaults)
        for arg, default in zip(positional[offset:], node.args.defaults):
            defaults[arg.arg] = self.expr(default, env)
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if default is not None:
                defaults[arg.arg] = self.expr(default, env)
        ref = _CallableRef(
            local_def=node, scope=self, closure_env=env, defaults=defaults
        )
        if not isinstance(node, ast.Lambda):
            env[node.name] = ref
        return ref

    def boolean(self, node, env, evaluate):
        short = isinstance(node.op, ast.Or)
        local = env.copy()
        exits = []
        results = []
        for index, expr in enumerate(node.values):
            value = evaluate(expr, local)
            truth = _truth(expr, value)
            if truth is None or truth == short or index == len(node.values) - 1:
                exits.append(local.copy())
                results.append(value)
            if truth == short:
                break
        env.replace(_join_env(*exits))
        return reduce(_join_value, results)

    def mapping_literal(self, node, env):
        result = _LocalMap()
        for key, value in zip(node.keys, node.values):
            self.expr(key, env)
            part = self.expr(value, env)
            if key is None:
                result = _overlay(result, env.payload(part))
            elif (name := _string_key(key)) is not None:
                result = _mask(result, frozenset({name}))
        return env.allocate(result)

    def comprehension(self, node, env):
        outer = self.comprehension_bindings
        self.comprehension_bindings = outer.copy()
        local = env
        try:
            for gen in node.generators:
                self.expr(gen.iter, local)
                names = _target_names(gen.target)
                self.comprehension_bindings.update(names)
                local = _State(
                    (
                        (name, value)
                        for name, value in local.items()
                        if name not in names
                    ),
                    store=local.store,
                )
                for condition in gen.ifs:
                    self.expr(condition, local)
            if isinstance(node, ast.DictComp):
                self.expr(node.key, local)
                self.expr(node.value, local)
            else:
                self.expr(node.elt, local)
        finally:
            self.comprehension_bindings = outer

    def comparison(self, node, env, *, valid=None, present=frozenset()):
        left = node.left
        for index, (op, right) in enumerate(zip(node.ops, node.comparators)):
            if isinstance(op, (ast.In, ast.NotIn)):
                if index == 0:
                    self.expr(left, env)
                mapping = self.expr(right, env)
                if valid is None or valid == isinstance(op, ast.In):
                    self.discovery.read(mapping, _string_key(left), env)
            elif (
                valid is not None
                and isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq))
                and (
                    isinstance(left, ast.Constant)
                    and left.value is None
                    or isinstance(right, ast.Constant)
                    and right.value is None
                )
            ):
                presence = valid == isinstance(op, (ast.IsNot, ast.NotEq))
                if index == 0:
                    self.guard_operand(left, env, presence, present)
                self.guard_operand(right, env, presence, present)
            else:
                if index == 0:
                    self.expr(left, env)
                self.expr(right, env)
            left = right

    def guard_operand(self, operand, env, presence, present, *, allow_subscript=True):
        if not presence and isinstance(operand, ast.Call):
            ref = self.expr(operand.func, env)
            default = (
                operand.args[1] if len(operand.args) > 1 else ast.Constant(value=None)
            )
            if (
                isinstance(ref, _CallableRef)
                and ref.bound_attr == "get"
                and (
                    isinstance(default, ast.Constant)
                    and default.value is None
                    and not operand.keywords
                )
            ):
                for arg in operand.args:
                    self.expr(arg, env)
                return
        if not presence and allow_subscript and isinstance(operand, ast.Subscript):
            if (
                self.guard_target(operand.value, env),
                _string_key(operand.slice),
            ) in present:
                self.expr(operand.value, env)
                self.expr(operand.slice, env)
                return
        self.expr(operand, env)

    def call(self, node, env):
        target = self.expr(node.func, env)
        args = tuple(self.expr(arg, env) for arg in node.args)
        keywords = {}
        payload = None
        for keyword in node.keywords:
            value = self.expr(keyword.value, env)
            if keyword.arg is None:
                payload = _overlay(payload, env.payload(value))
            else:
                keywords[keyword.arg] = value
        unpack = env.allocate(payload) if payload is not None else None
        variants = _variants(target)
        if len(variants) == 1:
            return self.invoke(target, node, args, keywords, unpack, env)
        paths = [env.copy() for _ in variants]
        values = [
            self.invoke(choice, node, args, keywords, unpack, path)
            for choice, path in zip(variants, paths)
        ]
        env.replace(_join_env(*paths))
        return reduce(_join_value, values)

    def invoke(self, ref, node, args, keywords, unpack, env):
        if isinstance(ref, _ClassRef) and not ref.instance:
            self.discovery.visit(
                _find_method(ref.cls, "__init__"),
                args=args,
                keywords=keywords,
                unpack=unpack,
                env=env,
            )
            return _ClassRef(ref.cls, instance=True)
        if not isinstance(ref, _CallableRef):
            return None
        if ref.special is dict:
            base = _overlay(_LocalMap(), env.payload(args[0])) if args else _LocalMap()
            return env.allocate(
                _mask(_overlay(base, env.payload(unpack)), frozenset(keywords))
            )
        if ref.special is nullcontext:
            return _Context(args[0] if args else keywords.get("enter_result"))
        if ref.special is super:
            if (
                not args
                and self.method.owner is not None
                and self.method.receiver is not None
            ):
                return _SuperRef(self.method.owner, self.method.receiver)
            if len(args) == 2 and all(isinstance(arg, _ClassRef) for arg in args):
                return _SuperRef(args[0].cls, args[1].cls)
            return None
        if ref.bound_attr is not None:
            return self.mapping_call(ref, node, args, keywords, unpack, env)
        if ref.local_def is not None:
            closure = env if ref.scope is self else ref.closure_env
            return self.discovery.local_body(ref, args, keywords, unpack, closure, env)
        method = ref.method
        if ref.explicit_receiver and args and isinstance(args[0], _ClassRef):
            receiver = args[0].cls
            if method.owner in receiver.__mro__:
                method = method._replace(receiver=receiver)
        return self.discovery.visit(
            method,
            args=args[ref.explicit_receiver :],
            keywords=keywords,
            unpack=unpack,
            env=env,
        )

    def mapping_call(self, ref, node, args, keywords, unpack, env):
        target = ref.bound_alias
        name = ref.bound_attr
        if name == "copy":
            return env.allocate(env.payload(target))
        if name == "keys":
            return _KeysView(target)
        if name == "update":
            updated = env.payload(args[0]) if args else None
            updated = _overlay(updated, env.payload(unpack))
            updated = _overlay(updated, _LocalMap(frozenset(keywords)))
            env.write(target, lambda old: _overlay(old, updated))
            return None
        if node.args:
            key = _string_key(node.args[0])
            self.discovery.read(target, key, env)
            if key is not None and name == "pop":
                env.write(target, lambda old: _without(old, frozenset({key})))
        return None

    @staticmethod
    def reference_value(value):
        if value is dict or value is nullcontext or value is super:
            return _CallableRef(special=value)
        if isinstance(value, type):
            return _ClassRef(value)
        if isfunction(value) and not _is_transformers(value.__module__):
            return _CallableRef(method=_Method(value))
        return None

    def attribute(self, node, env):
        receiver = self.expr(node.value, env)
        if isinstance(node.value, ast.Name) and node.value.id not in env:
            module = self.lookup(node.value.id)
            if isinstance(module, ModuleType):
                return self.reference_value(vars(module).get(node.attr))
        return reduce(
            _join_value,
            (self.bound_attribute(part, node.attr) for part in _variants(receiver)),
        )

    @staticmethod
    def bound_attribute(receiver, name):
        if isinstance(receiver, _DictCellRef) and name in {
            "get",
            "pop",
            "setdefault",
            "copy",
            "keys",
            "update",
        }:
            return _CallableRef(bound_alias=receiver, bound_attr=name)
        if (
            name == "__func__"
            and isinstance(receiver, _CallableRef)
            and receiver.method is not None
        ):
            return _CallableRef(method=receiver.method, explicit_receiver=1)
        if isinstance(receiver, _SuperRef):
            method = _find_method(receiver.receiver, name, after=receiver.start)
            return _CallableRef(method=method) if method is not None else None
        if not isinstance(receiver, _ClassRef):
            return None
        method = _find_method(receiver.cls, name)
        if method is None:
            return None
        descriptor = vars(method.owner)[name]
        unbound = not receiver.instance and not isinstance(
            descriptor, (classmethod, staticmethod)
        )
        return _CallableRef(method=method, explicit_receiver=int(unbound))


def _kwargs_lookup_keys(method):
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    discovery = _FieldDiscovery()
    env = _State()
    discovery.visit(_Method(method), unpack=env.allocate(_AliasMap()), env=env)
    return discovery.fields


def _loader_fields(cls, *, config=False, entry="from_pretrained", metadata=()):
    discovery = _FieldDiscovery(config=config, metadata=metadata)
    env = _State()
    discovery.visit(
        _find_method(cls, entry),
        unpack=env.allocate(_AliasMap()),
        args=(None,),
        env=env,
    )
    return discovery.fields
