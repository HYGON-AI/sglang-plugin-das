# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
import builtins
import operator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import reduce
from itertools import product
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


def _evaluated_constants(node, value, kind):
    if value is None and isinstance(node, ast.Constant):
        value = _literal(node.value)
    return {
        part.value
        for part in _variants(value)
        if isinstance(part, _ConstVal) and type(part.value) is kind
    }


def _eval_str(node, value):
    return _evaluated_constants(node, value, str)


def _eval_int(node, value):
    return _evaluated_constants(node, value, int)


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
    nonempty: bool = None


@dataclass(frozen=True)
class _LocalMap:
    keys: frozenset[str] = frozenset()
    nonempty: bool = False
    exact: bool = True

    def __post_init__(self):
        if self.keys:
            object.__setattr__(self, "nonempty", True)


@dataclass(frozen=True, eq=False)
class _DictCellRef:
    pass


@dataclass(frozen=True, eq=False)
class _JoinedCells:
    cells: tuple
    axis: object


_CELL_TYPES = (_DictCellRef, _JoinedCells)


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


@dataclass(frozen=True, eq=False)
class _ConstVal:
    value: object

    def __eq__(self, other):
        return (
            isinstance(other, _ConstVal)
            and type(self.value) is type(other.value)
            and self.value == other.value
        )

    def __hash__(self):
        return hash((type(self.value), self.value))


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
    bound_instance: _ClassRef = None
    special: object = None


@dataclass(frozen=True)
class _UnionVal:
    variants: tuple


class _StopPath(Exception):
    pass


class _Exit(NamedTuple):
    kind: str
    value: object
    state: object


_UNKNOWN_ARGS = object()
_DEEP_VALUE = object()
_UNRESOLVED = object()
_MAX_REENTRY = 24
_MAX_ARGUMENT_PATHS = 16
_MAX_ACTIVE_CALLS = 40


def _variants(value):
    return value.variants if isinstance(value, _UnionVal) else (value,)


def _agreement(values):
    values = set(values)
    return next(iter(values)) if len(values) == 1 else None


def _join_value(left, right):
    if left == right:
        return left
    choices = list(dict.fromkeys((*_variants(left), *_variants(right))))
    for kind in (_AliasMap, _LocalMap):
        maps = [item for item in choices if isinstance(item, kind)]
        if not maps:
            continue
        choices = [item for item in choices if not isinstance(item, kind)]
        nonempty = _agreement(item.nonempty for item in maps)
        if kind is _AliasMap:
            merged = _AliasMap(
                frozenset.intersection(*(item.shadowed for item in maps)),
                frozenset.intersection(*(item.removed for item in maps)),
                nonempty,
            )
        else:
            keys = frozenset.intersection(*(item.keys for item in maps))
            merged = _LocalMap(
                keys, nonempty, all(item.exact and item.keys == keys for item in maps)
            )
        choices.append(merged)
    return choices[0] if len(choices) == 1 else _UnionVal(tuple(choices))


class _PathJoin:
    def __init__(self, states, store):
        self.states = states
        self.store = store
        self.axis = object()
        self.pairs = {}

    def values(self, values):
        first = values[0]
        if all(value == first for value in values):
            return first
        if all(isinstance(value, _CELL_TYPES) for value in values):
            if values not in self.pairs:
                group = _JoinedCells(values, self.axis)
                self.pairs[values] = group
                self.store[group] = reduce(
                    _join_value,
                    (state.payload(value) for state, value in zip(self.states, values)),
                )
            return self.pairs[values]
        if (
            all(isinstance(value, _SequenceVal) for value in values)
            and len({len(value.items) for value in values}) == 1
        ):
            return _SequenceVal(
                tuple(
                    self.values(items)
                    for items in zip(*(value.items for value in values))
                )
            )
        for kind, field in ((_Context, "value"), (_KeysView, "mapping")):
            if all(isinstance(value, kind) for value in values):
                return kind(
                    self.values(tuple(getattr(value, field) for value in values))
                )
        if (
            isinstance(first, _CallableRef)
            and first.bound_attr
            and all(
                isinstance(value, _CallableRef) and value.bound_attr == first.bound_attr
                for value in values
            )
        ):
            return _CallableRef(
                bound_attr=first.bound_attr,
                bound_alias=self.values(tuple(value.bound_alias for value in values)),
            )
        return reduce(_join_value, values)


def _may_alias(left, right):
    if left is right:
        return True
    if (
        isinstance(left, _JoinedCells)
        and isinstance(right, _JoinedCells)
        and left.axis is right.axis
    ):
        return any(_may_alias(a, b) for a, b in zip(left.cells, right.cells))
    if isinstance(left, _JoinedCells):
        return any(_may_alias(item, right) for item in left.cells)
    if isinstance(right, _JoinedCells):
        return any(_may_alias(left, item) for item in right.cells)
    return False


def _remap_value(value, substitute, *, capture=None, seen=None):
    mapped = substitute(value)
    if mapped is not value:
        return mapped
    if seen is None:
        seen = {}

    def remap(item):
        return _remap_value(item, substitute, capture=capture, seen=seen)

    if isinstance(value, _UnionVal):
        return reduce(_join_value, (remap(item) for item in value.variants))
    if isinstance(value, _SequenceVal):
        return _SequenceVal(tuple(remap(item) for item in value.items))
    if isinstance(value, _Context):
        return _Context(remap(value.value))
    if isinstance(value, _KeysView):
        return _KeysView(remap(value.mapping))
    if isinstance(value, _CallableRef):
        if id(value) not in seen:
            bound = remap(value.bound_alias)
            if capture is None and bound is value.bound_alias:
                return value
            result = replace(value, bound_alias=bound)
            seen[id(value)] = result
            if capture is not None and value.local_def is not None:
                closure = value.closure_env
                if isinstance(closure, _State) and closure.frame is capture.frame:
                    closure = capture
                result.closure_env = {
                    name: remap(item) for name, item in closure.items()
                }
                result.defaults = {
                    name: remap(item) for name, item in value.defaults.items()
                }
        return seen[id(value)]
    return value


class _State(dict):
    def __init__(self, values=(), *, store=None, attributes=None, frame=None):
        super().__init__(values)
        self.store = {} if store is None else store
        self.attributes = {} if attributes is None else attributes
        self.frame = object() if frame is None else frame

    def copy(self):
        return _State(
            self,
            store=self.store.copy(),
            attributes=self.attributes.copy(),
            frame=self.frame,
        )

    def replace(self, state):
        if state is self:
            return
        self.clear()
        self.update(state)
        self.store = state.store
        self.attributes = state.attributes

    def allocate(self, payload):
        cell = _DictCellRef()
        self.store[cell] = payload
        return cell

    def payload(self, value):
        return reduce(
            _join_value,
            (
                self.store[item] if isinstance(item, _CELL_TYPES) else item
                for item in _variants(value)
            ),
        )

    def write(self, target, operation):
        choices = [item for item in _variants(target) if isinstance(item, _CELL_TYPES)]
        if not choices:
            return
        if len(_variants(target)) == 1:
            strong = choices[0]
        else:
            strong = None
        for cell, old in list(self.store.items()):
            if cell is strong:
                self.store[cell] = operation(old)
            elif any(_may_alias(cell, choice) for choice in choices):
                self.store[cell] = _join_value(old, operation(old))

    def freeze(self, value, depth=0):
        if depth >= 4:
            return _DEEP_VALUE
        level = depth + 1
        if isinstance(value, _CELL_TYPES):
            return self.freeze(self.store[value], level)
        if isinstance(value, _UnionVal):
            return frozenset(self.freeze(item, level) for item in value.variants)
        if isinstance(value, _SequenceVal):
            return tuple(self.freeze(item, level) for item in value.items)
        if isinstance(value, _KeysView):
            return (_KeysView, self.freeze(value.mapping, level))
        if isinstance(value, _Context):
            return (_Context, self.freeze(value.value, level))
        if isinstance(value, _CallableRef):
            return (
                value.method,
                id(value.local_def),
                value.special,
                value.bound_attr,
                self.freeze(value.bound_alias, level),
            )
        return value


def _join_attributes(states):
    result = {}
    for cls in set().union(*(state.attributes.keys() for state in states)):
        sets = [
            state.attributes.get(cls, (frozenset(), frozenset())) for state in states
        ]
        result[cls] = (
            frozenset.union(*(p for p, _ in sets)),
            frozenset.intersection(*(d for _, d in sets)),
        )
    return result


def _join_env(*states, path_join=None):
    names = set().union(*(state.keys() for state in states))
    store = {} if path_join is None else path_join.store
    for state in states:
        for cell, payload in state.store.items():
            store[cell] = (
                _join_value(store[cell], payload) if cell in store else payload
            )
    join = path_join or _PathJoin(states, store)
    return _State(
        {
            name: join.values(tuple(state.get(name) for state in states))
            for name in names
        },
        store=store,
        attributes=_join_attributes(states),
        frame=states[0].frame,
    )


def _mask(mapping, keys):
    if isinstance(mapping, _UnionVal):
        return reduce(_join_value, (_mask(item, keys) for item in mapping.variants))
    if isinstance(mapping, _AliasMap):
        return _AliasMap(
            mapping.shadowed | keys,
            mapping.removed - keys,
            True if keys else mapping.nonempty,
        )
    if isinstance(mapping, _LocalMap):
        return _LocalMap(mapping.keys | keys, mapping.nonempty, mapping.exact)
    return None


def _without(mapping, keys):
    if isinstance(mapping, _UnionVal):
        return reduce(_join_value, (_without(item, keys) for item in mapping.variants))
    if isinstance(mapping, _AliasMap):
        remaining = mapping.shadowed - mapping.removed - keys
        return _AliasMap(
            mapping.shadowed | keys, mapping.removed | keys, True if remaining else None
        )
    if isinstance(mapping, _LocalMap):
        return _LocalMap(
            mapping.keys - keys, False if mapping.exact else None, mapping.exact
        )
    return None


def _map_nonempty(value):
    if isinstance(value, (_LocalMap, _AliasMap)):
        return value.nonempty
    if isinstance(value, _UnionVal):
        return _agreement(_map_nonempty(item) for item in value.variants)
    return None


def _overlay(left, right):
    if isinstance(left, _UnionVal):
        return reduce(_join_value, (_overlay(item, right) for item in left.variants))
    if isinstance(right, _UnionVal):
        return reduce(_join_value, (_overlay(left, item) for item in right.variants))
    if isinstance(right, _AliasMap):
        shadowed, removed = right.shadowed, right.removed
        if isinstance(left, _AliasMap):
            shadowed -= removed - left.shadowed
            removed &= left.removed
        elif isinstance(left, _LocalMap):
            removed -= left.keys
        return _AliasMap(
            shadowed, removed, True if _map_nonempty(left) else right.nonempty
        )
    if isinstance(right, _LocalMap):
        if left is None:
            return right
        result = _mask(left, right.keys)
        if result is None:
            return None
        nonempty = (
            True
            if _map_nonempty(left) is True or right.nonempty is True
            else _agreement((_map_nonempty(left), right.nonempty))
        )
        if isinstance(result, _LocalMap):
            return _LocalMap(result.keys, nonempty, result.exact and right.exact)
        return replace(result, nonempty=nonempty)
    return left


def _literal(value):
    if value is None or type(value) in (bool, int, float, str, bytes):
        return _ConstVal(value)
    if type(value) is tuple:
        return _SequenceVal(tuple(_literal(item) for item in value))
    return None


def _truth(node, value=None, env=None):
    if isinstance(value, _ConstVal):
        return bool(value.value)
    if isinstance(value, _SequenceVal):
        return bool(value.items)
    if isinstance(value, _CELL_TYPES) and env is not None:
        value = env.payload(value)
    if isinstance(value, (_LocalMap, _AliasMap)):
        return value.nonempty
    if isinstance(value, _UnionVal):
        values = {_truth(node, item, env) for item in value.variants}
        return next(iter(values)) if len(values) == 1 else None
    return _const_truth(node)


_UNARY_OPERATIONS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}
_BINARY_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
_COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _constant_operation(op, *values):
    if not all(isinstance(value, _ConstVal) for value in values):
        return None
    parts = tuple(value.value for value in values)
    if (
        isinstance(op, (ast.LShift, ast.RShift))
        and type(parts[1]) is int
        and abs(parts[1]) > 4096
    ):
        return None
    if isinstance(op, ast.Mod) and isinstance(parts[0], (str, bytes)):
        return None
    if any(
        isinstance(part, (str, bytes))
        and len(part) > 4096
        or type(part) is int
        and part.bit_length() > 4096
        for part in parts
    ):
        return None
    if isinstance(op, ast.Mult) and any(
        isinstance(part, (str, bytes)) for part in parts
    ):
        if any(type(part) is int and abs(part) > 4096 for part in parts):
            return None
    operation = (
        _UNARY_OPERATIONS.get(type(op))
        or _BINARY_OPERATIONS.get(type(op))
        or _COMPARISONS.get(type(op))
    )
    if operation is None:
        return None
    try:
        return _literal(operation(*parts))
    except (ArithmeticError, TypeError, ValueError):
        return None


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
        self.depth = {}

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
        uncertain = _UNKNOWN_ARGS in args
        if uncertain:
            args = args[: args.index(_UNKNOWN_ARGS)]
        supplied = set(positional[: len(args)]) | keywords.keys()
        named = {param.name for param in params if param.kind in _KEYWORD_KINDS}
        payload = env.payload(unpack)
        parts = _variants(payload)
        for mapping in parts:
            if isinstance(mapping, _AliasMap):
                self.fields.update(named - supplied - mapping.shadowed)
        env.update(zip(positional, args))
        env.update((name, value) for name, value in keywords.items() if name in named)
        for param in params:
            name = param.name
            if param.kind == Parameter.VAR_POSITIONAL:
                env[name] = None if uncertain else _SequenceVal(args[len(positional) :])
            elif param.kind == Parameter.VAR_KEYWORD:
                keys = frozenset(keywords.keys() - named)
                rest = (
                    _without(payload, frozenset(named))
                    if payload is not None
                    else _LocalMap()
                )
                env[name] = env.allocate(_overlay(rest, _LocalMap(keys)))
            elif name not in supplied:
                possible_keyword = param.kind in _KEYWORD_KINDS and any(
                    isinstance(part, _AliasMap)
                    and name not in part.removed
                    or isinstance(part, _LocalMap)
                    and name in part.keys
                    for part in parts
                )
                if possible_keyword or uncertain and param.kind in _POSITIONAL_KINDS:
                    env[name] = None
                elif param.default is not Parameter.empty:
                    env[name] = _literal(param.default)

    @staticmethod
    def call_key(target, args, keywords, unpack, env):
        return (
            target,
            tuple(env.freeze(value) for value in args),
            frozenset((name, env.freeze(value)) for name, value in keywords.items()),
            env.freeze(unpack),
        )

    @contextmanager
    def activation(self, target, args, keywords, unpack, env):
        depth = self.depth.get(target, 0)
        if depth >= _MAX_REENTRY or len(self.active) >= _MAX_ACTIVE_CALLS:
            yield None
            return
        if depth == _MAX_REENTRY - 1:

            def widen(value):
                return (
                    None
                    if isinstance(value, _ConstVal) and type(value.value) is int
                    else value
                )

            args = tuple(widen(value) for value in args)
            keywords = {name: widen(value) for name, value in keywords.items()}
        key = self.call_key(target, args, keywords, unpack, env)
        if key in self.active:
            yield None
            return
        self.active.add(key)
        self.depth[target] = depth + 1
        try:
            yield args, keywords
        finally:
            self.active.remove(key)
            if depth:
                self.depth[target] = depth
            else:
                del self.depth[target]

    @staticmethod
    def finish(caller, normal, exits, on_raise):
        if on_raise is not None:
            for exit in exits:
                if exit.kind == "raise":
                    state = caller.copy()
                    state.store = exit.state.store.copy()
                    state.attributes = exit.state.attributes.copy()
                    on_raise(exit.value, state)
        returns = [exit for exit in exits if exit.kind == "return"]
        paths = [exit.state for exit in returns]
        if normal is not None:
            paths.append(normal)
        if not paths:
            if on_raise is not None:
                raise _StopPath
            return None
        shared = set(caller.store)
        for cell in shared:
            caller.store[cell] = reduce(
                _join_value, (state.store[cell] for state in paths)
            )
        caller.attributes = _join_attributes(paths)

        states, values = [], []
        for exit in returns:
            imported = {}
            view = exit.state.copy()

            def substitute(value):
                if not isinstance(value, _CELL_TYPES) or value in shared:
                    return value
                if value not in imported:
                    payload = exit.state.store[value]
                    if isinstance(value, _JoinedCells):
                        cell = _JoinedCells(
                            tuple(substitute(item) for item in value.cells), value.axis
                        )
                        caller.store[cell] = payload
                    else:
                        cell = caller.allocate(payload)
                    imported[value] = cell
                    view.store[cell] = payload
                return imported[value]

            values.append(_remap_value(exit.value, substitute, capture=exit.state))
            states.append(view)
        if normal is not None:
            values.append(None)
            states.append(normal)
        return _PathJoin(states, caller.store).values(tuple(values))

    def visit(self, method, *, env, unpack=None, args=(), keywords=None, on_raise=None):
        if method is None or not isfunction(method.function):
            if on_raise is not None:
                on_raise(None, env.copy())
            return None
        function = unwrap(method.function)
        if not isfunction(function):
            if on_raise is not None:
                on_raise(None, env.copy())
            return None
        target = (function.__code__, method.owner, method.receiver)
        with self.activation(target, args, keywords or {}, unpack, env) as bound:
            if bound is None:
                return None
            args, keywords = bound
            return self.function_body(
                method, function, args, keywords, unpack, env, on_raise
            )

    def function_body(self, method, function, args, keywords, unpack, caller, on_raise):
        params = list(signature(function).parameters.values())
        receiver = (
            params.pop(0).name if method.receiver is not None and params else None
        )
        env = _State(store=caller.store.copy(), attributes=caller.attributes.copy())
        if receiver is not None:
            env[receiver] = _ClassRef(
                method.receiver, instance=not method.class_receiver
            )
        self.bind(params, args, keywords, unpack, env)
        if _is_transformers(function.__module__):
            if on_raise is not None:
                on_raise(None, caller.copy())
            if method.receiver is not None and (
                any(
                    isinstance(item, _AliasMap)
                    for item in _variants(env.payload(unpack))
                )
                or self.config
                and function.__name__ == "__init__"
            ):
                self.visit_transformers(method, function.__name__, unpack, env, args)
            return self.finish(caller, env, (), on_raise)
        try:
            source = dedent(getsource(function))
            definition = ast.parse(source).body[0]
        except (OSError, TypeError, SyntaxError, IndexError):
            if on_raise is not None:
                on_raise(None, caller.copy())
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
        body = _Body(
            self,
            method,
            receiver,
            function,
            locals_,
            track_exceptions=on_raise is not None,
        )
        normal, exits = body.paths(definition.body, env)
        return self.finish(caller, normal, exits, on_raise)

    def local_body(self, ref, args, keywords, unpack, closure, caller, on_raise):
        node = ref.local_def
        with self.activation(id(node), args, keywords, unpack, caller) as bound:
            if bound is None:
                return None
            args, keywords = bound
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
                store=caller.store.copy(),
                attributes=caller.attributes.copy(),
            )
            env.update(ref.defaults)
            self.bind(params, args, keywords, unpack, env)
            receiver = (
                parent.receiver_name if parent.receiver_name not in locals_ else None
            )
            body = _Body(
                self,
                parent.method,
                receiver,
                parent.function,
                locals_,
                track_exceptions=on_raise is not None,
            )
            if isinstance(node, ast.Lambda):
                try:
                    body.exit("return", body.expr(node.body, env), env)
                except _StopPath:
                    pass
                return self.finish(caller, None, body.exits, on_raise)
            normal, exits = body.paths(node.body, env)
            return self.finish(caller, normal, exits, on_raise)

    def config_dict(self, env):
        return env.allocate(_LocalMap(frozenset(self.metadata)))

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
                    _find_method(cls, "from_dict"),
                    unpack=unpack,
                    args=(self.config_dict(env),),
                    env=env,
                )
            else:
                self.visit(
                    _find_method(cls, "_from_pretrained"),
                    unpack=unpack,
                    args=(None, None, None),
                    env=env,
                )
        elif name == "from_dict" and self.config:
            payload = env.payload(args[0]) if args else None
            fields = set()
            for part in _variants(payload):
                if isinstance(part, _LocalMap):
                    fields.update(part.keys)
                elif isinstance(part, _AliasMap):
                    fields.update(part.shadowed - part.removed)
                else:
                    fields.update(self.metadata)
            env.attributes.pop(cls, None)
            self.visit(
                _find_method(cls, "__init__"),
                unpack=env.allocate(_LocalMap(frozenset(fields))),
                env=env,
            )
            present, removed = env.attributes.get(cls, (frozenset(), frozenset()))
            fields.update(present)
            fields.difference_update(removed)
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
    def __init__(
        self,
        discovery,
        method,
        receiver_name,
        function,
        locals_,
        *,
        track_exceptions=False,
    ):
        self.discovery = discovery
        self.method = method
        self.receiver_name = receiver_name
        self.function = function
        self.locals = locals_
        self.comprehension_bindings = set()
        self.exits = []
        self.try_depth = int(track_exceptions)
        self.caught = []

    def lookup(self, name):
        if name in self.locals or name in self.comprehension_bindings:
            return _UNRESOLVED
        freevars = self.function.__code__.co_freevars
        if name in freevars:
            try:
                return self.function.__closure__[freevars.index(name)].cell_contents
            except ValueError:
                return _UNRESOLVED
        return self.function.__globals__.get(
            name, vars(builtins).get(name, _UNRESOLVED)
        )

    def paths(self, statements, env):
        start = len(self.exits)
        env, stops = self.block(statements, env)
        exits = self.exits[start:]
        del self.exits[start:]
        return (None if stops else env), exits

    def exit(self, kind, value, env):
        self.exits.append(_Exit(kind, value, env.copy()))

    def block(self, statements, env):
        for node in statements:
            try:
                after, stops = self.statement(node, env)
            except _StopPath:
                return env, True
            env.replace(after)
            if stops:
                return env, True
        return env, False

    def call_raised(self, kind, state):
        self.exits.append(_Exit("raise", kind, state))

    def statement(self, node, env):
        if isinstance(node, ast.Assert):
            truth = _truth(node.test, self.guard(node.test, env, valid=True), env)
            if truth is False or truth is None and self.try_depth:
                self.exit("raise", (AssertionError,), env)
            return env, truth is False
        if isinstance(node, ast.If):
            if self.assertion_branch(node.body):
                truth = _truth(node.test, self.guard(node.test, env, valid=False), env)
                if truth is True or truth is None and self.try_depth:
                    self.exit("raise", (AssertionError,), env)
                if truth is True:
                    return env, True
                return self.block(node.orelse, env)
            truth = _truth(node.test, self.expr(node.test, env), env)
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
                if not self.assign(item.optional_vars, bound, env):
                    return env, True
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
                    if not self.assign(target, value, env):
                        return env, True
            return env, False
        if isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Subscript):
                self.change_item(node.target, env, rhs=node.value, read=True)
            else:
                target = self.expr(node.target, env)
                value = self.expr(node.value, env)
                if isinstance(node.op, ast.BitOr) and any(
                    isinstance(part, _CELL_TYPES) for part in _variants(target)
                ):
                    payload = env.payload(value)
                    env.write(target, lambda old: _overlay(old, payload))
                else:
                    self.assign(
                        node.target, _constant_operation(node.op, target, value), env
                    )
            return env, False
        if isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    self.change_item(target, env, read=True, remove=True)
                elif isinstance(target, ast.Attribute):
                    self.instance_attribute(
                        self.expr(target.value, env), target.attr, env, remove=True
                    )
                else:
                    self.assign(target, None, env)
            return env, False
        if isinstance(node, ast.Return):
            value = self.expr(node.value, env)
            self.exit("return", value, env)
        elif isinstance(node, ast.Raise):
            self.expr(node.cause, env)
            if node.exc is None:
                types = self.caught[-1] if self.caught else None
            else:
                types = self.exception_types(self.expr(node.exc, env))
            self.exit("raise", types, env)
        elif isinstance(node, ast.Break):
            self.exit("break", None, env)
        elif isinstance(node, ast.Continue):
            self.exit("continue", None, env)
        else:
            self.expr(node, env)
            return env, False
        return env, True

    @staticmethod
    def assertion_branch(statements):
        if len(statements) != 1 or not isinstance(statements[0], ast.Raise):
            return False
        error = statements[0].exc
        error = error.func if isinstance(error, ast.Call) else error
        return isinstance(error, ast.Name) and error.id == "AssertionError"

    def guard(self, node, env, *, valid, present=frozenset()):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            value = self.guard(node.operand, env, valid=not valid, present=present)
            truth = _truth(node.operand, value, env)
            return None if truth is None else _ConstVal(not truth)
        if isinstance(node, ast.BoolOp):
            facts = set(present)

            def evaluate(expr, state):
                value = self.guard(expr, state, valid=valid, present=facts)
                facts.update(
                    self.present_facts(expr, isinstance(node.op, ast.And), state)
                )
                return value

            return self.boolean(node, env, evaluate)
        if isinstance(node, ast.Compare):
            return self.compare_values(node, env, valid=valid, present=present)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and self.lookup(node.func.id) is bool
            and len(node.args) == 1
            and not node.keywords
        ):
            value = self.guard(node.args[0], env, valid=valid, present=present)
            truth = _truth(node.args[0], value, env)
            return None if truth is None else _ConstVal(truth)
        return self.guard_operand(node, env, valid, present, allow_subscript=False)

    def present_facts(self, node, truth, env):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.present_facts(node.operand, not truth, env)
        if isinstance(node, ast.BoolOp) and truth == isinstance(node.op, ast.And):
            return set().union(
                *(self.present_facts(part, truth, env) for part in node.values)
            )
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = node.ops[0]
            value = env.get(node.left.id) if isinstance(node.left, ast.Name) else None
            keys = _eval_str(node.left, value)
            if (
                keys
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
                return {(self.guard_target(target, env), key) for key in keys}
        return set()

    @staticmethod
    def guard_target(node, env):
        if isinstance(node, ast.Name):
            value = env.get(node.id)
            if isinstance(value, _KeysView):
                value = value.mapping
            if isinstance(value, _CELL_TYPES):
                return value
        return ast.dump(node)

    @staticmethod
    def merge(*exits):
        surviving = [env for env, stops in exits if not stops]
        return _join_env(*(surviving or [env for env, _ in exits])), not surviving

    def loop_iteration(self, node, env, element=None):
        if isinstance(node, (ast.For, ast.AsyncFor)) and not self.assign(
            node.target, element, env
        ):
            return None, []
        normal, exits = self.paths(node.body, env)
        back = [exit.state for exit in exits if exit.kind == "continue"]
        if normal is not None:
            back.append(normal)
        self.exits.extend(
            exit for exit in exits if exit.kind not in {"break", "continue"}
        )
        return (_join_env(*back) if back else None), [
            exit.state for exit in exits if exit.kind == "break"
        ]

    def loop(self, node, env):
        if isinstance(node, ast.While):
            normal, breaks = [], []
            back = env.copy()
            for _ in range(8):
                test = self.expr(node.test, back)
                truth = _truth(node.test, test, back)
                if truth is not True:
                    normal.append(back)
                if truth is False:
                    break
                back, stopped = self.loop_iteration(node, back.copy())
                breaks.extend(stopped)
                if back is None:
                    break
                if truth is None:
                    normal.append(back)
                    break
            else:
                if _const_truth(node.test) is not True:
                    normal.append(back)
        else:
            variants = _variants(self.expr(node.iter, env))
            normal, breaks = [], []
            for variant in variants:
                local = env.copy()
                if isinstance(variant, _SequenceVal) and len(variant.items) <= 8:
                    for element in variant.items:
                        local, stopped = self.loop_iteration(node, local, element)
                        breaks.extend(stopped)
                        if local is None:
                            break
                else:
                    elements = (
                        variant.items if isinstance(variant, _SequenceVal) else (None,)
                    )
                    local, stopped = self.loop_iteration(
                        node, local, reduce(_join_value, elements)
                    )
                    breaks.extend(stopped)
                    if not isinstance(variant, _SequenceVal):
                        normal.append(env)
                if local is not None:
                    normal.append(local)
        if normal:
            after, stops = self.block(node.orelse, _join_env(*normal))
            if not stops:
                breaks.append(after)
        return (_join_env(*breaks), False) if breaks else (env, True)

    @staticmethod
    def exception_types(value):
        if isinstance(value, _SequenceVal):
            classes = [_Body.exception_types(item) for item in value.items]
            return (
                None
                if any(item is None for item in classes)
                else tuple(cls for item in classes for cls in item)
            )
        variants = _variants(value)
        if all(
            isinstance(item, _ClassRef) and issubclass(item.cls, BaseException)
            for item in variants
        ):
            return tuple(item.cls for item in variants)
        return None

    @staticmethod
    def partition_exceptions(raised, catches):
        matched, remaining = [], []
        for exit in raised:
            if catches is None or exit.value is None:
                matched.append(exit)
                if catches is None or BaseException not in catches:
                    remaining.append(exit)
                continue
            yes = tuple(cls for cls in exit.value if issubclass(cls, catches))
            no = tuple(cls for cls in exit.value if not issubclass(cls, catches))
            if yes:
                matched.append(exit._replace(value=yes))
            if no:
                remaining.append(exit._replace(value=no))
        return matched, remaining

    def try_block(self, node, env):
        self.try_depth += 1
        try:
            return self.try_paths(node, env)
        finally:
            self.try_depth -= 1

    def try_paths(self, node, env):
        normal, exits = self.paths(node.body, env.copy())
        raised = [exit for exit in exits if exit.kind == "raise"]
        pending = [exit for exit in exits if exit.kind != "raise"]
        if normal is not None:
            normal, else_exits = self.paths(node.orelse, normal)
            pending.extend(else_exits)
        live = [normal] if normal is not None else []
        for handler in node.handlers:
            if not raised:
                break
            if handler.type is None:
                matched, raised = raised, []
            else:
                type_env = _join_env(*(exit.state for exit in raised))
                catches = self.exception_types(self.expr(handler.type, type_env))
                matched, raised = self.partition_exceptions(raised, catches)
            if not matched:
                continue
            local = _join_env(*(exit.state for exit in matched))
            if handler.name is not None:
                local[handler.name] = None
            types = [exit.value for exit in matched]
            self.caught.append(
                None
                if None in types
                else tuple(dict.fromkeys(cls for group in types for cls in group))
            )
            try:
                handled, handler_exits = self.paths(handler.body, local)
            finally:
                self.caught.pop()
            if handler.name is not None:
                for state in ([handled] if handled is not None else []) + [
                    exit.state for exit in handler_exits
                ]:
                    state.pop(handler.name, None)
            if handled is not None:
                live.append(handled)
            pending.extend(handler_exits)
        pending.extend(raised)
        if node.finalbody:
            live, pending = self.finally_paths(node.finalbody, live, pending)
        self.exits.extend(pending)
        return (_join_env(*live), False) if live else (env, True)

    def finally_paths(self, statements, live, pending):
        normal, exits = [], []
        for entry in [*(_Exit("normal", None, state) for state in live), *pending]:
            state = entry.state.copy()
            marker = object()
            state[marker] = entry.value
            surviving, overrides = self.paths(statements, state)
            for override in overrides:
                override.state.pop(marker, None)
            exits.extend(overrides)
            if surviving is None:
                continue
            value = surviving.pop(marker)
            if entry.kind == "normal":
                normal.append(surviving)
            else:
                exits.append(_Exit(entry.kind, value, surviving))
        return normal, exits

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
            guard = _truth(case.guard, self.expr(case.guard, local), local)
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
                key
                for item in pattern.keys
                for key in _eval_str(item, self.expr(item, env))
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
        elif isinstance(target, (ast.Tuple, ast.List)):
            values = []
            for part in _variants(value):
                items = self.unpack_target(target.elts, part)
                if items is None:
                    self.exit("raise", (ValueError,), env)
                else:
                    if not isinstance(part, _SequenceVal) and self.try_depth:
                        self.exit("raise", None, env)
                    values.append(items)
            if not values:
                return False
            joined = _PathJoin([env] * len(values), env.store)
            for item, candidates in zip(target.elts, zip(*values)):
                bound = joined.values(candidates)
                if not self.assign(
                    item.value if isinstance(item, ast.Starred) else item, bound, env
                ):
                    return False
        elif isinstance(target, ast.Subscript):
            self.change_item(target, env)
        elif isinstance(target, ast.Attribute):
            self.instance_attribute(self.expr(target.value, env), target.attr, env)
        else:
            self.expr(target, env)
            for name in _target_names(target):
                env[name] = None
        return True

    def instance_attribute(self, receiver, names, env, *, remove=False):
        if not self.discovery.config or not names:
            return
        if isinstance(names, str):
            names = {names}
        variants = _variants(receiver)
        definite = len(variants) == len(names) == 1
        for variant in variants:
            if not isinstance(variant, _ClassRef) or not variant.instance:
                continue
            present, removed = env.attributes.get(
                variant.cls, (frozenset(), frozenset())
            )
            if remove:
                if definite:
                    env.attributes[variant.cls] = (present - names, removed | names)
            else:
                env.attributes[variant.cls] = (present | names, removed - names)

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
                return None
        return items if len(items) == len(targets) else None

    def change_item(self, target, env, *, rhs=None, read=False, remove=False):
        mapping = self.expr(target.value, env)
        keys = _eval_str(target.slice, self.expr(target.slice, env))
        if read:
            for key in keys:
                self.discovery.read(mapping, key, env)
            self.mapping_exception(mapping, keys, env)
        self.expr(rhs, env)
        if (
            not read
            and self.try_depth
            and not (
                keys
                and all(isinstance(part, _CELL_TYPES) for part in _variants(mapping))
            )
        ):
            self.call_raised(None, env.copy())
        if keys:
            operation = _without if remove else _mask
            env.write(
                mapping,
                lambda payload: reduce(
                    _join_value, (operation(payload, frozenset({key})) for key in keys)
                ),
            )
        elif not remove:
            env.write(mapping, self.unknown_entry)

    def mapping_exception(self, mapping, keys, env):
        if not self.try_depth:
            return
        if not keys or not all(
            isinstance(part, _CELL_TYPES) for part in _variants(mapping)
        ):
            self.call_raised(None, env.copy())
            return
        for payload in _variants(env.payload(mapping)):
            if isinstance(payload, _LocalMap):
                present = payload.keys
            elif isinstance(payload, _AliasMap):
                present = payload.shadowed - payload.removed
            else:
                self.call_raised(None, env.copy())
                break
            if not keys <= present:
                self.call_raised((KeyError,), env.copy())
                break

    @staticmethod
    def unknown_entry(payload):
        if isinstance(payload, _UnionVal):
            return reduce(
                _join_value, (_Body.unknown_entry(item) for item in payload.variants)
            )
        if isinstance(payload, _LocalMap):
            return _LocalMap(payload.keys, True, False)
        if isinstance(payload, _AliasMap):
            return replace(payload, nonempty=True)
        return payload

    def evaluate_paths(self, env, alternatives):
        results, states = [], []
        for evaluate in alternatives:
            local = env.copy()
            try:
                result = evaluate(local)
            except _StopPath:
                continue
            results.append(result)
            states.append(local)
        if not states:
            raise _StopPath
        return self.merge_values(env, states, results)

    @staticmethod
    def merge_values(env, states, results):
        join = _PathJoin(states, {})
        result = join.values(tuple(results))
        env.replace(_join_env(*states, path_join=join))
        return result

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
            return _literal(node.value)
        if isinstance(node, ast.UnaryOp):
            value = self.expr(node.operand, env)
            if isinstance(node.op, ast.Not):
                truth = _truth(node.operand, value, env)
                return None if truth is None else _ConstVal(not truth)
            return _constant_operation(node.op, value)
        if isinstance(node, (ast.Tuple, ast.List)):
            return _SequenceVal(tuple(self.expr(part, env) for part in node.elts))
        if isinstance(node, ast.Attribute):
            return self.attribute(node, env)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return self.local_reference(node, env)
        if isinstance(node, ast.ClassDef):
            if self.try_depth:
                self.call_raised(None, env.copy())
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
            truth = _truth(node.test, self.expr(node.test, env), env)
            if truth is not None:
                return self.expr(node.body if truth else node.orelse, env)
            return self.evaluate_paths(
                env,
                (
                    lambda state: self.expr(node.body, state),
                    lambda state: self.expr(node.orelse, state),
                ),
            )
        if isinstance(node, ast.BoolOp):
            return self.boolean(node, env, self.expr)
        if isinstance(node, ast.Call):
            return self.call(node, env)
        if isinstance(node, ast.Compare):
            return self.compare_values(node, env)
        if isinstance(node, ast.Subscript):
            mapping = self.expr(node.value, env)
            index = self.expr(node.slice, env)
            if not isinstance(node.ctx, ast.Load):
                return None
            for key in _eval_str(node.slice, index):
                self.discovery.read(mapping, key, env)
            indexes = _eval_int(node.slice, index)
            if indexes and all(
                isinstance(part, _SequenceVal) for part in _variants(mapping)
            ):
                values = [
                    part.items[position]
                    for part in _variants(mapping)
                    for position in indexes
                    if -len(part.items) <= position < len(part.items)
                ]
                if len(values) != len(_variants(mapping)) * len(indexes):
                    self.call_raised((IndexError,), env.copy())
                if not values:
                    raise _StopPath
                return reduce(_join_value, values)
            self.mapping_exception(mapping, _eval_str(node.slice, index), env)
            return None
        if isinstance(node, ast.Dict):
            return self.mapping_literal(node, env)
        if isinstance(node, ast.BinOp):
            left, right = self.expr(node.left, env), self.expr(node.right, env)
            if isinstance(node.op, ast.BitOr) and any(
                isinstance(part, _CELL_TYPES)
                for value in (left, right)
                for part in _variants(value)
            ):
                return env.allocate(_overlay(env.payload(left), env.payload(right)))
            return _constant_operation(node.op, left, right)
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
            try:
                value = evaluate(expr, local)
            except _StopPath:
                break
            truth = _truth(expr, value, local)
            if truth is None or truth == short or index == len(node.values) - 1:
                exits.append(local.copy())
                results.append(value)
            if truth == short:
                break
        if not exits:
            raise _StopPath
        return self.merge_values(env, exits, results)

    def mapping_literal(self, node, env):
        result = _LocalMap()
        for key, value in zip(node.keys, node.values):
            evaluated = self.expr(key, env)
            part = self.expr(value, env)
            if key is None:
                payload = env.payload(part)
                if payload is None:
                    payload = _LocalMap(nonempty=None, exact=False)
                result = _overlay(result, payload)
            else:
                names = _eval_str(key, evaluated)
                if len(names) == 1 and all(
                    isinstance(item, _ConstVal) for item in _variants(evaluated)
                ):
                    result = _mask(result, frozenset(names))
                else:
                    result = self.unknown_entry(result)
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
                    attributes=local.attributes,
                    frame=local.frame,
                )
                for condition in gen.ifs:
                    self.expr(condition, local)
            if isinstance(node, ast.DictComp):
                self.expr(node.key, local)
                self.expr(node.value, local)
            else:
                self.expr(node.elt, local)
        finally:
            env.store, env.attributes = local.store, local.attributes
            self.comprehension_bindings = outer

    def membership(self, key_node, key, value, env, *, read=True):
        results = []
        for field in _eval_str(key_node, key):
            if read:
                self.discovery.read(value, field, env)
            for item in _variants(value):
                target = item.mapping if isinstance(item, _KeysView) else item
                for payload in _variants(env.payload(target)):
                    if isinstance(payload, _LocalMap):
                        results.append(
                            True
                            if field in payload.keys
                            else False
                            if payload.exact
                            else None
                        )
                    elif isinstance(payload, _AliasMap):
                        results.append(
                            False
                            if field in payload.removed
                            else True
                            if field in payload.shadowed
                            else None
                        )
                    else:
                        results.append(None)
        if isinstance(key, _ConstVal) and isinstance(value, _SequenceVal):
            found = any(
                isinstance(item, _ConstVal) and item.value == key.value
                for item in value.items
            )
            if found or all(isinstance(item, _ConstVal) for item in value.items):
                return found
        if (
            isinstance(key, _ConstVal)
            and isinstance(value, _ConstVal)
            and type(value.value) in (str, bytes)
        ):
            try:
                return key.value in value.value
            except TypeError:
                return None
        return _agreement(results)

    @staticmethod
    def bound_none(node, env):
        return (
            isinstance(node, ast.Constant)
            and node.value is None
            or isinstance(node, ast.Name)
            and env.get(node.id) == _ConstVal(None)
        )

    def compare_values(self, node, env, *, valid=None, present=frozenset()):
        previous, left = node.left, None
        certain = True
        for index, (op, operand) in enumerate(zip(node.ops, node.comparators)):
            if (
                valid is not None
                and isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq))
                and (self.bound_none(previous, env) or self.bound_none(operand, env))
            ):
                presence = valid == isinstance(op, (ast.IsNot, ast.NotEq))
                if index == 0:
                    left = self.guard_operand(
                        previous, env, presence, present, guard="none"
                    )
                right = self.guard_operand(
                    operand, env, presence, present, guard="none"
                )
            else:
                if index == 0:
                    left = self.expr(previous, env)
                right = self.expr(operand, env)
            if isinstance(op, (ast.In, ast.NotIn)):
                positive = isinstance(op, ast.In)
                member = self.membership(
                    previous, left, right, env, read=valid is None or valid == positive
                )
                result = None if member is None else member == positive
            elif (
                isinstance(op, (ast.Is, ast.IsNot))
                and isinstance(left, _ConstVal)
                and isinstance(right, _ConstVal)
            ):
                result = (
                    (left == right) == isinstance(op, ast.Is)
                    if left != right or type(left.value) in (type(None), bool)
                    else None
                )
            else:
                result = _truth(None, _constant_operation(op, left, right))
            if result is False:
                return _ConstVal(False)
            certain &= result is True
            left, previous = right, operand
        return _ConstVal(True) if certain else None

    def guard_operand(
        self, operand, env, presence, present, *, allow_subscript=True, guard="truth"
    ):
        if not presence and isinstance(operand, ast.Call):
            return self.call(operand, env, ignore_get=guard)
        if not presence and allow_subscript and isinstance(operand, ast.Subscript):
            keys = _eval_str(
                operand.slice,
                env.get(operand.slice.id)
                if isinstance(operand.slice, ast.Name)
                else None,
            )
            if keys and all(
                (self.guard_target(operand.value, env), key) in present for key in keys
            ):
                self.expr(operand.value, env)
                self.expr(operand.slice, env)
                return None
        return self.expr(operand, env)

    def call(self, node, env, *, ignore_get=None):
        target = self.expr(node.func, env)
        arguments = [()]
        for arg in node.args:
            if not isinstance(arg, ast.Starred):
                parts = [(self.expr(arg, env),)]
            else:
                variants = _variants(self.expr(arg.value, env))
                parts = [
                    part.items if isinstance(part, _SequenceVal) else (_UNKNOWN_ARGS,)
                    for part in variants
                ]
            if len(arguments) * len(parts) <= 16:
                arguments = [
                    prefix + suffix for prefix, suffix in product(arguments, parts)
                ]
            else:
                arguments = [prefix + (_UNKNOWN_ARGS,) for prefix in arguments]
        keywords = {}
        payload = None
        for keyword in node.keywords:
            value = self.expr(keyword.value, env)
            if keyword.arg is None:
                payload = _overlay(payload, env.payload(value))
            else:
                keywords[keyword.arg] = value
        unpack = env.allocate(payload) if payload is not None else None

        def dispatch(ref, args, state):
            if (
                ignore_get
                and unpack is None
                and isinstance(ref, _CallableRef)
                and ref.bound_attr == "get"
            ):
                default = (
                    args[1]
                    if len(args) > 1
                    else keywords.get("default", _ConstVal(None))
                )
                if (
                    ignore_get == "none"
                    and default == _ConstVal(None)
                    or ignore_get == "truth"
                    and _truth(None, default, state) is False
                ):
                    return None
            return self.invoke(ref, args, keywords, unpack, state)

        calls = []
        for ref, args in product(_variants(target), arguments):
            if isinstance(ref, _CallableRef) and ref.explicit_receiver and args:
                calls.extend(
                    (ref, (receiver, *args[1:])) for receiver in _variants(args[0])
                )
            else:
                calls.append((ref, args))
        if len(calls) == 1:
            return dispatch(*calls[0], env)
        return self.evaluate_paths(
            env,
            (
                lambda state, ref=ref, args=args: dispatch(ref, args, state)
                for ref, args in calls
            ),
        )

    def invoke(self, ref, args, keywords, unpack, env):
        if isinstance(ref, _ClassRef) and not ref.instance:
            if not issubclass(ref.cls, BaseException):
                self.discovery.visit(
                    _find_method(ref.cls, "__init__"),
                    args=args,
                    keywords=keywords,
                    unpack=unpack,
                    env=env,
                    on_raise=self.call_raised,
                )
            return _ClassRef(ref.cls, instance=True)
        if not isinstance(ref, _CallableRef):
            if self.try_depth:
                self.call_raised(None, env.copy())
            return None
        if ref.special is dict:
            payload = env.payload(args[0]) if args else _LocalMap()
            base = (
                _overlay(_LocalMap(), payload)
                if payload is not None
                else _LocalMap(nonempty=None, exact=False)
            )
            return env.allocate(
                _mask(_overlay(base, env.payload(unpack)), frozenset(keywords))
            )
        if ref.special is nullcontext:
            return _Context(args[0] if args else keywords.get("enter_result"))
        if ref.special in (setattr, delattr, "__setattr__", "__delattr__"):
            bound = ref.bound_instance is not None
            receiver = ref.bound_instance if bound else (args[0] if args else None)
            names = (
                _eval_str(None, args[int(not bound)])
                if len(args) > int(not bound)
                else set()
            )
            self.instance_attribute(
                receiver, names, env, remove=ref.special in (delattr, "__delattr__")
            )
            return _ConstVal(None)
        if ref.special is super:
            if (
                not args
                and self.method.owner is not None
                and self.method.receiver is not None
            ):
                return _SuperRef(self.method.owner, self.method.receiver)
            if len(args) == 2:
                found = [
                    _SuperRef(start.cls, receiver.cls)
                    for start in _variants(args[0])
                    for receiver in _variants(args[1])
                    if isinstance(start, _ClassRef)
                    and not start.instance
                    and isinstance(receiver, _ClassRef)
                    and start.cls in receiver.cls.__mro__
                ]
                if found:
                    return reduce(_join_value, found)
            return None
        if ref.bound_attr is not None:
            return self.mapping_call(ref, args, keywords, unpack, env)
        if ref.local_def is not None:
            closure = env if ref.scope is self else ref.closure_env
            return self.discovery.local_body(
                ref, args, keywords, unpack, closure, env, self.call_raised
            )
        method = ref.method
        if ref.explicit_receiver and args:
            receiver = args[0]
            if isinstance(receiver, _ClassRef) and method.owner in receiver.cls.__mro__:
                method = method._replace(receiver=receiver.cls)
        return self.discovery.visit(
            method,
            args=args[ref.explicit_receiver :],
            keywords=keywords,
            unpack=unpack,
            env=env,
            on_raise=self.call_raised,
        )

    def mapping_call(self, ref, args, keywords, unpack, env):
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
        keys = _eval_str(None, args[0]) if args else set()
        for key in keys:
            self.discovery.read(target, key, env)
        if name == "pop" and len(args) == 1 and not keywords and unpack is None:
            self.mapping_exception(target, keys, env)
        if keys and name in {"pop", "setdefault"}:
            operation = _without if name == "pop" else self.setdefault_keys
            env.write(
                target,
                lambda old: reduce(
                    _join_value, (operation(old, frozenset({key})) for key in keys)
                ),
            )
        return None

    @staticmethod
    def setdefault_keys(mapping, keys):
        if isinstance(mapping, _UnionVal):
            return reduce(
                _join_value,
                (_Body.setdefault_keys(item, keys) for item in mapping.variants),
            )
        if isinstance(mapping, _AliasMap):
            return replace(_mask(mapping, keys & mapping.removed), nonempty=True)
        return _mask(mapping, keys)

    @staticmethod
    def reference_value(value):
        if any(value is item for item in (dict, nullcontext, super, setattr, delattr)):
            return _CallableRef(special=value)
        if isinstance(value, type):
            return _ClassRef(value)
        if isfunction(value) and not _is_transformers(value.__module__):
            return _CallableRef(method=_Method(value))
        return _literal(value)

    def attribute(self, node, env):
        receiver = self.expr(node.value, env)
        if isinstance(node.value, ast.Name) and node.value.id not in env:
            module = self.lookup(node.value.id)
            if isinstance(module, ModuleType):
                return self.reference_value(vars(module).get(node.attr, _UNRESOLVED))
        values = [self.bound_attribute(part, node.attr) for part in _variants(receiver)]
        if self.try_depth and None in values:
            self.call_raised(None, env.copy())
        return reduce(_join_value, values)

    @staticmethod
    def bound_attribute(receiver, name):
        if isinstance(receiver, _CELL_TYPES) and name in {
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
        if receiver.instance and name in {"__setattr__", "__delattr__"}:
            return _CallableRef(special=name, bound_instance=receiver)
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
        args=(discovery.config_dict(env) if entry == "from_dict" else None,),
        env=env,
    )
    return discovery.fields
