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
from typing import NamedTuple, Union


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


@dataclass(frozen=True)
class _LocalMap:
    keys: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _KeysView:
    mapping: _AliasMap


@dataclass(frozen=True)
class _Context:
    value: object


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
    bound_alias: _AliasMap = None
    bound_attr: str = None
    special: object = None


@dataclass(frozen=True)
class _CallChoices:
    choices: tuple


_AbstractVal = Union[
    _AliasMap, _LocalMap, _KeysView, _Context, _CallableRef, _CallChoices, None
]
_Env = dict[str, _AbstractVal]


def _join_value(left: _AbstractVal, right: _AbstractVal) -> _AbstractVal:
    if left is right:
        return left
    if isinstance(left, _AliasMap) and isinstance(right, _AliasMap):
        return _AliasMap(left.shadowed & right.shadowed)
    if isinstance(left, _AliasMap) or isinstance(right, _AliasMap):
        return left if isinstance(left, _AliasMap) else right
    if isinstance(left, _LocalMap) and isinstance(right, _LocalMap):
        return _LocalMap(left.keys & right.keys)
    if isinstance(left, _LocalMap) or isinstance(right, _LocalMap):
        return None
    if isinstance(left, _KeysView) and isinstance(right, _KeysView):
        return _KeysView(_join_value(left.mapping, right.mapping))
    if isinstance(left, _KeysView) or isinstance(right, _KeysView):
        return left if isinstance(left, _KeysView) else right
    if isinstance(left, _Context) and isinstance(right, _Context):
        return _Context(_join_value(left.value, right.value))
    if isinstance(left, (_CallableRef, _CallChoices)) or isinstance(
        right, (_CallableRef, _CallChoices)
    ):
        choices = []
        for value in (left, right):
            if isinstance(value, _CallChoices):
                choices.extend(value.choices)
            elif isinstance(value, _CallableRef):
                choices.append(value)
        unique = tuple(dict.fromkeys(choices))
        return unique[0] if len(unique) == 1 else _CallChoices(unique)
    return left if right is None else right if left is None else None


def _join_env(*states: _Env) -> _Env:
    names = set().union(*(state.keys() for state in states))
    return {
        name: reduce(_join_value, (state.get(name) for state in states))
        for name in names
    }


def _mask(mapping, keys):
    if isinstance(mapping, _AliasMap):
        return _AliasMap(mapping.shadowed | keys)
    if isinstance(mapping, _LocalMap):
        return _LocalMap(mapping.keys | keys)
    return None


def _overlay(left, right):
    if isinstance(right, _AliasMap):
        return _AliasMap(right.shadowed)
    if isinstance(right, _LocalMap):
        return _mask(left, right.keys) if left is not None else right
    return left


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
    def __init__(self, *, config=False):
        self.config = config
        self.fields = set()
        self.active = set()

    def read(self, mapping, key):
        if isinstance(mapping, _KeysView):
            mapping = mapping.mapping
        if (
            isinstance(mapping, _AliasMap)
            and key is not None
            and key not in mapping.shadowed
        ):
            self.fields.add(key)

    def bind(self, params, args, keywords, unpack, env):
        positional = [param.name for param in params if param.kind in _POSITIONAL_KINDS]
        supplied = set(positional[: len(args)]) | keywords.keys()
        named = {param.name for param in params if param.kind in _KEYWORD_KINDS}
        if isinstance(unpack, _AliasMap):
            self.fields.update(named - supplied - unpack.shadowed)
        env.update(zip(positional, args))
        env.update((name, value) for name, value in keywords.items() if name in named)
        for param in params:
            if param.kind == Parameter.VAR_KEYWORD:
                env[param.name] = _mask(unpack, frozenset(named | keywords.keys()))

    def visit(self, method, *, unpack=None, args=(), keywords=None):
        if method is None or not isfunction(method.function):
            return None
        function = unwrap(method.function)
        if not isfunction(function):
            return None
        key = (function.__code__, method.owner, method.receiver)
        if key in self.active:
            return None
        self.active.add(key)
        try:
            return self.function_body(method, function, args, keywords or {}, unpack)
        finally:
            self.active.remove(key)

    def function_body(self, method, function, args, keywords, unpack):
        params = list(signature(function).parameters.values())
        receiver = (
            params.pop(0).name if method.receiver is not None and params else None
        )
        env = {}
        self.bind(params, args, keywords, unpack, env)
        if _is_transformers(function.__module__):
            if isinstance(unpack, _AliasMap) and method.receiver is not None:
                self.visit_transformers(method, function.__name__, unpack)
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

    def local_body(self, ref, args, keywords, unpack, closure):
        node = ref.local_def
        key = id(node)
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
            env = {key: value for key, value in closure.items() if key not in locals_}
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

    def visit_transformers(self, method, name, unpack):
        cls = method.receiver
        if name == "from_pretrained":
            if self.config:
                self.visit(
                    _find_method(cls, "get_config_dict"), unpack=unpack, args=(None,)
                )
                self.visit(_find_method(cls, "from_dict"), unpack=unpack, args=(None,))
            else:
                self.visit(
                    _find_method(cls, "_from_pretrained"),
                    unpack=unpack,
                    args=(None, None, None),
                )
        elif name in {"from_dict", "_from_pretrained"}:
            self.visit(_find_method(cls, "__init__"), unpack=unpack)
        elif name == "__init__":
            self.visit(_find_method(cls, "__init__", after=method.owner), unpack=unpack)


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
    def returned(self) -> _AbstractVal:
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
            for states in self.exception_states:
                states.append(env.copy())
            after, stops = self.statement(node, env)
            if after is not env:
                env.clear()
                env.update(after)
            for states in self.exception_states:
                states.append(env.copy())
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
            self.expr(node.test, env)
            truth = _const_truth(node.test)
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
                bound = value.value if isinstance(value, _Context) else None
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
                mapping = self.expr(node.target.value, env)
                self.expr(node.target.slice, env)
                key = _string_key(node.target.slice)
                self.discovery.read(mapping, key)
                self.expr(node.value, env)
                self.mask_item(mapping, key, env)
                return env, False
            previous = self.expr(node.target, env)
            value = self.expr(node.value, env)
            if isinstance(node.op, ast.BitOr):
                value = _overlay(previous, value)
            else:
                value = None
            self.assign(node.target, value, env)
            return env, False
        if isinstance(node, ast.Delete):
            for target in node.targets:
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

    def guard(self, node, env, *, valid):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self.guard(node.operand, env, valid=not valid)
        elif isinstance(node, ast.BoolOp):
            self.boolean(
                node, env, lambda expr, state: self.guard(expr, state, valid=valid)
            )
        elif isinstance(node, ast.Compare):
            self.comparison(node, env, valid=valid)
        else:
            self.expr(node, env)

    @staticmethod
    def merge(*exits):
        surviving = [env for env, stops in exits if not stops]
        return _join_env(*(surviving or [env for env, _ in exits])), not surviving

    def loop(self, node, env):
        if isinstance(node, ast.While):
            self.expr(node.test, env)
            if _const_truth(node.test) is False:
                return self.block(node.orelse, env)
            local = env.copy()
        else:
            self.expr(node.iter, env)
            local = {
                name: value
                for name, value in env.items()
                if name not in _target_names(node.target)
            }
        body, _ = self.block(node.body, local)
        after, _ = self.block(node.orelse, _join_env(env, body))
        return _join_env(env, body, after), False

    def try_block(self, node, env):
        states = [env]
        self.exception_states.append(states)
        try:
            body, body_stops = self.block(node.body, env.copy())
        finally:
            self.exception_states.pop()
        may_env = _join_env(*states)
        exits = [(body, True) if body_stops else self.block(node.orelse, body.copy())]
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
        self.block(node.finalbody, _join_env(may_env, *(state for state, _ in exits)))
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
            local.update(self.pattern_values(case.pattern, subject))
            self.expr(case.guard, local)
            if _const_truth(case.guard) is not False:
                exits.append(self.block(case.body, local))
            if case.guard is None and self.irrefutable(case.pattern):
                return self.merge(*exits)
        return self.merge(*exits, (env, False))

    def pattern_values(self, pattern, subject):
        if isinstance(pattern, ast.MatchAs):
            values = self.pattern_values(pattern.pattern, subject)
            if pattern.name is not None:
                values[pattern.name] = subject
            return values
        if isinstance(pattern, ast.MatchOr):
            return _join_env(
                *(self.pattern_values(branch, subject) for branch in pattern.patterns)
            )
        if isinstance(pattern, ast.MatchMapping) and isinstance(subject, _AliasMap):
            keys = frozenset(
                key for item in pattern.keys if (key := _string_key(item)) is not None
            )
            for key in keys:
                self.discovery.read(subject, key)
            if pattern.rest is not None:
                return {pattern.rest: _mask(subject, keys)}
        return {}

    def irrefutable(self, pattern):
        if isinstance(pattern, ast.MatchAs):
            return pattern.pattern is None or self.irrefutable(pattern.pattern)
        if isinstance(pattern, ast.MatchOr):
            return any(self.irrefutable(branch) for branch in pattern.patterns)
        return False

    def assign(self, target, value, env):
        if isinstance(target, ast.Name) and value is not None:
            env[target.id] = value
            return
        if isinstance(target, ast.Subscript):
            mapping = self.expr(target.value, env)
            self.expr(target.slice, env)
            self.mask_item(mapping, _string_key(target.slice), env)
            return
        self.expr(target, env)
        for name in _target_names(target):
            env.pop(name, None)

    @staticmethod
    def mask_item(mapping, key, env):
        if not isinstance(mapping, (_AliasMap, _LocalMap)) or key is None:
            return
        masked = _mask(mapping, frozenset({key}))
        for name, item in env.items():
            if item is mapping:
                env[name] = masked
            elif isinstance(item, _KeysView) and item.mapping is mapping:
                env[name] = _KeysView(masked)
            elif isinstance(item, _CallableRef) and item.bound_alias is mapping:
                env[name] = _CallableRef(bound_alias=masked, bound_attr=item.bound_attr)

    def expr(self, node, env: _Env) -> _AbstractVal:
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return env[node.id] if node.id in env else self.reference(node)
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
            self.expr(node.test, env)
            truth = _const_truth(node.test)
            if truth is not None:
                return self.expr(node.body if truth else node.orelse, env)
            then, other = env.copy(), env.copy()
            result = _join_value(
                self.expr(node.body, then), self.expr(node.orelse, other)
            )
            env.clear()
            env.update(_join_env(then, other))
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
                self.discovery.read(mapping, _string_key(node.slice))
            return None
        if isinstance(node, ast.Dict):
            return self.mapping_literal(node, env)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return _overlay(self.expr(node.left, env), self.expr(node.right, env))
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
            truth = _const_truth(expr)
            if truth is None or truth == short or index == len(node.values) - 1:
                exits.append(local.copy())
                results.append(value)
            if truth == short:
                break
        env.clear()
        env.update(_join_env(*exits))
        return reduce(_join_value, results)

    def mapping_literal(self, node, env):
        result = _LocalMap()
        for key, value in zip(node.keys, node.values):
            self.expr(key, env)
            part = self.expr(value, env)
            if key is None:
                result = _overlay(result, part)
            elif (name := _string_key(key)) is not None:
                result = _mask(result, frozenset({name}))
        return result

    def comprehension(self, node, env):
        outer = self.comprehension_bindings
        self.comprehension_bindings = outer.copy()
        local = env
        try:
            for gen in node.generators:
                self.expr(gen.iter, local)
                names = _target_names(gen.target)
                self.comprehension_bindings.update(names)
                local = {
                    name: value for name, value in local.items() if name not in names
                }
                for condition in gen.ifs:
                    self.expr(condition, local)
            if isinstance(node, ast.DictComp):
                self.expr(node.key, local)
                self.expr(node.value, local)
            else:
                self.expr(node.elt, local)
        finally:
            self.comprehension_bindings = outer

    def comparison(self, node, env, *, valid=None):
        left = node.left
        for index, (op, right) in enumerate(zip(node.ops, node.comparators)):
            if isinstance(op, (ast.In, ast.NotIn)):
                if index == 0:
                    self.expr(left, env)
                mapping = self.expr(right, env)
                if valid is None or valid == isinstance(op, ast.In):
                    self.discovery.read(mapping, _string_key(left))
            elif valid is not None and isinstance(
                op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)
            ):
                presence = valid == isinstance(op, (ast.IsNot, ast.NotEq))
                if index == 0:
                    self.guard_operand(left, right, env, presence)
                self.guard_operand(right, left, env, presence)
            else:
                if index == 0:
                    self.expr(left, env)
                self.expr(right, env)
            left = right

    def guard_operand(self, operand, other, env, presence):
        if (
            not presence
            and isinstance(other, ast.Constant)
            and other.value is None
            and isinstance(operand, ast.Call)
        ):
            ref = self.expr(operand.func, env)
            if isinstance(ref, _CallableRef) and ref.bound_attr == "get":
                for arg in (*operand.args, *(kw.value for kw in operand.keywords)):
                    self.expr(arg, env)
                return
        self.expr(operand, env)

    def call(self, node, env):
        ref = self.expr(node.func, env)
        args = tuple(self.expr(arg, env) for arg in node.args)
        keywords = {}
        unpack = None
        for keyword in node.keywords:
            value = self.expr(keyword.value, env)
            if keyword.arg is None:
                unpack = _overlay(unpack, value)
            else:
                keywords[keyword.arg] = value
        if isinstance(ref, _CallChoices):
            return reduce(
                _join_value,
                (
                    self.invoke(choice, node, args, keywords, unpack, env)
                    for choice in ref.choices
                ),
            )
        if isinstance(ref, _CallableRef):
            return self.invoke(ref, node, args, keywords, unpack, env)
        return None

    def invoke(self, ref, node, args, keywords, unpack, env):
        if ref.special is dict:
            base = _overlay(_LocalMap(), args[0]) if args else _LocalMap()
            return _mask(_overlay(base, unpack), frozenset(keywords))
        if ref.special is nullcontext:
            return _Context(args[0] if args else keywords.get("enter_result"))
        if ref.bound_attr is not None:
            if ref.bound_attr == "copy":
                return _AliasMap(ref.bound_alias.shadowed)
            if ref.bound_attr == "keys":
                return _KeysView(ref.bound_alias)
            if node.args:
                self.discovery.read(ref.bound_alias, _string_key(node.args[0]))
            return None
        if (
            not isinstance(unpack, _AliasMap)
            and not any(value is not None for value in (*args, *keywords.values()))
            and ref.local_def is None
        ):
            return None
        if ref.local_def is not None:
            closure = env if ref.scope is self else ref.closure_env
            return self.discovery.local_body(ref, args, keywords, unpack, closure)
        method = ref.method
        if ref.explicit_receiver and node.args:
            receiver = self.resolve_class(node.args[0])
            if receiver is not None and method.owner in receiver.__mro__:
                method = method._replace(receiver=receiver)
        return self.discovery.visit(
            method, args=args[ref.explicit_receiver :], keywords=keywords, unpack=unpack
        )

    def reference(self, node):
        if self.method.class_receiver and self.is_receiver(node):
            return _CallableRef(method=_find_method(self.method.receiver, "__init__"))
        return self.reference_value(self.lookup(node.id))

    @staticmethod
    def reference_value(value):
        if value is dict or value is nullcontext:
            return _CallableRef(special=value)
        if isinstance(value, type):
            return _CallableRef(method=_find_method(value, "__init__"))
        if isfunction(value) and not _is_transformers(value.__module__):
            return _CallableRef(method=_Method(value))
        return None

    def attribute(self, node, env):
        receiver = self.expr(node.value, env)
        if isinstance(receiver, _AliasMap) and node.attr in {
            "get",
            "pop",
            "setdefault",
            "copy",
            "keys",
        }:
            return _CallableRef(bound_alias=receiver, bound_attr=node.attr)
        if (
            node.attr == "__func__"
            and isinstance(receiver, _CallableRef)
            and receiver.method is not None
        ):
            return _CallableRef(method=receiver.method, explicit_receiver=1)
        if isinstance(node.value, ast.Name) and node.value.id not in env:
            module = self.lookup(node.value.id)
            if isinstance(module, ModuleType):
                return self.reference_value(vars(module).get(node.attr))
        cls = self.method.receiver
        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "super"
        ):
            args = node.value.args
            if (
                cls is None
                or args
                and (len(args) != 2 or self.resolve_class(args[1]) is not cls)
            ):
                return None
            start = self.method.owner if not args else self.resolve_class(args[0])
            if start is not None:
                return _CallableRef(method=_find_method(cls, node.attr, after=start))
            return None
        base = self.resolve_class(node.value)
        if base is None:
            return None
        method = _find_method(base, node.attr)
        if method is None:
            return None
        descriptor = vars(method.owner)[node.attr]
        unbound = not self.is_receiver(node.value) and not isinstance(
            descriptor, (classmethod, staticmethod)
        )
        return _CallableRef(method=method, explicit_receiver=int(unbound))

    def resolve_class(self, expr):
        if not isinstance(expr, ast.Name):
            return None
        if self.is_receiver(expr):
            return self.method.receiver
        value = self.lookup(expr.id)
        return value if isinstance(value, type) else None

    def is_receiver(self, expr):
        return (
            isinstance(expr, ast.Name)
            and expr.id == self.receiver_name
            and expr.id not in self.comprehension_bindings
        )


def _kwargs_lookup_keys(method):
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    discovery = _FieldDiscovery()
    discovery.visit(_Method(method), unpack=_AliasMap())
    return discovery.fields


def _loader_fields(cls, *, config=False, entry="from_pretrained"):
    discovery = _FieldDiscovery(config=config)
    discovery.visit(_find_method(cls, entry), unpack=_AliasMap(), args=(None,))
    return discovery.fields
