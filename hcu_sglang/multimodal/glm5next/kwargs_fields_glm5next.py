# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
from inspect import Parameter, getclosurevars, getsource, isfunction, signature, unwrap
from symtable import symtable
from textwrap import dedent
from typing import NamedTuple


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


def _is_alias(expr, aliases):
    if isinstance(expr, ast.Name):
        return expr.id in aliases
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id == "dict":
            return any(
                _is_alias(arg, aliases)
                for arg in [
                    *expr.args,
                    *(kw.value for kw in expr.keywords if kw.arg is None),
                ]
            )
        return (
            _attribute(expr.func, "copy")
            and not (expr.args or expr.keywords)
            and (_is_alias(expr.func.value, aliases))
        )
    if isinstance(expr, ast.Dict):
        return any(
            key is None and _is_alias(value, aliases)
            for key, value in zip(expr.keys, expr.values)
        )
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _is_alias(expr.left, aliases) or _is_alias(expr.right, aliases)
    if isinstance(expr, ast.IfExp):
        return _is_alias(expr.body, aliases) or _is_alias(expr.orelse, aliases)
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
        return any(_is_alias(value, aliases) for value in expr.values)
    return isinstance(expr, ast.NamedExpr) and _is_alias(expr.value, aliases)


def _attribute(expr, name):
    return isinstance(expr, ast.Attribute) and expr.attr == name


class _Method(NamedTuple):
    function: object
    owner: object = None
    receiver: object = None
    class_receiver: bool = False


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


class _FieldDiscovery:
    def __init__(self, *, config=False):
        self.config = config
        self.fields = set()
        self.visited = set()

    def loader(self, cls):
        self.visit(_find_method(cls, "from_pretrained"), unpack=True, args=(False,))

    def visit(self, method, *, unpack=False, args=(), keywords=None, root=False):
        if method is None or not isfunction(method.function):
            return
        function = unwrap(method.function)
        if not isfunction(function):
            return
        params = list(signature(function).parameters.values())
        receiver_name = (
            params.pop(0).name if method.receiver is not None and params else None
        )
        positional = [
            param.name
            for param in params
            if param.kind
            in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        ]
        aliases = {name for name, alias in zip(positional, args) if alias}
        if keywords:
            aliases.update(
                param.name
                for param in params
                if param.kind in _KEYWORD_KINDS and keywords.get(param.name)
            )
        if unpack:
            supplied = set(positional[: len(args)]) | (keywords or {}).keys()
            self.fields.update(
                param.name
                for param in params
                if param.kind in _KEYWORD_KINDS and param.name not in supplied
            )
        if unpack or root:
            aliases.update(
                param.name for param in params if param.kind == Parameter.VAR_KEYWORD
            )
        key = (
            function.__code__,
            method.owner,
            method.receiver,
            frozenset(aliases),
            unpack,
        )
        if key in self.visited:
            return
        self.visited.add(key)
        if _is_transformers(function.__module__):
            if unpack and method.receiver is not None:
                self.visit_transformers(method, function.__name__)
            return
        if not aliases:
            return
        try:
            source = dedent(getsource(function))
            definition = ast.parse(source).body[0]
        except (OSError, TypeError, SyntaxError, IndexError):
            return
        if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
            locals_ = function.__code__.co_varnames + function.__code__.co_cellvars
            try:
                tables = symtable(source, function.__code__.co_filename, "exec")
                table = next(
                    table
                    for table in tables.get_children()
                    if table.get_name() == definition.name
                )
                locals_ = table.get_locals()
            except (SyntaxError, StopIteration):
                pass
            body = _Body(self, method, receiver_name, function, locals_)
            body.block(definition.body, aliases)

    def visit_transformers(self, method, name):
        cls = method.receiver
        if name == "from_pretrained":
            if self.config:
                self.visit(
                    _find_method(cls, "get_config_dict"), unpack=True, args=(False,)
                )
                self.visit(_find_method(cls, "from_dict"), unpack=True, args=(False,))
            else:
                self.visit(
                    _find_method(cls, "_from_pretrained"),
                    unpack=True,
                    args=(False, False, False),
                )
        elif name in {"from_dict", "_from_pretrained"}:
            self.visit(_find_method(cls, "__init__"), unpack=True)
        elif name == "__init__":
            self.visit(_find_method(cls, "__init__", after=method.owner), unpack=True)


class _Body:
    def __init__(self, discovery, method, receiver_name, function, locals_):
        self.discovery = discovery
        self.method = method
        self.receiver_name = receiver_name
        self.globals = function.__globals__
        self.locals = locals_
        self.nonlocals = (
            getclosurevars(function).nonlocals if function.__closure__ else {}
        )
        self.comprehension_bindings = set()

    def lookup(self, name):
        if name not in self.locals and name not in self.comprehension_bindings:
            return self.nonlocals.get(name, self.globals.get(name))

    def block(self, statements, aliases):
        for node in statements:
            aliases, stops = self.statement(node, aliases)
            if stops:
                return aliases, True
        return aliases, False

    def statement(self, node, aliases):
        if isinstance(node, ast.Assert):
            return aliases, False
        if isinstance(node, ast.If):
            if len(node.body) == 1 and isinstance(node.body[0], ast.Raise):
                error = node.body[0].exc
                error = error.func if isinstance(error, ast.Call) else error
                if isinstance(error, ast.Name) and error.id == "AssertionError":
                    return self.block(node.orelse, aliases)
            self.expr(node.test, aliases)
            if isinstance(node.test, ast.Constant):
                return self.block(
                    node.body if node.test.value else node.orelse, aliases
                )
            return self.merge(
                self.block(node.body, aliases.copy()),
                self.block(node.orelse, aliases.copy()),
            )
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            if isinstance(node, ast.While):
                self.expr(node.test, aliases)
                if isinstance(node.test, ast.Constant) and not node.test.value:
                    return self.block(node.orelse, aliases)
                body_aliases = aliases.copy()
            else:
                self.expr(node.iter, aliases)
                body_aliases = aliases - _target_names(node.target)
            body, _ = self.block(node.body, body_aliases)
            after, _ = self.block(node.orelse, aliases | body)
            return aliases | body | after, False
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.expr(item.context_expr, aliases)
                aliases.difference_update(_target_names(item.optional_vars))
            return self.block(node.body, aliases)
        if isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            return self.try_block(node, aliases)
        if hasattr(ast, "Match") and isinstance(node, ast.Match):
            self.expr(node.subject, aliases)
            exits = [(aliases, False)]
            for case in node.cases:
                bindings = {
                    item.name
                    for item in ast.walk(case.pattern)
                    if isinstance(item, (ast.MatchAs, ast.MatchStar))
                } | {
                    item.rest
                    for item in ast.walk(case.pattern)
                    if isinstance(item, ast.MatchMapping)
                }
                local = aliases - bindings
                self.expr(case.guard, local)
                exits.append(self.block(case.body, local))
            return self.merge(*exits)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if node.value is not None:
                self.expr(node.value, aliases)
                targets = (
                    node.targets if isinstance(node, ast.Assign) else (node.target,)
                )
                self.assign(targets, node.value, aliases, getattr(node, "op", None))
            return aliases, False
        if isinstance(node, ast.Delete):
            aliases.difference_update(
                *(_target_names(target) for target in node.targets)
            )
        self.expr(node, aliases)
        return aliases, isinstance(
            node, (ast.Return, ast.Raise, ast.Break, ast.Continue)
        )

    @staticmethod
    def merge(*exits):
        surviving = [aliases for aliases, stops in exits if not stops]
        return set().union(
            *(surviving or [aliases for aliases, _ in exits])
        ), not surviving

    def try_block(self, node, aliases):
        body, body_stops = self.block(node.body, aliases.copy())
        exits = [(body, True) if body_stops else self.block(node.orelse, body.copy())]
        for handler in node.handlers:
            local = aliases | body
            self.expr(handler.type, local)
            local.discard(handler.name)
            after, stops = self.block(handler.body, local)
            after.discard(handler.name)
            exits.append((after, stops))
        merged, stops = self.merge(*exits)
        if not node.finalbody:
            return merged, stops
        self.block(node.finalbody, body | set().union(*(state for state, _ in exits)))
        after, final_stops = self.block(node.finalbody, merged)
        return after, stops or final_stops

    def assign(self, targets, value, aliases, operator=None):
        value_is_alias = _is_alias(value, aliases)
        for target in targets:
            if isinstance(target, ast.Name):
                if (
                    operator is None
                    and value_is_alias
                    or isinstance(operator, ast.BitOr)
                    and (value_is_alias or target.id in aliases)
                ):
                    aliases.add(target.id)
                else:
                    aliases.discard(target.id)
            else:
                self.expr(target, aliases)
                aliases.difference_update(_target_names(target))

    def expr(self, node, aliases):
        if node is None:
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for value in (
                *getattr(node, "decorator_list", ()),
                *node.args.defaults,
                *node.args.kw_defaults,
            ):
                self.expr(value, aliases)
            aliases.discard(getattr(node, "name", None))
            return
        if isinstance(node, ast.ClassDef):
            for value in (
                *node.decorator_list,
                *node.bases,
                *(kw.value for kw in node.keywords),
            ):
                self.expr(value, aliases)
            aliases.discard(node.name)
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            self.comprehension(node, aliases)
            return
        if isinstance(node, ast.NamedExpr):
            self.expr(node.value, aliases)
            self.assign((node.target,), node.value, aliases)
            return
        if isinstance(node, ast.IfExp):
            self.expr(node.test, aliases)
            then, other = aliases.copy(), aliases.copy()
            self.expr(node.body, then)
            self.expr(node.orelse, other)
            aliases.clear()
            aliases.update(then, other)
            return
        if isinstance(node, ast.BoolOp):
            self.expr(node.values[0], aliases)
            local = aliases.copy()
            for value in node.values[1:]:
                self.expr(value, local)
                aliases.update(local)
            return
        if isinstance(node, ast.Call):
            self.call(node, aliases)
            return
        if isinstance(node, ast.Compare):
            self.comparison(node, aliases)
            return
        for child in ast.iter_child_nodes(node):
            self.expr(child, aliases)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and _is_alias(node.value, aliases)
        ):
            self.add_key(node.slice)

    def comprehension(self, node, aliases):
        outer_bindings = self.comprehension_bindings
        self.comprehension_bindings = outer_bindings.copy()
        local = aliases
        for gen in node.generators:
            self.expr(gen.iter, local)
            names = _target_names(gen.target)
            self.comprehension_bindings.update(names)
            local = local - names
            for condition in gen.ifs:
                self.expr(condition, local)
        if isinstance(node, ast.DictComp):
            self.expr(node.key, local)
            self.expr(node.value, local)
        else:
            self.expr(node.elt, local)
        self.comprehension_bindings = outer_bindings

    def comparison(self, node, aliases):
        left = node.left
        self.expr(left, aliases)
        for op, right in zip(node.ops, node.comparators):
            self.expr(right, aliases)
            target = right
            if (
                isinstance(right, ast.Call)
                and _attribute(right.func, "keys")
                and not (right.args or right.keywords)
            ):
                target = right.func.value
            if isinstance(op, (ast.In, ast.NotIn)) and _is_alias(target, aliases):
                self.add_key(left)
            left = right

    def add_key(self, key):
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            self.discovery.fields.add(key.value)

    def call(self, node, aliases):
        self.expr(node.func, aliases)
        own_lookup = isinstance(node.func, ast.Attribute) and _is_alias(
            node.func.value, aliases
        )
        args = []
        for arg in node.args:
            self.expr(arg, aliases)
            args.append(_is_alias(arg, aliases))
        keywords = {}
        unpack = False
        for keyword in node.keywords:
            self.expr(keyword.value, aliases)
            alias = _is_alias(keyword.value, aliases)
            if keyword.arg is None:
                unpack |= alias
            else:
                keywords[keyword.arg] = alias
        if own_lookup and node.func.attr in {"get", "pop", "setdefault"} and node.args:
            self.add_key(node.args[0])
        if unpack or any(args) or any(keywords.values()):
            method, explicit_receiver = self.resolve(node)
            self.discovery.visit(
                method, unpack=unpack, args=args[explicit_receiver:], keywords=keywords
            )

    def resolve(self, call):
        func = call.func
        cls = self.method.receiver
        if isinstance(func, ast.Name):
            if self.method.class_receiver and self.is_receiver(func):
                return _find_method(cls, "__init__"), 0
            helper = self.lookup(func.id)
            if isinstance(helper, type):
                return _find_method(helper, "__init__"), 0
            if isfunction(helper) and not _is_transformers(helper.__module__):
                return _Method(helper), 0
        if not isinstance(func, ast.Attribute):
            return None, 0
        if (
            isinstance(func.value, ast.Call)
            and isinstance(func.value.func, ast.Name)
            and func.value.func.id == "super"
        ):
            if cls is None:
                return None, 0
            args = func.value.args
            if args and (len(args) != 2 or self.resolve_class(args[1]) is not cls):
                return None, 0
            start = self.method.owner if not args else self.resolve_class(args[0])
            if start is not None:
                return _find_method(cls, func.attr, after=start), 0
            return None, 0
        unbound = func.attr == "__func__" and isinstance(func.value, ast.Attribute)
        method = func.value if unbound else func
        if cls is not None and self.is_receiver(method.value):
            return _find_method(cls, method.attr), int(unbound)
        base = self.resolve_class(method.value)
        if base is None:
            return None, 0
        resolved = _find_method(base, method.attr)
        if resolved is None:
            return None, 0
        descriptor = vars(resolved.owner)[method.attr]
        explicit = unbound or not isinstance(descriptor, (classmethod, staticmethod))
        if (
            explicit
            and cls is not None
            and call.args
            and self.resolve_class(call.args[0]) is cls
        ):
            resolved = resolved._replace(receiver=cls)
        return resolved, int(explicit)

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
    discovery.visit(_Method(method), root=True)
    return discovery.fields


def _loader_fields(cls, *, config=False):
    discovery = _FieldDiscovery(config=config)
    discovery.loader(cls)
    return discovery.fields
