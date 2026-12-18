"""Isolated MoE iterator used by the pilot and the shared final judge."""
import ast, hashlib, inspect, textwrap
from types import MethodType
from contextlib import contextmanager


def ensure(ok, message):
    if not ok:
        raise SystemExit(message)


def active(ids, count):
    # In the 1-token decode step only, skip empty experts in ascending index order.
    if ids.shape[0] != 1:
        return range(count)
    return sorted(set(ids[0].tolist()))


def variant(func):
    # Only the iterator of one loop in a private function copy is changed.
    # Use the original operations for gating, weighting and reduction.
    src = textwrap.dedent(inspect.getsource(func))
    tree = ast.parse(src)
    (fn,) = tree.body
    ensure(
        isinstance(fn, ast.FunctionDef)
        and not fn.decorator_list
        and not func.__closure__,
        "当前 forward 带有额外封装，跳过测试。",
    )
    loops = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.For)
        and ast.unparse(n.target) == "expert_idx"
        and ast.unparse(n.iter) == "range(self.num_experts)"
    ]
    ensure(
        len(loops) == 1
        and "torch.where(expert_mask[expert_idx])" in ast.unparse(fn)
        and "selected_experts" in src
        and "self.experts[expert_idx]" in src,
        "当前路由实现与测试预期不符，不进行替换。",
    )
    stmt = loops[0]
    stmt.iter = ast.parse(
        "_bench_indices(selected_experts, self.num_experts)", mode="eval"
    ).body
    namespace = dict(func.__globals__, _bench_indices=active)
    exec(
        compile(ast.fix_missing_locations(tree), "<single-token experiment>", "exec"),
        namespace,
    )
    print(
        "源码",
        inspect.getfile(func),
        "原始 forward 摘要",
        hashlib.sha256(src.encode()).hexdigest()[:16],
    )
    return namespace[fn.name]


@contextmanager
def use(blocks, fn):
    old = []
    try:
        for layer in blocks:
            old.append((layer, vars(layer).get("forward")))
            layer.forward = MethodType(fn, layer)
        yield
    finally:
        for layer, previous in old:
            if previous is None:
                del layer.forward
            else:
                layer.forward = previous


