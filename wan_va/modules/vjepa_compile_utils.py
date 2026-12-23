"""Opt-in removal of the deprecated, default-only SDPA scope in hub models."""
import ast
import inspect
import textwrap
from types import MethodType

import torch


def remove_default_sdpa_scopes(model):
    # The upstream deprecated scope enables all four backends. Removing it is
    # equivalent only when the surrounding process also enables all four.
    getters = ("flash_sdp_enabled", "mem_efficient_sdp_enabled",
               "math_sdp_enabled", "cudnn_sdp_enabled")
    if not all(getattr(torch.backends.cuda, name)() for name in getters):
        raise RuntimeError("VJEPA SDPA scope removal requires all default backends enabled")

    class RemoveDefaultScope(ast.NodeTransformer):
        count = 0

        def visit_With(self, node):
            self.generic_visit(node)
            if len(node.items) == 1:
                call = node.items[0].context_expr
                if (isinstance(call, ast.Call) and not call.args and not call.keywords
                        and ast.unparse(call.func) == "torch.backends.cuda.sdp_kernel"):
                    self.count += 1
                    return node.body
            return node

    replacements = {}
    count = 0
    for module in model.modules():
        if type(module).__name__ not in {"RoPEAttention", "Attention"}:
            continue
        original = type(module).forward
        if original not in replacements:
            tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
            transform = RemoveDefaultScope()
            tree = ast.fix_missing_locations(transform.visit(tree))
            if transform.count != 1:
                raise RuntimeError(f"Expected one default SDPA scope in {type(module).__name__}")
            namespace = dict(original.__globals__)
            exec(compile(tree, original.__code__.co_filename + ".no_sdpa_scope", "exec"), namespace)
            replacements[original] = namespace[original.__name__]
        module.forward = MethodType(replacements[original], module)
        count += 1
    if not count:
        raise RuntimeError("No supported VJEPA attention modules found")
    return count
