"""Apply explicit prompt constraints to simple Python drafts without executing them."""
import ast
import re


def repair(question, draft):
    """Return the original on ambiguity. Only rewrite single, uncommented functions."""
    if not re.search(r'\bpython\b', question, re.I) or len(draft) > 32000 or '#' in draft:
        return draft, []
    sig = re.search(r'\bfunction\s+\x60?([A-Za-z_]\w*)\(\s*(\w+)\s*\)', question, re.I)
    if not sig or re.search(r'\b(?:not|except|unless|never|rather than|instead of)\b', question, re.I):
        return draft, []
    name, arg = sig.groups()
    fence = re.fullmatch(r'(\s*\x60{3}(?:python|py)?[ \t]*\n)(.*?)(\n\x60{3}\s*)', draft, re.S | re.I)
    code = fence[2] if fence else draft
    try:
        tree = ast.parse(code)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return draft, []
        fn = tree.body[0]
        if (fn.name != name or fn.decorator_list or [a.arg for a in fn.args.args] != [arg]
                or fn.args.posonlyargs or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg):
            return draft, []
        edits = set()
        body = fn.body
        if ast.get_docstring(fn) is not None:
            body = body[1:]
        if len(body) == 1 and isinstance(body[0], ast.Return):
            expr = body[0].value
            if (isinstance(expr, ast.Compare) and len(expr.ops) == 1
                    and isinstance(expr.ops[0], (ast.Eq, ast.NotEq))
                    and re.search(r'\bignor(?:e|ing) (?:case and spaces|spaces and case)\b', question, re.I)):
                sides = [ast.unparse(expr.left), ast.unparse(expr.comparators[0])]
                parts = [s.replace('.lower()', '').replace('.casefold()', '') for s in sides]
                if set(parts) == {arg, arg + '[::-1]'}:
                    clean = f"{arg}.replace(' ', '').casefold()"
                    expr.left, expr.comparators[0] = [
                        ast.parse(clean + p[len(arg):], mode='eval').body for p in parts
                    ]
                    edits.add('case and spaces')
        while len(body) == 1 and isinstance(body[0], ast.If):
            branch = body[0]
            body = branch.orelse
            test = branch.test
            if (not isinstance(test, ast.Compare) or len(test.ops) != 1
                    or not isinstance(test.ops[0], ast.Eq) or not isinstance(test.left, ast.Name)
                    or test.left.id != arg or len(branch.body) != 1 or not isinstance(branch.body[0], ast.Return)):
                continue
            rhs, value = test.comparators[0], branch.body[0].value
            if not isinstance(rhs, ast.Constant) or type(rhs.value) is not int or not isinstance(value, ast.Constant):
                continue
            n = rhs.value
            expected = set(re.findall(rf'\b{name}\(\s*{n}\s*\)\s*={{1,2}}\s*(-?\d+)(?=\s*[,;)]|\s*$|\.(?:\s|$))', question))
            if len(expected) == 1 and type(value.value) is int:
                target = int(expected.pop())
                if target != value.value:
                    value.value = target
                    edits.add('explicit value')
            elif n > 0 and isinstance(value.value, str) and re.search(
                    rf"""['"]{re.escape(value.value)}['"]\s+if\s+(?:{arg}\s+is\s+)?divisible by {n}(?=\s*[,;]|\.(?:\s|$)|\s*$)""", question):
                branch.test = ast.parse(f'{arg} % {n} == 0', mode='eval').body
                edits.add('divisibility')
        if not edits:
            return draft, []
        revised = ast.unparse(tree)
        ast.parse(revised)
        return (fence[1] + revised + fence[3] if fence else revised), sorted(edits)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return draft, []
