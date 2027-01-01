"""Extract declaration spans from indexed source without executing repository code."""
from functools import lru_cache
from importlib import import_module
from pathlib import PurePosixPath
from tree_sitter import Language, Parser

GRAMMARS = {
    ".js": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "tsx",
    ".go": "go", ".rs": "rust", ".java": "java",
}
DECLARATIONS = set("""
    function_declaration generator_function_declaration method_definition
    class_declaration abstract_class_declaration interface_declaration
    method_signature function_signature type_alias_declaration enum_declaration
    constructor_declaration record_declaration method_declaration type_spec
    function_item function_signature_item struct_item enum_item trait_item type_item
""".split())


@lru_cache(maxsize=6)
def grammar(name):
    if name in ("typescript", "tsx"):
        module = import_module("tree_sitter_typescript")
        return Language(getattr(module, "language_" + name)())
    return Language(import_module("tree_sitter_" + name).language())


def owner(node):
    if node.type == "impl_item":
        target = node.child_by_field_name("type")
    elif node.type == "method_declaration" and node.child_by_field_name("receiver"):
        receiver = node.child_by_field_name("receiver")
        if not receiver.named_children:
            return ""
        target = receiver.named_children[0].child_by_field_name("type")
    else:
        return ""
    while target and target.type in ("pointer_type", "generic_type", "reference_type"):
        target = target.child_by_field_name("type") or target.named_child(0)
    return target.text.decode() if target else ""


def declarations(path, content):
    language = GRAMMARS.get(PurePosixPath(path).suffix)
    if not language:
        return
    root = Parser(grammar(language)).parse(content.encode()).root_node
    stack = [(root, ())]
    while stack:
        node, scope = stack.pop()
        if node.is_error:
            continue
        parent = owner(node)
        if parent:
            scope = (*scope, parent)
        value = node.child_by_field_name("value")
        if node.type in DECLARATIONS or (
            node.type in {"variable_declarator", "field_definition", "public_field_definition"}
            and value and value.type in {"arrow_function", "function_expression", "generator_function"}
        ):
            name = node.child_by_field_name("name") or node.child_by_field_name("property")
            if name and not name.is_missing and name.type not in ("object_pattern", "array_pattern"):
                scope = (*scope, name.text.decode())
                yield ".".join(scope), node.start_point.row + 1, node.end_point.row + 1
        stack.extend((child, scope) for child in reversed(node.named_children))


def lookup(docs, symbol):
    short = symbol.rsplit(".", 1)[-1]
    for path, doc in docs.items():
        if PurePosixPath(path).suffix in GRAMMARS and short in doc["content"]:
            for name, start, end in declarations(path, doc["content"]):
                if name == symbol or name.endswith("." + symbol):
                    yield name, path, start, end
