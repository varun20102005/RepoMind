"""Bounded static evidence for common repository questions."""
import ast
import re
from pathlib import PurePosixPath
from backend import focus, graph, stack


def hit(file, line, text, end=None):
    return dict(file_path=file, start_line=line, end_line=end or line, content=text)


def python_tree(source):
    try:
        return ast.parse(source)
    except (ValueError, SyntaxError, RecursionError):
        return None


def callers(path, symbol):
    results = []
    for file, doc in focus.docs(path).items():
        if not file.endswith(".py"):
            continue
        tree = python_tree(doc["content"])
        if tree is None:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", None))
            if name == symbol:
                results.append(hit(file,node.lineno,
                    f"Possible call to {symbol} by name. Binding unverified.\n" +
                    doc["content"].splitlines()[node.lineno-1][:220]))
                if len(results) == 20:
                    return results
    return results


def intent(question):
    q = question.lower().strip(" .!?")
    if re.fullmatch(r"how does (?:the |this )?back[ -]?end work|(?:explain|describe) (?:the )?request flow|"
                    r"what happens when (?:a |the )?user (?:submits|sends|makes) a request",q):
        return "backend" if "end work" in q else "request"
    if re.fullmatch(r"why is (?:this |the )?database used|what is (?:this |the )?database used for", q):
        return "storage"
    if re.search(r"\bdatabase\b",q) and re.search(r"goes down|outage|unavailable|fails",q):
        return "outage"


def trace(path, topic):
    docs = focus.docs(path)
    patterns = {
        "request": r"^\s*(?:@\w+|app|router|server)\.(?:get|post|put|delete|include_router|use|route)\s*\(",
        "storage": r"\b(?:create_engine|create_async_engine|__tablename__|sqlite3.connect|MongoClient|Redis.from_url|create_pool|new Pool)\b",
        "outage": r"\b(?:pool_pre_ping|connect_timeout|OperationalError|DBAPIError|RedisError|ConnectionError|rollback|retry_on_timeout)\b"
    }
    patterns["backend"] = r"^\s*(?:from (?:fastapi|flask|django)|\w+\s*=\s*(?:FastAPI|Flask|express)\(|\w+\.include_router\()"
    regex = re.compile(patterns[topic])
    results = []
    def priority(name):
        return (PurePosixPath(name).stem not in ("main","app","server","database","index"),name)
    for file in sorted(docs,key=priority):
        if not file.endswith((".py",".js",".ts")) or is_test(file):
            continue
        lines = docs[file]["content"].splitlines()
        count = 0
        for i,line in enumerate(lines):
            if line.lstrip().startswith(("#","//")) or not regex.search(line):
                continue
            end = min(i+6,len(lines))
            results.append(hit(file,i+1,"\n".join(lines[i:end])[:700],end))
            count += 1
            if count == 2:
                break
        if len(results)>=7:
            break
    if not results:
        return []
    if topic in ("request","backend"):
        out,_ = graph.build(path)
        root = results[0]["file_path"]
        for dest,line in list(out.get(root,{}).items())[:5]:
            results.append(hit(root,line,f"{root} references {dest}. " +
                               docs[root]["content"].splitlines()[line-1][:180]))
    results[0]["summary"] = {
        "backend":"Backend framework and module references. Start at the first file and follow the imports below.",
        "request":"Possible entry points and handlers, followed by imports from the first file. Static references cannot establish the order of execution.",
        "storage":"These excerpts show storage connections or model declarations. The reason for choosing a particular database is unverified.",
        "outage":"Possible failure handling and connection settings. These lines alone cannot establish whether requests succeed during an outage."
    }[topic]
    return results


def is_test(file):
    p = PurePosixPath(file)
    return bool({"tests","test","__tests__","e2e"} & set(p.parts) or p.name.startswith("test_")
                or re.search(r"(?:\.spec|\.test|_test)\.",p.name))


def design(path):
    facts,_,_ = stack.inventory(path)
    results = []
    for group in ("backend","database","ui","declared"):
        for name,(file,line) in facts[group].items():
            if not line or len(results)>=10:
                continue
            results.append(hit(file,line,f"{name} ({group}) · verify its role against traffic, deployment and maintenance costs."))
    outgoing,_ = graph.build(path)
    modules = [name for name in outgoing if not is_test(name)]
    if modules:
        root = max(modules,key=lambda f:len(outgoing[f]))
        deps = outgoing[root]
        results.append(hit(root,min(deps.values()),f"{root} references {len(deps)} indexed files. "
            "Review whether those responsibilities change independently before splitting modules."))
    if not results:
        for file in focus.docs(path):
            if PurePosixPath(file).name in ("pyproject.toml","package.json","Cargo.toml","go.mod"):
                results.append(hit(file,1,"Check the package manifest and runtime imports before treating development tools as production dependencies."))
                break
    if results:
        results[0]["summary"] = ("Design review · The indexed code alone cannot establish overengineering. "
            "Check these dependencies against actual requirements before removing anything.")
    return results


def candidates(path):
    seen = {}
    for file,doc in focus.docs(path).items():
        if not file.endswith(".py") or is_test(file):
            continue
        tree = python_tree(doc["content"])
        if tree is None:
            continue
        used = {node.id for node in ast.walk(tree) if isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load)}
        exports = {node.value for node in ast.walk(tree) if isinstance(node,ast.Constant) and isinstance(node.value,str)}
        lines = doc["content"].splitlines()
        for node in tree.body:
            if isinstance(node,(ast.Import,ast.ImportFrom)) and not file.endswith("__init__.py") and getattr(node,"module",None)!="__future__":
                comment = " ".join(lines[node.lineno-1:node.end_lineno])
                if re.search(r"#.*(?:register|noqa|side.effect|re.export|unused-import)",comment,re.I):
                    continue
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    if name!="*" and name not in used and name not in exports:
                        yield hit(file,node.lineno,f"Low · {name} has no direct references here. Check re-exports, annotations and side effects before removing it.")
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and len(node.body)>=4:
                try:
                    key = tuple(ast.dump(stmt) for stmt in node.body)
                except RecursionError:
                    continue
                if key in seen:
                    other,line = seen[key]
                    yield hit(file,node.lineno,f"Medium · Body matches {other} L{line}. Compare contracts and tests before extracting shared logic.",node.end_lineno)
                else:
                    seen[key] = file,node.lineno


def review(path, question):
    q = question.lower()
    if "engineer" in q:
        return design(path)
    if "improvement" in q:
        from backend.workflows import run
        results = [h for h in run(path,"review") if "file_path" in h]
        if not results:
            results = design(path)
            for h in results:
                h["content"] += " Add a test documenting the expected behavior before refactoring."
        if results:
            results[0]["summary"] = "Suggested improvements · review these leads and test any change before applying it."
        return results
    from itertools import islice
    hits = list(islice(candidates(path),20))
    if hits:
        hits[0]["summary"] = "Possible cleanup · Python imports and repeated function bodies. No automatic changes."
    return hits
