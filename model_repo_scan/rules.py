import json
from collections import deque
import re
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from model_repo_scan.source import CONFIG_NAMES, JSON_LIMIT, Member, Source


class Finding(NamedTuple):
    where: str
    rule: str
    detail: str
    info: bool


DRIVE = re.compile(r"[A-Za-z]:")
DRIVE_ROOT = re.compile(r"[A-Za-z]:[\\/]")
SPLIT = re.compile(r"[\\/]")


class JsonProblem(Exception):
    pass


def show(text: str) -> str:
    cleaned = "".join(ch if " " <= ch <= "~" else "?" for ch in text)
    return cleaned if len(cleaned) <= 40 else cleaned[:40] + "..."


def no_duplicates(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JsonProblem("duplicate key")
        result[key] = value
    return result


def no_constant(name: str) -> Any:
    raise JsonProblem("invalid JSON")


def parse_config(data: bytes) -> Any:
    if len(data) > JSON_LIMIT:
        raise JsonProblem("too large")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise JsonProblem("not valid UTF-8")
    if text.startswith("\ufeff"):
        text = text[1:]
    try:
        value = json.loads(text, object_pairs_hook=no_duplicates, parse_constant=no_constant)
    except JsonProblem:
        raise
    except (ValueError, RecursionError):
        raise JsonProblem("invalid JSON")
    if not isinstance(value, dict):
        raise JsonProblem("not an object")
    return value


def segments(path: str) -> List[str]:
    return SPLIT.split(path)


def is_absolute(path: str) -> bool:
    return path.startswith("/") or path.startswith("\\") or DRIVE.match(path) is not None


def escapes(base: List[str], target: str) -> bool:
    if is_absolute(target):
        return True
    stack = list(base)
    for part in segments(target):
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                return True
            stack.pop()
        else:
            stack.append(part)
    return False



def unsafe_link_target(base: List[str], target: str, links: Dict[Tuple[str, ...], Optional[str]]) -> bool:
    if is_absolute(target) or len(target) > 4096 or len(base) > 256:
        return True
    stack = [part.casefold() for part in base]
    remaining = deque(segments(target))
    expansions = 0
    steps = 0
    while remaining:
        steps += 1
        if steps > 256 or len(stack) > 256:
            return True
        part = remaining.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                return True
            stack.pop()
            continue
        stack.append(part.casefold())
        key = tuple(stack)
        if key not in links:
            continue
        link_target = links[key]
        # Ambiguous names and loops cannot be proven safe.
        if link_target is None or len(link_target) > 4096 or is_absolute(link_target):
            return True
        expansions += 1
        if expansions > 40:
            return True
        stack.pop()
        remaining.extendleft(reversed(segments(link_target)))
    return False


def bad_name(name: str) -> bool:
    return (
        "/" in name or "\\" in name or ".." in name or "\x00" in name or DRIVE.match(name) is not None
    )


def bad_path_value(value: str) -> bool:
    return (
        value.startswith("/") or value.startswith("\\") or DRIVE_ROOT.match(value) is not None
        or ".." in segments(value)
    )


def member_findings(members: List[Member]) -> List[Finding]:
    out: List[Finding] = []
    # Do not assume a link's lexical parent is a real directory. Extraction
    # may resolve any member through a link, including one listed later.
    link_tree: Dict[str, Any] = {}
    for member in members:
        parts = segments(member.name)
        if member.kind != "symlink" or is_absolute(member.name) or ".." in parts:
            continue
        node = link_tree
        for part in parts:
            if part not in ("", "."):
                node = node.setdefault(part.casefold(), {})
        node[""] = True
    links: Dict[Tuple[str, ...], Optional[str]] = {}
    for member in members:
        parts = segments(member.name)
        if member.kind != "symlink" or is_absolute(member.name) or ".." in parts:
            continue
        key = tuple(p.casefold() for p in parts if p not in ("", "."))
        if key in links:
            links[key] = None
        else:
            links[key] = member.target
    for member in members:
        where = show(member.name)
        parts = segments(member.name)
        normalized = [part.casefold() for part in parts if part not in ("", ".")]
        node = link_tree
        for part in normalized[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                break
            node = child
            if "" in node:
                out.append(Finding(where, "archive-escape", "member has a symlink ancestor", False))
                break
        if is_absolute(member.name):
            out.append(Finding(where, "archive-escape", "absolute path", False))
        elif ".." in parts:
            out.append(Finding(where, "archive-escape", "dot-dot segment", False))
        if member.kind == "symlink":
            base = [p for p in parts[:-1] if p not in ("", ".")]
            if ".." not in base and unsafe_link_target(base, member.target, links):
                out.append(Finding(where, "archive-escape", "symlink target %s" % show(member.target), False))
        elif member.kind == "hardlink":
            if unsafe_link_target([], member.target, links):
                out.append(Finding(where, "archive-escape", "hardlink target %s" % show(member.target), False))
        elif member.kind in ("device", "fifo", "other"):
            out.append(Finding(where, "archive-escape", "special file (%s)" % member.kind, False))
    return out


def auto_map_findings(name: str, config: Dict[str, Any], names: List[str]) -> List[Finding]:
    out: List[Finding] = []
    table = config.get("auto_map")
    if table is None:
        return out
    if not isinstance(table, dict):
        return [Finding(name, "remote-code", "auto_map is not an object", False)]
    for key, value in table.items():
        entries = value if isinstance(value, list) else [value]
        for entry in entries:
            if entry is None:
                continue
            label = "auto_map.%s" % show(key)
            if not isinstance(entry, str):
                out.append(Finding(name, "remote-code", "%s has a non-string entry" % label, False))
                continue
            out.append(Finding(name, "remote-code", "%s value %s" % (label, show(entry)), False))
            if "--" in entry:
                repo = entry.split("--", 1)[0]
                out.append(Finding(name, "cross-repo-code", "%s repo %s" % (label, show(repo)), False))
            else:
                module = entry.rsplit(".", 1)[0] if "." in entry else entry
                module_file = module.replace(".", "/") + ".py"
                if module_file not in names:
                    out.append(Finding(name, "module-missing", "%s module file %s not in folder" % (label, show(module_file)), False))
    return out


def chat_template_findings(name: str, config: Dict[str, Any]) -> List[Finding]:
    out: List[Finding] = []
    template = config.get("chat_template")
    if isinstance(template, list):
        for index, item in enumerate(template):
            if isinstance(item, dict) and isinstance(item.get("name"), str) and bad_name(item["name"]):
                out.append(Finding(name, "path-field-escape", "chat_template[%d] name %s" % (index, show(item["name"])), False))
    elif isinstance(template, dict):
        for key in template:
            if bad_name(key):
                out.append(Finding(name, "path-field-escape", "chat_template key %s" % show(key), False))
    return out


def children_of(path: str, node: Any) -> List[Tuple[str, str, Any]]:
    if isinstance(node, dict):
        return [((path + "." if path else "") + key, key, value) for key, value in node.items()]
    if isinstance(node, list):
        return [("%s[%d]" % (path, index), "", item) for index, item in enumerate(node)]
    return []


def name_or_path_findings(name: str, config: Dict[str, Any]) -> List[Finding]:
    out: List[Finding] = []
    stack = list(reversed(children_of("", config)))
    while stack:
        path, key, value = stack.pop()
        if key.endswith("name_or_path") and isinstance(value, str) and bad_path_value(value):
            out.append(Finding(name, "path-field-escape", "%s value %s" % (show(path), show(value)), False))
        stack.extend(reversed(children_of(path, value)))
    return out


def analyze(source: Source) -> List[Finding]:
    out = member_findings(source.members)
    for where, detail in source.config_issues:
        out.append(Finding(show(where), "unreadable-json", detail, False))
    names = [m.name for m in source.members if m.kind == "file"]
    for name in CONFIG_NAMES:
        if name not in source.files:
            continue
        try:
            config = parse_config(source.files[name])
        except JsonProblem as exc:
            out.append(Finding(name, "unreadable-json", str(exc), False))
            continue
        out.extend(auto_map_findings(name, config, names))
        out.extend(chat_template_findings(name, config))
        out.extend(name_or_path_findings(name, config))
    for member in source.members:
        parts = [part for part in segments(member.name) if part not in ("", ".")]
        if member.kind in ("symlink", "hardlink") and len(parts) == 1 and parts[0] in CONFIG_NAMES:
            out.append(Finding(show(member.name), "unreadable-json", "config is a link and was not scanned", False))
        if member.kind in ("symlink", "hardlink") and parts and parts[0] == "custom_generate":
            out.append(Finding(show(member.name), "custom-generate", "link in custom_generate was not scanned", False))
        elif member.kind == "file" and len(parts) > 1 and parts[0] == "custom_generate" and parts[-1].endswith(".py"):
            out.append(Finding(show(member.name), "custom-generate", "python file in custom_generate", False))
    for where, rule, detail, info in source.pickle_items:
        out.append(Finding(show(where), rule, show(detail) if rule == "unexpected-global" else detail, info))
    return out
