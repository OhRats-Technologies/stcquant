#!/usr/bin/env python3
"""Zero-dependency schema generator: schemas/water.schema.json -> Python dataclasses + TypeScript interfaces."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "schemas" / "water.schema.json"
PY_OUT = ROOT / "water_server" / "types.py"
TS_OUT = ROOT / "web" / "src" / "generated" / "types.ts"


def py_type(prop: dict) -> str:
    if "$ref" in prop:
        return prop["$ref"].split("/")[-1]
    t = prop.get("type")
    if "enum" in prop:
        vals = ", ".join(repr(v) for v in prop["enum"])
        return f"Literal[{vals}]"
    if t == "string":
        return "str"
    if t == "integer":
        return "int"
    if t == "number":
        return "float"
    if t == "boolean":
        return "bool"
    if t == "array":
        return f"list[{py_type(prop['items'])}]"
    return "object"


def ts_type(prop: dict) -> str:
    if "$ref" in prop:
        return prop["$ref"].split("/")[-1]
    t = prop.get("type")
    if "enum" in prop:
        return " | ".join(json.dumps(v) for v in prop["enum"])
    if t == "string":
        return "string"
    if t in ("integer", "number"):
        return "number"
    if t == "boolean":
        return "boolean"
    if t == "array":
        return f"{ts_type(prop['items'])}[]"
    return "unknown"


def generate() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())
    defs: dict[str, dict] = schema["definitions"]

    py_lines = [
        '"""AUTO-GENERATED from schemas/water.schema.json by scripts/gen_types.py. Do not edit manually."""',
        "from __future__ import annotations",
        "",
        "from dataclasses import asdict, dataclass, field",
        "from typing import Literal, Optional",
        "",
    ]
    ts_lines = [
        "/* AUTO-GENERATED from schemas/water.schema.json by scripts/gen_types.py. Do not edit manually. */",
        "",
    ]

    for name, obj in defs.items():
        req = set(obj.get("required", []))
        props = obj.get("properties", {})

        # Python dataclass: required fields first, optional fields with default None
        py_lines.append("@dataclass")
        py_lines.append(f"class {name}:")
        req_fields = [(k, v) for k, v in props.items() if k in req]
        opt_fields = [(k, v) for k, v in props.items() if k not in req]
        for k, v in req_fields:
            py_lines.append(f"    {k}: {py_type(v)}")
        for k, v in opt_fields:
            py_lines.append(f"    {k}: Optional[{py_type(v)}] = None")
        py_lines.append("")
        py_lines.append("    def to_dict(self) -> dict:")
        py_lines.append("        return asdict(self)")
        py_lines.append("")

        # TypeScript interface
        ts_lines.append(f"export interface {name} {{")
        for k, v in props.items():
            opt = "" if k in req else "?"
            ts_lines.append(f"  {k}{opt}: {ts_type(v)};")
        ts_lines.append("}")
        ts_lines.append("")

    PY_OUT.parent.mkdir(parents=True, exist_ok=True)
    TS_OUT.parent.mkdir(parents=True, exist_ok=True)
    PY_OUT.write_text("\n".join(py_lines))
    TS_OUT.write_text("\n".join(ts_lines))
    print(f"[gen_types] Wrote {PY_OUT.relative_to(ROOT)} and {TS_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    generate()
