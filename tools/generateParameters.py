"""从同一份参数说明生成 C++ 成员、界面信息和着色器常量字段"""

import argparse
import json
import math
import re
from pathlib import Path


def validate(parameters):
    """检查名称唯一性、标识符合法性以及默认值是否落在取值范围内"""
    for key in ("name", "option"):
        values = [entry[key] for entry in parameters]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {key}")
    for entry in parameters:
        if not re.fullmatch(r"[a-z][A-Za-z0-9]*", entry["name"]):
            raise ValueError(f"Invalid identifier {entry['name']}")
        values = [entry[key] for key in ("min", "default", "max")]
        if not all(map(math.isfinite, values)) or values != sorted(values):
            raise ValueError(f"Invalid range for {entry['name']}")


def floatLiteral(value):
    """生成带浮点后缀的 C++ 数值字面量，避免整数和浮点类型混用"""
    return f"{float(value)!r}f"


def main():
    """按描述文件的顺序生成两种语言的字段，并为查看器和命令行生成相同的范围与标签"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    items = json.loads(args.source.read_text(encoding="utf-8"))
    validate(items)
    args.directory.mkdir(parents=True, exist_ok=True)

    members = [f"\tfloat {entry['name']} = {floatLiteral(entry['default'])};" for entry in items]
    specs = []
    for entry in items:
        label = json.dumps(entry["label"], ensure_ascii=False)
        specs.append(f'\t{{"--{entry["option"]}", {label}, {floatLiteral(entry["min"])}, '
                     f'{floatLiteral(entry["max"])}, &Parameters::{entry["name"]}}},')
    header = ["#pragma once", "#include <string_view>", "", "namespace dragon {", "struct Parameters {",
              *members, "", "\t// 参数变化时重新开始跨帧采样", "\tbool operator==(const Parameters&) const = default;",
              "};", "", "struct ParameterSpec {", "\tstd::string_view option;", "\tconst char* label;",
              "\tfloat minimum, maximum;", "\tfloat Parameters::*member;", "};", "",
              "inline constexpr ParameterSpec parameterSpecs[]{", *specs, "};", "}", ""]
    (args.directory / "parameters.hpp").write_text("\n".join(header), encoding="utf-8")
    fields = "".join(f"float {entry['name']};\n" for entry in items)
    (args.directory / "parameters.glsl").write_text(fields, encoding="utf-8")


if __name__ == "__main__":
    main()
