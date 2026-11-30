#!/usr/bin/env python3
"""glm_chat_template.py IN.jinja OUT.jinja

Rewrites the GLM-5.3 chat template for the engine's minijinja, which has neither numeric attribute indexes (`x.0.y`) nor
`{% break %}`. The output renders the same text; use it with `serve -j OUT.jinja`. The model directory is not touched.
"""
import sys

BREAK_COUNT = (
    "        {%- if ns_cnt.n > 1 -%}{%- break -%}{%- endif -%}\n",
    "",
)
BREAK_FOUND = (
    "            {%- set ns_f.found = true -%}\n            {%- break -%}\n",
    "            {%- set ns_f.found = true -%}\n",
)
BREAK_BLOCK = (
    "    {%- set ns_blk = namespace(end=block_start) -%}\n"
    "    {%- for j in range(block_start, messages|length) -%}\n"
    "        {%- if messages[j].role == 'tool' -%}\n"
    "            {%- set ns_blk.end = j -%}\n"
    "        {%- else -%}\n"
    "            {%- break -%}\n"
    "        {%- endif -%}\n"
    "    {%- endfor -%}\n",
    "    {%- set ns_blk = namespace(end=block_start, stop=false) -%}\n"
    "    {%- for j in range(block_start, messages|length) -%}\n"
    "        {%- if not ns_blk.stop -%}\n"
    "            {%- if messages[j].role == 'tool' -%}\n"
    "                {%- set ns_blk.end = j -%}\n"
    "            {%- else -%}\n"
    "                {%- set ns_blk.stop = true -%}\n"
    "            {%- endif -%}\n"
    "        {%- endif -%}\n"
    "    {%- endfor -%}\n",
)


def main():
    src = open(sys.argv[1], encoding="utf-8", newline="").read().replace("\r\n", "\n")
    for old, new in (BREAK_COUNT, BREAK_FOUND, BREAK_BLOCK):
        if src.count(old) != 1:
            sys.exit(f"pattern not found exactly once: {old[:60]!r}")
        src = src.replace(old, new)
    src = src.replace(".0.", "[0].")
    if "{%- break -%}" in src or "{% break %}" in src:
        sys.exit("a break statement is left")
    open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(src)


if __name__ == "__main__":
    main()
