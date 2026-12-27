"""Run CPU parity without loading model weights. Requires tokenizers and Jinja2."""

import argparse
import collections
import difflib
import json
import pathlib
import random
import re
import subprocess
import sys

import jinja2
import tokenizers


def oracle(template, hf):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    if hf:
        env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    source = re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", "", template.read_text())
    return env.from_string(source)


def cases(model, spark):
    tok = tokenizers.Tokenizer.from_file(str(model / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    texts = [
        "",
        "A quick brown fox. I'm glad you've read it!",
        "Hello world!",
        "def hello(x: int):\n    return f'{x+42}'\n# end",
        '#include <iostream>\r\nint main() { std::cout << "你好"; }\n',
        "測試中文。にほんご 한글 🙂👩🏾‍💻 e\u0301 مرحبًا עברית",
        "  \t\r\n    a\n\n  b\r c  \v\x00",
        " \t   \n\r/ \t  ",
        "<|start|>assistant to=self<|message|>foo<|eom|><|start|>assistant to=user<|message|>ok<|eot|>",
        "foo<|abc<|patch|>a<|video|>b<|not_special|>",
        "𐐷" * 300,
        "a" * 5000,
        " " * 5000,
        "٠١٢٣4567①②",
        "I'm I'd He'll YOU'VE we're shouldn't He's",
        "".join(t["content"] for t in json.loads((model / "tokenizer.json").read_text())["added_tokens"]),
    ]
    rng = random.Random(121)
    abc = "abcABCⅦ١23±漢字あ각 👽🏿\u200d\u0304\t\n\r\u00a0\u2028 +-*/()_<>éΩλ!:'\""
    texts.extend("".join(rng.choices(abc, k=rng.randrange(1, 320))) for _ in range(300))
    for i, text in enumerate(texts):
        add = i % 2 == 0
        ids = tok.encode(text, add_special_tokens=add).ids
        yield (
            "tokenizer",
            dict(input=text, bos=add),
            dict(tokens=ids, decoded=("<|begin_of_text|>" if add else "") + text),
        )
    properties = {
        k: {"type": v}
        for k, v in zip(
            ["q", "n", "flag", "values", "config", "empty"],
            ["string", "integer", "boolean", "array", "object", "null"],
        )
    }
    fn = dict(
        name="lookup",
        description="look up <|name|> & 城市",
        parameters=dict(type="object", properties=properties),
    )
    tools = [
        dict(type="function", function=fn),
        dict(name="nop", parameters={}),
        dict(
            type="namespace",
            name="ns",
            description="测试",
            defer_loading=True,
            tools=[
                dict(name="foo", defer_loading=False),
                dict(name="bar", parameters={"additionalProperties": False}),
            ],
        ),
    ]
    args = dict(
        q=" 007<image> \n", n=7, flag=True, values=[2, "é"], config={"z": 0, "b": "<|z|>"}, empty=None
    )
    calls = [
        dict(id=str(i), type="function", function=dict(name=name, arguments=args))
        for i, name in enumerate(["lookup", "ns.foo"])
    ]
    user = dict(role="user", content="hi <|eot|> <image> <video>", timestamp="T\r\nJ", render_timestamp=True)
    multi = [
        dict(role="system", content="Plan"),
        dict(role="developer", content="dev"),
        user,
        dict(role="assistant", reasoning_content="check", content="going", tool_calls=calls),
        dict(role="tool", tool_call_id="0", content="first"),
        dict(role="tool", name="ns.foo", content="second"),
        dict(role="assistant", content="update", recipient="commentary"),
        dict(role="assistant", content="answer"),
        dict(
            role="user",
            content=[dict(type="input_text", text="pic"), dict(type="image_url"), dict(type="video")],
        ),
    ]
    schema = dict(type="json_schema", json_schema=dict(schema=dict(type="object", properties=properties)))
    variants = [
        dict(messages=[user]),
        dict(messages=multi, tools=tools, response_format=schema, current_date="2026-12-27"),
        dict(messages=multi, tools=tools, deferred_render_mode="tool_name_only", cutoff_date="2026-03-01"),
        dict(
            messages=[
                user,
                dict(role="assistant", tool_calls=calls[:1]),
                dict(role="assistant", tool_calls=calls[1:]),
            ],
            tools=tools[:1],
        ),
        dict(messages=[dict(role="developer", content="Reasoning Effort: 19"), user], response_format=schema),
        dict(
            messages=[user, dict(role="assistant", reasoning="r"), dict(role="assistant", content="ok")],
            enable_thinking=False,
        ),
        dict(messages=[user, dict(role="tool", name="a\n\"<>&'", content="raw <|x|>")], tools=[fn]),
    ]
    for path, mode in [(model / "chat_template.jinja", False), (spark, True)]:
        for hf in [False, True]:
            renderer = oracle(path, hf)
            for v in variants:
                for effort in [None, "low", "medium", "high", "xhigh"] + (["none"] if mode else []):
                    req = dict(v)
                    if effort:
                        req["reasoning_effort"] = effort
                    for generate in [False, True]:
                        expected = renderer.render(
                            **req, bos_token="<|begin_of_text|>", add_generation_prompt=generate
                        )
                        yield (
                            "spark" if mode else "meta",
                            dict(request=req, generate=generate, spark=mode, hf=hf),
                            expected,
                        )
    xml = (
        '<atem:function_calls>\n<atem:invoke name="lookup">\n'
        + "".join(
            '<atem:parameter name="'
            + key
            + '">'
            + (val if isinstance(val, str) else json.dumps(val))
            + "</atem:parameter>\n"
            for key, val in args.items()
        )
        + "</atem:invoke>\n</atem:function_calls>"
    )
    chain = "<|eom|><|start|>assistant to="
    call = chain + "lookup<|message|>" + xml
    malformed = xml.replace("</atem:invoke>", "")
    for step in [1, 2, 3, 7, 16, 1024]:
        for initial, text, result in [
            (
                "self",
                "考察🙂" + chain + "commentary<|message|>C" + chain + "user<|message|>ok!<|eot|>bad",
                ["考察🙂", "C", "ok!", []],
            ),
            ("self", "r" + call + call + "<|eot|>", ["r", "", "", [["lookup", args], ["lookup", args]]]),
            ("user", "x < y <a> z<|end_of_text|>", ["", "", "x < y <a> z", []]),
            ("", " to=tool<|message|>" + xml + "<|eot|>", ["", "", "", [["lookup", args]]]),
            ("lookup", malformed + "<|eot|>", ["", "", malformed, []]),
            ("user", "string<", ["", "", "string<", []]),
            ("self", "think<|eom|><|start|>assistant to=user<|message|>yes", ["think", "", "yes", []]),
        ]:
            yield "parser", dict(initial=initial, reply=text, tools=tools, step=step), result

    union = dict(
        name="lookup",
        parameters=dict(properties=dict(x=dict(oneOf=[dict(type="string"), dict(type="null")]))),
    )
    xml = '<atem:function_calls><atem:invoke name="lookup"><atem:parameter name="x">1</atem:parameter></atem:invoke></atem:function_calls>'
    yield (
        "parser",
        dict(initial="lookup", reply=xml, tools=[union], step=1),
        ["", "", "", [["lookup", {"x": "1"}]]],
    )


def main():
    p = argparse.ArgumentParser()
    for arg in ["exe", "model", "spark_template", "evidence"]:
        p.add_argument(arg, type=pathlib.Path)
    a = p.parse_args()
    samples = list(cases(a.model, a.spark_template))
    data = "".join(json.dumps(t) + "\n" for _, t, _ in samples)
    output = subprocess.run([a.exe, a.model], input=data, text=True, capture_output=True)
    if output.stderr:
        print(output.stderr, file=sys.stderr)
    output.check_returncode()
    rows = [json.loads(line) for line in output.stdout.strip().split("\n")]
    assert len(samples) == len(rows)
    count = collections.Counter()
    failed = collections.Counter()
    with a.evidence.open("w") as f:
        for i, ((name, t, expected), actual) in enumerate(zip(samples, rows)):
            count[name] += 1
            ok = actual == expected
            f.write(
                json.dumps(dict(case=i, group=name, input=t, expected=expected, actual=actual, ok=ok)) + "\n"
            )
            if not ok:
                failed[name] += 1
                if failed[name] <= 2:
                    print(
                        i,
                        name,
                        str(
                            list(
                                difflib.unified_diff(
                                    str(expected).splitlines(), str(actual).splitlines(), n=0
                                )
                            )
                        )[:450],
                    )
    print("tokenizers", tokenizers.__version__, "jinja2", jinja2.__version__)
    for name, n in count.items():
        print(name, n - failed[name], "/", n)
    sys.exit(int(bool(failed)))


if __name__ == "__main__":
    main()
