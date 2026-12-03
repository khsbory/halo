"""Generate and check the local synthetic Korean button fixtures (stdlib only)."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PROVENANCE = "synthetic_design_review_only"
NOTICE = "비공개 합성 설계 검토 메타데이터. TalkBack 실측 발화나 사람·모델 정답이 아닙니다. 라벨러·평가 입력으로 배포하지 마세요."
# Exact per-split page size distributions; page order is opaque to the HTML.
SIZES = {"train": Counter({12: 13, 11: 4}), "val": Counter({10: 4}), "test": Counter({12: 1, 11: 8})}
DIRECTIONS = {"clear": "semantic_no_keyword", "unclear": "keyword_without_sufficient_evidence"}
REASONS = {
    "clear": {"기능명시", "동의표현"},
    # 기능불일치: the name gives evidence of a different action, not the one requested.
    "unclear": {"아이콘이름", "번호만", "동사없음", "영어혼용", "상태누락", "대상누락", "기능모호", "기능불일치"},
}
ROW_KEYS = {
    "id", "page", "split", "task", "button_id", "accessible_name", "intended_action",
    "design_intent", "reason_code", "hesitate", "hard_subtype", "pair_id", "target_keyword",
}
PAGE_KEYS = {"schema_version", "page", "html", "split", "theme", "provenance", "notice", "items"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_source():
    pages = []
    for split in SIZES:
        page = None
        source = ROOT / "source" / f"{split}.txt"
        for number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            where = f"{source.name}:{number}"
            parts = [part.strip() for part in line.split("|")]
            require(all(parts), f"{where}: empty field")
            kind = parts[0]
            if kind.startswith("@ "):
                require(len(parts) == 2, f"{where}: expected @ page | theme")
                page_id, theme = kind[2:], parts[1]
                require(re.fullmatch(r"tb-\d{2}", page_id), f"{where}: invalid page id")
                page = dict(schema_version=1, page=page_id, html=f"pages/{page_id}.html", split=split,
                            theme=theme, provenance=PROVENANCE, notice=NOTICE, items=[])
                pages.append(page)
                continue
            require(page is not None, f"{where}: missing page header")
            lengths = {"H": 7, "E": 6, "C": 5, "U": 5}
            require(len(parts) == lengths.get(kind), f"{where}: malformed {kind} row")
            task, action, name, other = parts[1:5]
            pair = kind in {"H", "E"}
            pair_id = f"{page['page']}-p{len(page['items']) + 1:02}" if pair else None
            if pair:
                variants = [("clear", name, "동의표현" if kind == "H" else "기능명시"),
                            ("unclear", other, parts[5])]
            else:
                variants = [("clear" if kind == "C" else "unclear", name, other)]
            for intent, name, reason in variants:
                page["items"].append(dict(page=page["page"], split=split, task=task,
                                          intended_action=action, accessible_name=name, design_intent=intent,
                                          reason_code=reason, hesitate=kind == "H", pair_id=pair_id,
                                          hard_subtype=DIRECTIONS[intent] if kind == "H" else None,
                                          target_keyword=parts[6] if kind == "H" else None))
    return pages


def order_buttons(page):
    """Opaque label-independent ordering; keep matched variants off adjacent stops."""
    for attempt in range(1000):
        def ordering(index):
            return sha256(f"{page['page']}:{attempt}:{index}".encode("ascii")).digest()

        items = [page["items"][i] for i in sorted(range(len(page["items"])), key=ordering)]
        if not any(a["pair_id"] and a["pair_id"] == b["pair_id"] for a, b in zip(items, items[1:])):
            page["items"] = items
            for position, item in enumerate(items, 1):
                item.update(id=f"{page['page']}-{position:02}", button_id=f"btn-{position:02}")
            return
    raise ValueError(f"{page['page']}: cannot separate paired buttons")


def hangul_bigrams(text):
    # Conservative surface-overlap guard, not a tokenizer or a semantic classifier.
    return {word[i:i+2] for word in re.findall(r"[가-힣]+", text) for i in range(len(word) - 1)}


def validate_manifests(pages):
    sizes = defaultdict(Counter)
    intents = defaultdict(Counter)
    hard = defaultdict(Counter)
    assignments = {}
    pair_groups = defaultdict(list)
    seen_pages, seen_ids = set(), set()
    for page in pages:
        pid, split = page["page"], page["split"]
        require(set(page) == PAGE_KEYS and type(page["schema_version"]) is int and page["schema_version"] == 1
                and page["provenance"] == PROVENANCE and page["notice"] == NOTICE,
                f"{pid}: invalid manifest schema or provenance")
        require(split in SIZES and re.fullmatch(r"tb-\d{2}", pid) and pid not in seen_pages,
                f"{pid}: invalid or duplicate page/split")
        require(page["html"] == f"pages/{pid}.html" and isinstance(page["theme"], str) and page["theme"],
                f"{pid}: invalid HTML path or theme")
        seen_pages.add(pid)
        items = page["items"]
        require(8 <= len(items) <= 12, f"{pid}: expected 8–12 buttons")
        sizes[split][len(items)] += 1
        names = set()
        previous_pair = None
        for position, item in enumerate(items, 1):
            rid = f"{pid}-{position:02}"
            require(set(item) == ROW_KEYS and item["id"] == rid and rid not in seen_ids
                    and item["page"] == pid and item["split"] == split
                    and item["button_id"] == f"btn-{position:02}", f"{rid}: invalid item schema or identity")
            seen_ids.add(rid)
            for field in ("task", "accessible_name", "intended_action"):
                text = item[field]
                require(isinstance(text, str) and text == text.strip() and re.search(r"[가-힣]", text),
                        f"{rid}: invalid Korean {field}")
            task, name, intent = item["task"], item["accessible_name"], item["design_intent"]
            require(name not in names, f"{rid}: duplicate button name on page")
            names.add(name)
            require(intent in REASONS and item["reason_code"] in REASONS[intent], f"{rid}: invalid reason code")
            intents[split][intent] += 1
            # Holding entire normalized tasks in one split also forbids moving one variant elsewhere.
            task_key = re.sub(r"[\W_]+", "", task.casefold())
            require(assignments.setdefault(task_key, split) == split, f"{rid}: task reused across splits")
            keyword, subtype, pair = item["target_keyword"], item["hard_subtype"], item["pair_id"]
            require(type(item["hesitate"]) is bool, f"{rid}: hesitate must be a boolean")
            if subtype is not None:
                require(subtype == DIRECTIONS[intent] and pair and item["hesitate"], f"{rid}: invalid hard subtype")
                require(isinstance(keyword, str) and re.fullmatch(r"[가-힣]{1,}", keyword) and keyword in task,
                        f"{rid}: hard keyword missing from task")
                if intent == "clear":
                    overlap = hangul_bigrams(task) & hangul_bigrams(name)
                    require(keyword not in name and not overlap,
                            f"{rid}: hard clear shares task text {sorted(overlap)} ({name})")
                else:
                    require(keyword in name, f"{rid}: hard unclear must say the target keyword")
                hard[split][intent] += 1
            else:
                require(keyword is None and not item["hesitate"], f"{rid}: unexpected hard metadata")
            if pair is not None:
                require(isinstance(pair, str) and re.fullmatch(fr"{pid}-p\d{{2}}", pair), f"{rid}: invalid pair id/page")
                require(pair != previous_pair, f"{rid}: paired buttons are adjacent")
                pair_groups[pair].append(item)
            previous_pair = pair
    for pair, group in pair_groups.items():
        require(len(group) == 2 and {i["design_intent"] for i in group} == set(DIRECTIONS), f"{pair}: invalid pair directions")
        for field in ("page", "split", "task", "intended_action", "target_keyword", "hesitate"):
            require(group[0][field] == group[1][field], f"{pair}: variants must share {field}")
        require((group[0]["hard_subtype"] is None) == (group[1]["hard_subtype"] is None), f"{pair}: mismatched difficulty")
    require(set(seen_pages) == {f"tb-{n:02}" for n in range(1, 31)}, "incorrect page inventory")
    require(sizes == SIZES, f"incorrect split/page counts: {dict(sizes)}")
    result = {}
    for split in SIZES:
        total = sum(intents[split].values())
        count = sum(hard[split].values())
        require(intents[split]["clear"] == intents[split]["unclear"], f"{split}: uneven design intents")
        require(count * 2 >= total and hard[split]["clear"] == hard[split]["unclear"],
                f"{split}: insufficient or asymmetric hard cases")
        require(all(any(i["pair_id"] for i in p["items"]) for p in pages if p["split"] == split),
                f"{split}: page missing minimal contrast pairs")
        result[split] = (sum(sizes[split].values()), total, count)
    return result


def render(page):
    buttons = "\n".join(f'    <button type="button" id="{i["button_id"]}">{escape(i["accessible_name"])}</button>'
                        for i in page["items"])
    return f'''<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>합성 버튼 연습</title>
  <style>
    body {{ margin: 1rem auto; padding: 0 1rem; max-width: 42rem; font: 1rem/1.5 system-ui, sans-serif; }}
    main {{ display: grid; gap: .65rem; }}
    button {{ min-height: 48px; padding: .5rem .75rem; font: inherit; text-align: start; }}
    button:focus-visible {{ outline: 3px solid currentColor; outline-offset: 2px; }}
  </style>
</head>
<body>
  <h1>합성 버튼 연습</h1>
  <main>
{buttons}
  </main>
</body>
</html>
'''


class FixtureHTML(HTMLParser):
    """Check the limited static markup and native text names, in DOM order."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lang = None
        self.utf8 = False
        self.active = None
        self.buttons = []

    def handle_starttag(self, tag, attrs):
        require(self.active is None, "unexpected markup nested in button")
        require(len(dict(attrs)) == len(attrs), f"duplicate attribute on {tag}")
        attrs = dict(attrs)
        if tag == "html":
            self.lang = attrs.get("lang")
        elif tag == "meta":
            self.utf8 |= attrs.get("charset") == "utf-8"
        elif tag == "button":
            require(set(attrs) == {"id", "type"} and attrs["type"] == "button", "invalid native button attributes")
            self.active = [attrs["id"], ""]
        else:
            require(tag in {"head", "title", "style", "body", "h1", "main"}, f"unexpected {tag}; expected native button markup")
            require(not attrs, f"unexpected attributes on {tag}")

    def handle_endtag(self, tag):
        if tag == "button":
            require(self.active is not None, "unmatched button end tag")
            self.buttons.append(tuple(self.active))
            self.active = None
        else:
            require(self.active is None, "unclosed button")

    def handle_data(self, data):
        if self.active is not None:
            self.active[1] += data


def validate_html(page, text):
    parser = FixtureHTML()
    try:
        parser.feed(text)
        parser.close()
        require(parser.active is None and parser.lang == "ko" and parser.utf8, "invalid HTML language, encoding or button closure")
        require(parser.buttons == [(i["button_id"], i["accessible_name"]) for i in page["items"]],
                "native button IDs, names or order do not match manifest")
    except ValueError as error:
        raise ValueError(f"{page['html']}: {error}") from error


def canonical_files(pages):
    files = {}
    for page in pages:
        html = render(page)
        validate_html(page, html)
        files[page["html"]] = html.encode("utf-8")
        files[f"manifests/{page['page']}.json"] = (json.dumps(page, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return files


def check_output(out, expected):
    actual = {p.relative_to(out).as_posix() for folder in ("pages", "manifests") for p in (out / folder).iterdir()}
    require(actual == expected.keys(), f"artifact inventory mismatch: missing {sorted(expected.keys() - actual)}, "
                                       f"unexpected {sorted(actual - expected.keys())}")
    files = {name: (out / name).read_bytes() for name in sorted(actual)}
    manifests = [json.loads(data.decode("utf-8")) for name, data in files.items() if name.startswith("manifests/")]
    summary = validate_manifests(manifests)
    for page in manifests:
        validate_html(page, files[page["html"]].decode("utf-8"))
    for name, data in files.items():
        require(data == expected[name], f"{name}: differs from generated content")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate on-disk files without writing")
    parser.add_argument("--output", type=Path, default=ROOT, help="parent directory of pages/ and manifests/")
    args = parser.parse_args()
    try:
        pages = read_source()
        for page in pages:
            order_buttons(page)
        validate_manifests(pages)
        files = canonical_files(pages)
        if not args.check:
            for name, data in files.items():
                path = args.output / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        stats = check_output(args.output, files)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Fixture validation failed: {error}\n")
    print(f"Verified {sum(s[0] for s in stats.values())} pages and {sum(s[1] for s in stats.values())} buttons")
    for split, (pages, total, hard) in stats.items():
        print(f"{split}: {pages} pages, {total} buttons, {hard} hard ({hard/total:.1%}; {hard//2} each direction)")


if __name__ == "__main__":
    main()
