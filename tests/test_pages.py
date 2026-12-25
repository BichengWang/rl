"""The site has no build step, so check here that its internal links and files exist."""

from html.parser import HTMLParser
from pathlib import Path

import pytest

PAGES = Path(__file__).parent.parent / "pages"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids, self.targets = set(), []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, f"duplicate id {attrs['id']}"
            self.ids.add(attrs["id"])
        self.targets += [attrs[name] for name in ("href", "src") if name in attrs]


@pytest.mark.parametrize("path", sorted(PAGES.glob("*.html")), ids=lambda path: path.name)
def test_internal_links_resolve(path):
    for target in Page(path).targets:
        if target.startswith(("http://", "https://", "data:")):
            continue
        name, _, fragment = target.partition("#")
        destination = PAGES / name if name else path
        assert destination.is_file(), target
        assert not fragment or fragment in Page(destination).ids, target
