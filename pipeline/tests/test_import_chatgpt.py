import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import import_chatgpt as ic  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "import_chatgpt"


def conv(text, **kw):
    return ic.convert(text, **kw).body


class MathTest(unittest.TestCase):
    def test_inline_paren_to_dollar(self):
        self.assertEqual(conv(r"Compute \( QK^T \) now."), "Compute $QK^T$ now.")

    def test_bracket_display_own_lines(self):
        self.assertEqual(conv("Before\n\\[\na+b\n\\]\nAfter"), "Before\n$$\na+b\n$$\nAfter")

    def test_bracket_display_mid_line_is_split(self):
        self.assertEqual(conv(r"Display: \[ x^2 \] after."), "Display:\n$$\nx^2\n$$\nafter.")

    def test_single_line_double_dollar_becomes_block(self):
        self.assertEqual(conv("$$ x^2 $$"), "$$\nx^2\n$$")

    def test_display_inside_list_keeps_indent(self):
        self.assertEqual(conv(r"- item \[ y = 1 \]"), "- item\n  $$\n  y = 1\n  $$")

    def test_math_content_not_escaped(self):
        self.assertEqual(conv(r"\( \frac{a}{b} < c \)"), r"$\frac{a}{b} < c$")
        self.assertEqual(conv("$$\n\\{x\\} <div>\n$$"), "$$\n\\{x\\} <div>\n$$")

    def test_inline_paren_edge_cases_idempotent(self):
        for src, once in [
            (r"\(x\)5", "$x$5"),
            ("\\(a\nb\\)", "$a b$"),
            (r"empty \(\) here", r"empty \(\) here"),
        ]:
            self.assertEqual(conv(src), once, src)
            self.assertEqual(conv(once), once, src)

    def test_multiline_paren_in_blockquote_drops_markers(self):
        self.assertEqual(conv("> 公式 \\(a +\n> b\\) 结束"), "> 公式 $a + b$ 结束")

    def test_converted_tex_with_digits_stays_math(self):
        for src, once in [(r"面积是 \(2 \times 3\)", r"面积是 $2 \times 3$"), (r"\(0.5 \cdot p\)", r"$0.5 \cdot p$")]:
            self.assertEqual(conv(src), once)
            self.assertEqual(conv(once), once)
        self.assertEqual(conv("$5 or 6$"), r"\$5 or 6\$")

    def test_display_split_does_not_expose_esm(self):
        self.assertEqual(conv(r"see \[ x^2 \]import x"), "see\n$$\nx^2\n$$\n&#105;mport x")

    def test_removal_or_split_does_not_create_line_start_constructs(self):
        cases = [
            ("![a](https://img.example.org/a.png)## Next", "\\## Next"),
            ("<!-- c -->import x", "&#105;mport x"),
            (r"see \[ y \]```", "see\n$$\ny\n$$\n\\```"),
        ]
        for src, once in cases:
            self.assertEqual(ic.convert(src, lesson_id="demo").body, once, src)
            self.assertEqual(ic.convert(once, lesson_id="demo").body, once, src)

    def test_empty_or_dollar_math_left_literal(self):
        self.assertEqual(conv(r"\[\]"), r"\[\]")
        self.assertEqual(conv("$$$$"), r"\$\$\$\$")
        self.assertEqual(conv(r"\(\$5 + \$3\)"), r"\(\$5 + \$3\)")

    def test_table_rows_protect_pipes(self):
        src = "| term | meaning |\n|---|---|\n| `X | None` | \\( p(x_t | x_{<t}) \\) |\n| P | $P(A|B)$ and \\[ a | b \\] |\n\nafter | pipe `a|b`"
        self.assertEqual(
            conv(src),
            "| term | meaning |\n|---|---|\n| `X \\| None` | $p(x_t \\vert  x_{<t})$ |\n| P | $P(A\\vert B)$ and $a \\vert  b$ |\n\nafter | pipe `a|b`",
        )
        self.assertEqual(conv(conv(src)), conv(src))

    def test_adjacent_inline_formulas_merge(self):
        for src, once in [(r"\(a\)\(b\)", "$a b$"), (r"\(a\)$x$ and", "$a x$ and"), (r"$x$\(a\)", "$x a$")]:
            self.assertEqual(conv(src), once, src)
            self.assertEqual(conv(once), once, src)

    def test_dollar_closer_matches_remark_math(self):
        # remark-math has no escapes inside $..$: a "\\$" would close the formula, so this stays text
        self.assertEqual(conv(r"Total $\$5 \cdot n_{i}$"), r"Total \$\$5 \cdot n_\{i\}\$")
        self.assertEqual(conv("$x {y}$$"), r"\$x \{y\}\$\$")

    def test_line_start_markers_guarded_after_split(self):
        for src, once in [
            (r"Then \[ \sum_i p_i \] > 0 holds", "Then\n$$\n\\sum_i p_i\n$$\n\\> 0 holds"),
            (r"\[ x \] - 1 is the bound", "$$\nx\n$$\n\\- 1 is the bound"),
            ("![f](https://img.example.org/f.png) > see", " \\> see"),
        ]:
            self.assertEqual(conv(src), once, src)
            self.assertEqual(conv(once), once, src)

    def test_heading_with_only_display_math(self):
        self.assertEqual(conv("### \\[\nW_{q} x\n\\]", base_level=3), "###\n$$\nW_{q} x\n$$")

    def test_nested_self_closing_without_space(self):
        r = ic.convert("<box>\n<box/>\n</box>\nafter", lesson_id="demo", visual_map={"1": {"file": "a.png"}})
        self.assertEqual(r.body, "![](/lessons/demo/a.png)\n\nafter")

    def test_duplicate_markers_fail_check(self):
        page = ic.wrap("l1", "a") + "\n\n" + ic.wrap("l1", "edited by hand")
        with self.assertRaises(ic.DuplicateMarkers):
            ic.extract_marked(page, "l1")

    def test_alt_trailing_backslash(self):
        r = ic.convert("<card>\n</card>", lesson_id="demo", visual_map={"1": {"file": "v.png", "alt": "q\\"}})
        self.assertEqual(r.body, r"![q\\](/lessons/demo/v.png)")

    def test_escaped_brackets_mid_sentence_stay_literal(self):
        self.assertEqual(conv(r"arr\[0\] and cite \[1\]"), r"arr\[0\] and cite \[1\]")
        self.assertEqual(conv("\\[x\\]"), "$$\nx\n$$")
        self.assertEqual(conv(r"so \[ x^2 \] here"), "so\n$$\nx^2\n$$\nhere")
        # padded content or a list-marker-only prefix is display math, not literal brackets
        self.assertEqual(conv(r"so \[ x \] here"), "so\n$$\nx\n$$\nhere")
        self.assertEqual(conv(r"- \[ x, y \]"), "- $$\n  x, y\n  $$")
        self.assertEqual(conv(r"1. \[n\]"), "1. $$\n   n\n   $$")

    def test_bom_stripped_before_heading_shift(self):
        self.assertEqual(conv("\ufeff# A\n## B", base_level=3), "### A\n#### B")

    def test_escaped_backslash_is_not_math(self):
        self.assertEqual(conv(r"path \\(x\\)"), r"path \\(x\\)")

    def test_unclosed_delimiters_left_literal(self):
        self.assertEqual(conv(r"a \( b"), r"a \( b")
        self.assertEqual(conv("a $$ b"), r"a \$\$ b")


class DollarHeuristicTest(unittest.TestCase):
    def test_currency_escaped(self):
        self.assertEqual(conv("It costs $5 today."), r"It costs \$5 today.")
        self.assertEqual(conv("about $10 美元"), r"about \$10 美元")

    def test_two_amounts(self):
        self.assertEqual(conv("$5 and $10"), r"\$5 and \$10")
        self.assertEqual(conv("between $5-$10"), r"between \$5-\$10")

    def test_formulas_kept(self):
        self.assertEqual(conv("token $x_i$ and $QK^T$."), "token $x_i$ and $QK^T$.")

    def test_currency_then_formula(self):
        self.assertEqual(conv("pay $5 for $x$"), r"pay \$5 for $x$")

    def test_cjk_between_dollars_is_currency(self):
        self.assertEqual(conv("价格是$5，而公式$x"), r"价格是\$5，而公式\$x")

    def test_cjk_inside_text_macro_is_formula(self):
        self.assertEqual(conv(r"$\text{长度} = n$"), r"$\text{长度} = n$")

    def test_space_padded_is_not_formula(self):
        self.assertEqual(conv("a $ b $ c"), r"a \$ b \$ c")

    def test_already_escaped_dollar_kept(self):
        self.assertEqual(conv(r"cost \$5"), r"cost \$5")


class JsxEscapeTest(unittest.TestCase):
    def test_braces(self):
        self.assertEqual(conv('a dict {"q": 1}'), 'a dict \\{"q": 1\\}')

    def test_angle_brackets(self):
        self.assertEqual(conv("a <div> </end> <!x> a < b <3"), r"a \<div> \</end> \<!x> a \< b \<3")

    def test_angle_bracket_before_symbol_or_digit(self):
        # MDX reads any "<" not followed by whitespace as JSX; these would fail to compile.
        self.assertEqual(conv("x <= 0, a <- b, n << 1, a <> b, x<0, <_t"), r"x \<= 0, a \<- b, n \<\< 1, a \<> b, x\<0, \<_t")
        self.assertEqual(conv("<$5 and <{x}"), r"\<\$5 and \<\{x\}")
        self.assertEqual(conv("ends with <"), "ends with \\<")
        self.assertEqual(conv("- 小于: <\n- 大于: >"), "- 小于: \\<\n- 大于: >")
        self.assertEqual(conv("x <\u00a0y"), "x \\<\u00a0y")

    def test_html_comment_removed(self):
        self.assertEqual(conv("keep <!-- drop\nthis --> me"), "keep  me")

    def test_unclosed_comment_escaped(self):
        self.assertEqual(conv("a <!-- b"), r"a \<!-- b")

    def test_comment_does_not_cross_blank_line(self):
        self.assertEqual(conv("x <!-- draft\n\nThe model maps A --> B"), "x \\<!-- draft\n\nThe model maps A --> B")

    def test_autolink(self):
        self.assertEqual(conv("see <https://example.com/a_b>"), "see [https://example.com/a_b](https://example.com/a_b)")

    def test_inline_code_untouched(self):
        self.assertEqual(conv("use `{x} <b> $5 \\(y\\)` here"), "use `{x} <b> $5 \\(y\\)` here")
        self.assertEqual(conv("``a ` {b}`` {c}"), "``a ` {b}`` \\{c\\}")

    def test_fenced_code_untouched(self):
        src = "```js\nconst o = {a: 1} // <b> $5 \\(x\\)\n```"
        self.assertEqual(conv(src), src)

    def test_tilde_fence_and_unclosed_fence(self):
        self.assertEqual(conv("~~~\n{x}\n~~~"), "~~~\n{x}\n~~~")
        self.assertEqual(conv("```\n{x}\nno close"), "```\n{x}\nno close\n```")
        self.assertEqual(conv("  ~~~~\ncode\n\n"), "  ~~~~\ncode\n  ~~~~")

    def test_unclosed_fence_keeps_end_marker_outside_code(self):
        page = ic.wrap("l1", conv("```python\nx = 1"))
        self.assertTrue(page.endswith("x = 1\n```\n{/* chatgpt:end l1 */}"))

    def test_esm_line_start(self):
        self.assertEqual(conv("import torch first"), "&#105;mport torch first")
        self.assertEqual(conv("export it"), "&#101;xport it")
        self.assertEqual(conv("important note"), "important note")


class IndentedCodeTest(unittest.TestCase):
    def test_indented_to_fenced(self):
        self.assertEqual(conv("Text\n\n    a = {1}\n    b = 2\n\nMore"), "Text\n\n```\na = {1}\nb = 2\n```\n\nMore")

    def test_indented_with_backticks_gets_longer_fence(self):
        self.assertEqual(conv("    ```inner```"), "````\n```inner```\n````")

    def test_list_continuation_is_not_code(self):
        self.assertEqual(conv("- item\n\n    more {x}"), "- item\n\n    more \\{x\\}")

    def test_paragraph_continuation_is_not_code(self):
        self.assertEqual(conv("para\n    still para"), "para\n    still para")


class HeadingTest(unittest.TestCase):
    def test_shift_to_base_level(self):
        self.assertEqual(conv("# A\n## B\n### C", base_level=3), "### A\n#### B\n##### C")

    def test_highest_is_not_h1(self):
        self.assertEqual(conv("## A\n### B", base_level=2), "## A\n### B")
        self.assertEqual(conv("### A\n#### B", base_level=4), "#### A\n##### B")

    def test_cap_at_six(self):
        self.assertEqual(conv("# A\n#### B\n###### C", base_level=4), "#### A\n###### B\n###### C")

    def test_heading_in_code_not_counted(self):
        self.assertEqual(conv("```\n# comment\n```\n## Real", base_level=3), "```\n# comment\n```\n### Real")

    def test_hashtag_not_heading(self):
        self.assertEqual(conv("#tag here", base_level=3), "#tag here")

    def test_bad_base_level(self):
        with self.assertRaises(ic.ImportError_):
            ic.convert("# x", base_level=7)


class ImageTest(unittest.TestCase):
    def test_mapped_by_file_id(self):
        r = ic.convert("![a](https://files.example.test/file-XyZ9?sig=abc)", lesson_id="demo", image_map={"file-XyZ9": "x.png"})
        self.assertEqual(r.body, "![a](/lessons/demo/x.png)")
        self.assertEqual(r.removed_images, 0)

    def test_mapped_by_url(self):
        url = "sandbox:/mnt/data/plot.png"
        r = ic.convert(f'![p]({url} "t")', lesson_id="demo", image_map={url: "plot.png"})
        self.assertEqual(r.body, "![p](/lessons/demo/plot.png)")

    def test_third_party_removed_and_counted(self):
        r = ic.convert("x ![a](https://img.example.org/a.png) y <img src='https://img.example.org/b.png'> z", lesson_id="demo")
        self.assertEqual(r.body, "x  y  z")
        self.assertEqual(r.removed_images, 2)

    def test_linked_image_removed_with_link(self):
        r = ic.convert("[![a](https://img.example.org/a.png)](https://img.example.org)", lesson_id="demo")
        self.assertEqual(r.body, "")
        self.assertEqual(r.removed_images, 1)

    def test_html_img_mapped(self):
        r = ic.convert('<img alt="m" src="https://f.example.test/file-Q1">', lesson_id="demo", image_map={"file-Q1": "m.webp"})
        self.assertEqual(r.body, "![m](/lessons/demo/m.webp)")

    def test_image_map_rejects_paths(self):
        with self.assertRaises(ic.ImportError_):
            ic.load_image_map({"file-a": "../../etc/x.png"}, Path("."))
        for bad in ["chart (1).png", "a b.png", ".hidden.png", ""]:
            with self.assertRaises(ic.ImportError_, msg=bad):
                ic.load_image_map({"file-a": bad}, Path("."))

    def test_alt_brackets_escaped(self):
        r = ic.convert('<img alt="a]b" src="https://f.example.test/file-Q1">', lesson_id="demo", image_map={"file-Q1": "m.png"})
        self.assertEqual(r.body, r"![a\]b](/lessons/demo/m.png)")
        r = ic.convert("<card>\n</card>", lesson_id="demo", visual_map={"1": {"file": "v.png", "alt": "a]b [c"}})
        self.assertEqual(r.body, r"![a\]b \[c](/lessons/demo/v.png)")
        self.assertEqual(ic.convert(r.body, lesson_id="demo").body, r.body)


class WholeDocumentTest(unittest.TestCase):
    def test_fixture_matches_expected(self):
        raw = (FIXTURES / "raw.md").read_text(encoding="utf-8")
        image_map, _ = ic.load_image_map("images.json", FIXTURES)
        r = ic.convert(raw, base_level=3, lesson_id="self-attention", image_map=image_map)
        expected = (FIXTURES / "expected.mdx").read_text(encoding="utf-8")
        self.assertEqual(ic.wrap("l1", r.body) + "\n", expected)
        self.assertEqual(r.removed_images, 1)

    def test_words_unchanged(self):
        """Every word of the raw text survives, except removed images and comments."""
        raw = (FIXTURES / "raw.md").read_text(encoding="utf-8")
        body = ic.convert(raw, lesson_id="self-attention", image_map={"file-AbC123": "a.png"}).body
        for word in ["Self-attention", "every", "earlier", "token.", "GPU", "free.", "key", "example", "details."]:
            self.assertIn(word, body)

    def test_idempotent(self):
        raw = (FIXTURES / "raw.md").read_text(encoding="utf-8")
        image_map, _ = ic.load_image_map("images.json", FIXTURES)
        once = ic.convert(raw, base_level=3, lesson_id="self-attention", image_map=image_map).body
        twice = ic.convert(once, base_level=3, lesson_id="self-attention", image_map=image_map).body
        self.assertEqual(once, twice)
        thrice = ic.convert(twice, base_level=3, lesson_id="self-attention").body
        self.assertEqual(once, thrice)

    def test_idempotent_on_tricky_snippets(self):
        for src in [
            r"- item \[ y \] tail",
            "> quote \\[ z \\]",
            "pay $5 for $x$ and {y} <a>",
            "    code\n\nText",
            "# H\n\nimport x",
        ]:
            once = conv(src)
            self.assertEqual(conv(once), once, src)

    def test_crlf_normalized(self):
        self.assertEqual(conv("a\r\nb"), "a\nb")


VISUAL_DOC = """Intro paragraph.
{@body layout="stack"}
{@body gap=2}
<card title="Attention weights">
  <box>
    <row label="token">
      {#each tokens as t}
<box kind="cell">{t}</box>
      {/each}
    </row>
<box>
  <svg viewBox="0 0 10 10"><rect width="4" height="4"/></svg>
</box>
  </box>
</card>
Between the widgets {x}.

<box tone="note">
Plain box widget
</box>

```html
<card title="not a widget">
</card>
```
Outro."""

VISUALS = {
    "1": {"file": "chatgpt-visual-1.png", "alt": "Attention weights {demo}"},
    "2": {"file": "chatgpt-visual-2.png", "alt": "Note"},
}


class VisualBlockTest(unittest.TestCase):
    def test_blocks_replaced_with_screenshots(self):
        r = ic.convert(VISUAL_DOC, lesson_id="demo", visual_map=VISUALS)
        self.assertEqual(
            r.body,
            "Intro paragraph.\n\n"
            "![Attention weights \\{demo\\}](/lessons/demo/chatgpt-visual-1.png)\n\n"
            "Between the widgets \\{x\\}.\n\n"
            "![Note](/lessons/demo/chatgpt-visual-2.png)\n\n"
            "```html\n<card title=\"not a widget\">\n</card>\n```\n"
            "Outro.",
        )
        self.assertEqual(r.visual_blocks, 2)

    def test_body_lines_belong_to_block(self):
        body = ic.convert(VISUAL_DOC, lesson_id="demo", visual_map=VISUALS).body
        self.assertNotIn("@body", body)
        self.assertNotIn("each", body)

    def test_nested_column0_box_does_not_end_outer_box(self):
        src = "<box>\n<box>\ninner\n</box>\nstill outer\n</box>\nafter"
        r = ic.convert(src, lesson_id="demo", visual_map={"1": {"file": "v.png", "alt": "v"}})
        self.assertEqual(r.body, "![v](/lessons/demo/v.png)\n\nafter")
        self.assertEqual(r.visual_blocks, 1)

    def test_card_in_code_block_is_not_a_visual(self):
        src = "```\n<card>\n</card>\n```"
        r = ic.convert(src, lesson_id="demo")
        self.assertEqual((r.body, r.visual_blocks), (src, 0))

    def test_indented_or_other_tags_are_not_visuals(self):
        self.assertEqual(conv("  <card>\n  </card>"), "  \\<card>\n  \\</card>")
        self.assertEqual(conv("x <cards>y</cards>"), "x \\<cards>y\\</cards>")

    def test_missing_map_entry_is_error(self):
        with self.assertRaises(ic.VisualError):
            ic.convert(VISUAL_DOC, lesson_id="demo", visual_map={"1": VISUALS["1"]})
        with self.assertRaises(ic.VisualError):
            ic.convert(VISUAL_DOC, lesson_id="demo")

    def test_unclosed_block_is_error(self):
        with self.assertRaises(ic.VisualError):
            ic.convert("<card>\nno end", lesson_id="demo", visual_map={"1": {"file": "v.png"}})

    def test_idempotent(self):
        once = ic.convert(VISUAL_DOC, lesson_id="demo", visual_map=VISUALS).body
        self.assertEqual(ic.convert(once, lesson_id="demo").body, once)

    def test_single_line_and_self_closing_visuals(self):
        vm = {"1": {"file": "a.png"}, "2": {"file": "b.png"}}
        r = ic.convert("<card>x</card>\n<box />\nafter", lesson_id="demo", visual_map=vm)
        self.assertEqual(r.body, "![](/lessons/demo/a.png)\n\n![](/lessons/demo/b.png)\n\nafter")
        self.assertEqual(r.visual_blocks, 2)

    def test_visual_without_lesson_id_is_input_error(self):
        with self.assertRaises(ic.ImportError_):
            ic.convert("<card>\n</card>", visual_map={"1": {"file": "v.png"}})

    def test_visual_map_validation(self):
        with self.assertRaises(ic.ImportError_):
            ic.load_visual_map({"0": {"file": "a.png"}}, Path("."))
        with self.assertRaises(ic.ImportError_):
            ic.load_visual_map({"1": {"file": "../a.png"}}, Path("."))
        with self.assertRaises(ic.ImportError_):
            ic.load_visual_map({"1": "a.png"}, Path("."))
        self.assertEqual(ic.load_visual_map({"1": {"file": "a.png"}}, Path("."))[0], {"1": {"file": "a.png"}})


DIL_DOC = """Intro with a claim.<FileCite ref="turn0file0" line_range_start={12} line_range_end={18}/>
<grid columns={2} gap={3}>
  <card gap={2}>
    <text weight="medium">inner text never ends the grid</text>
  </card>
<box>
column-0 nested box
</box>
</grid>
Middle paragraph.
<svg viewBox="0 0 120 40" width="100%">
  <rect x="2" y="2" width="30" height="20"/>
  <text x="40" y="20">Q K V</text>
</svg>
<LearningViz type_id="DEMO_VIZ" locale_override="zh-CN"/>
<caption>Figure: weights per token, see `x_i`.<FileCite ref="turn0file0" line_range_start={3} line_range_end={9}/></caption>
<caption><FileCite ref="turn0file0" line_range_start={20} line_range_end={22}/></caption>
<FileCite ref="turn0file0" line_range_start={30} line_range_end={31}/>
<text weight="medium">Link to GPU inference</text>
Closing line with {braces}."""

DIL_MAP = {str(k): {"file": f"chatgpt-visual-{k}.png", "alt": f"visual {k}"} for k in range(1, 4)}


class DilTagTest(unittest.TestCase):
    def test_whole_document(self):
        r = ic.convert(DIL_DOC, lesson_id="demo", visual_map=DIL_MAP)
        self.assertEqual(
            r.body,
            "Intro with a claim.\n\n"
            "![visual 1](/lessons/demo/chatgpt-visual-1.png)\n\n"
            "Middle paragraph.\n\n"
            "![visual 2](/lessons/demo/chatgpt-visual-2.png)\n\n"
            "![visual 3](/lessons/demo/chatgpt-visual-3.png)\n\n"
            "*Figure: weights per token, see `x_i`.*\n\n"
            "**Link to GPU inference**\n\n"
            "Closing line with \\{braces\\}.",
        )
        self.assertEqual(r.visual_blocks, 3)
        self.assertEqual(ic.lint_mdx(r.body), [])
        self.assertEqual(ic.convert(r.body, lesson_id="demo").body, r.body)

    def test_top_level_grid_and_multiline_svg_and_self_closing(self):
        vm = {"1": {"file": "a.png"}}
        for src in [
            "<grid columns={2}>\n<card>x</card>\n</grid>",
            '<svg viewBox="0 0 10 10">\n  <circle r="2"/>\n</svg>',
            '<LearningViz type_id="DEMO_VIZ"/>',
            '<LearningViz\n  type_id="DEMO_VIZ"\n  data={{a: 1}}\n/>',
            "<Grid>\n</GRID>",
        ]:
            r = ic.convert(src + "\nafter", lesson_id="demo", visual_map=vm)
            self.assertEqual(r.body, "![](/lessons/demo/a.png)\n\nafter", src)

    def test_body_lines_and_shared_numbering(self):
        src = "{@body const [n,setN]=DIL.useState(1)}\n<card gap={3}>\n{#each items as it}\n<box>{it}</box>\n{/each}\n</card>\ntext\n<grid>\n</grid>"
        r = ic.convert(src, lesson_id="demo", visual_map={"1": {"file": "a.png"}, "2": {"file": "b.png"}})
        self.assertEqual(r.body, "![](/lessons/demo/a.png)\n\ntext\n\n![](/lessons/demo/b.png)")

    def test_caption_with_filecite_and_markdown(self):
        r = ic.convert('<caption>Weights for **x**, {k}<FileCite ref="r" line_range_start={1}/></caption>', lesson_id="demo")
        self.assertEqual(r.body, "*Weights for **x**, \\{k\\}*")

    def test_caption_with_only_filecite_is_dropped(self):
        self.assertEqual(conv('para\n<caption><FileCite ref="r" line_range_start={1} line_range_end={2}/></caption>\nnext'), "para\nnext")

    def test_filecite_with_space_after_angle_bracket_is_dropped(self):
        self.assertEqual(conv('one\n< FileCite ref="r" line_range_start={234} line_range_end={247}/>\ntwo'), "one\ntwo")
        self.assertEqual(conv('A claim.< Cite ref="s2"/> More.'), "A claim. More.")
        self.assertEqual(conv('< Entity value="X"/> y'), "X y")

    def test_lint_catches_leftover_citation_tags_with_or_without_space(self):
        self.assertTrue(ic.lint_mdx('text < FileCite ref="r"'))
        self.assertTrue(ic.lint_mdx('text \\< FileCite ref="r"'))
        self.assertEqual(ic.lint_mdx("a < b and c > d"), [])

    def test_standalone_filecite_line_is_dropped(self):
        self.assertEqual(conv('one\n<FileCite ref="r" line_range_start={1} line_range_end={2}/>\ntwo'), "one\ntwo")

    def test_inline_filecite_removed_but_kept_in_code(self):
        self.assertEqual(conv('A claim.<FileCite ref="r" line_range_start={5}/> More.'), "A claim. More.")
        self.assertEqual(conv('see `<FileCite ref="r"/>` here'), 'see `<FileCite ref="r"/>` here')

    def test_cite_memorycite_removed_and_entity_kept_as_text(self):
        self.assertEqual(conv('Claim.<Cite refs={["s0","s1"]}/> More.<Cite ref="s2"/>'), "Claim. More.")
        self.assertEqual(conv("one\n<MemoryCite />\ntwo"), "one\ntwo")
        self.assertEqual(
            conv('See <Entity value="Attention Is All You Need" category="other" disambig="2017 paper"/> for {x}.'),
            "See Attention Is All You Need for \\{x\\}.",
        )
        self.assertEqual(conv('kept `<Entity value="a"/>` in code'), 'kept `<Entity value="a"/>` in code')

    def test_text_line_becomes_bold_paragraph(self):
        self.assertEqual(conv('before\n<text weight="medium">Section title</text>\nafter'), "before\n\n**Section title**\n\nafter")

    def test_dil_tag_in_code_block_untouched(self):
        src = '```jsx\n<grid columns={2}>\n<caption>c</caption>\n<FileCite ref="r"/>\n```'
        self.assertEqual(conv(src), src)

    def test_text_after_visual_end_is_error_not_lost(self):
        vm = {"1": {"file": "a.png"}}
        for src in ['<LearningViz id="1" /> Here is the explanation.', "<card>widget</card> and the words after.", "<card>\nx\n</card> Trailing words."]:
            with self.assertRaises(ic.VisualError, msg=src):
                ic.convert(src, lesson_id="demo", visual_map=vm)

    def test_unclosed_visual_is_error(self):
        with self.assertRaises(ic.VisualError):
            ic.convert("<grid>\nno end", lesson_id="demo", visual_map={"1": {"file": "a.png"}})

    def test_self_closing_tags_with_template_strings_and_nested_braces(self):
        vm = {"1": {"file": "a.png"}}
        src = (
            "<box gap={1}>\n"
            "  {#each rows as d}\n"
            '    <box background="#16a34a" width={`${d[3]/16.47*100}%`} radius="sm"/>\n'
            '    <box style={{color: "red", width: `${d}px`}} />\n'
            "  {/each}\n"
            "</box>\n"
            "after"
        )
        r = ic.convert(src, lesson_id="demo", visual_map=vm)
        self.assertEqual(r.body, "![](/lessons/demo/a.png)\n\nafter")
        self.assertEqual(r.visual_blocks, 1)


class MultiLineBodyTest(unittest.TestCase):
    VM = {"1": {"file": "a.png"}}

    def test_multiline_array_statement_joins_block(self):
        src = (
            "Intro.\n\n"
            "{@body const qs=[\n"
            '{q:"Which shape [2, 3]?",opts:["(a)","b]","{c"],correct:1},\n'
            "{q:'it\\'s [x]',opts:[`t ${n[0]} [`],correct:0}\n"
            "]}\n"
            "{@body const [ans,setAns]=DIL.useState({})}\n"
            '<card gap={3}>\n  {#each qs as q}\n  <text>{q.q}</text>\n  {/each}\n</card>\n'
            "After."
        )
        r = ic.convert(src, lesson_id="demo", visual_map=self.VM)
        self.assertEqual(r.body, "Intro.\n\n![](/lessons/demo/a.png)\n\nAfter.")
        self.assertEqual(ic.lint_mdx(r.body), [])

    def test_several_multiline_statements(self):
        src = "{@body const f=(x)=>{\n  return x*2\n}}\n{@body const m=[\n[1,2],\n[3,4]\n]}\n<grid>\n</grid>"
        r = ic.convert(src, lesson_id="demo", visual_map=self.VM)
        self.assertEqual(r.body, "![](/lessons/demo/a.png)")

    def test_body_end_detection(self):
        lines = ["{@body const a=[", '"]",', "`${[1,2].length}]`", "]}", "<card>"]
        self.assertEqual(ic._body_statement_end(lines, 0), 3)
        self.assertEqual(ic._body_statement_end(["{@body const x=1}"], 0), 0)
        self.assertIsNone(ic._body_statement_end(["{@body const a=[", "never closed"], 0))
        self.assertIsNone(ic._body_statement_end(["{@body const a=(]}"], 0))

    def test_body_not_followed_by_visual_is_caught_by_lint(self):
        r = ic.convert("{@body const a=[\n1,\n2\n]}\n\nPlain paragraph.", lesson_id="demo")
        self.assertTrue(ic.lint_mdx(r.body))

    def test_unbalanced_body_is_not_absorbed(self):
        r = ic.convert("{@body const a=[\n1\n<card>\n</card>", lesson_id="demo", visual_map=self.VM)
        self.assertTrue(ic.lint_mdx(r.body))


class LintTest(unittest.TestCase):
    def test_lint_finds_leftovers(self):
        body = "ok line\nmid \\<card gap=3>\n\\{#each rows as r\\}\n{/each}\n\\{@body const x=1\\}\n\\<FileCite ref=1/>\ninner \\</card>"
        self.assertEqual(
            ic.lint_mdx(body),
            ["line 2: \\<c", "line 3: \\{#each", "line 4: {/each", "line 5: \\{@body", "line 6: \\<F", "line 7: \\</c"],
        )

    def test_lint_ignores_code_math_and_prose(self):
        body = "```\n\\<card>\n{#each x}\n```\n$$\n\\<grid\n$$\ninline `\\<box>` and $a \\<b$ and a\\<b and a \\<= b"
        self.assertEqual(ic.lint_mdx(body), [])

    def test_multiline_caption_is_caught_by_lint(self):
        r = ic.convert("<caption>first\nsecond</caption>", lesson_id="demo")
        self.assertTrue(ic.lint_mdx(r.body))


class MarkerTest(unittest.TestCase):
    def test_extract_and_splice(self):
        page = "---\ntitle: x\n---\n\n## L1\n\n" + ic.wrap("l1", "old") + "\n\n## L2\n"
        new = ic.splice(page, "l1", ic.wrap("l1", "new\nbody"))
        self.assertEqual(ic.extract_marked(new, "l1"), ("new\nbody", 8))
        self.assertTrue(new.endswith("\n\n## L2\n"))

    def test_splice_appends_when_missing(self):
        self.assertEqual(ic.splice("# Page\n", "l2", ic.wrap("l2", "b")), "# Page\n\n" + ic.wrap("l2", "b") + "\n")


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        raw_dir = self.repo / "content-raw" / "self-attention"
        raw_dir.mkdir(parents=True)
        shutil.copy(FIXTURES / "raw.md", raw_dir / "l1.md")
        shutil.copy(FIXTURES / "images.json", raw_dir / "images.json")
        self.manifest = raw_dir / "manifest.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "version": 1,
                    "lesson_id": "self-attention",
                    "segments": [
                        {
                            "name": "l1",
                            "raw": "l1.md",
                            "target": "content/docs/transformer/self-attention.mdx",
                            "base_level": 3,
                            "image_map": "images.json",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.page = self.repo / "content" / "docs" / "transformer" / "self-attention.mdx"
        self.page.parent.mkdir(parents=True)
        self.page.write_text("---\ntitle: Self-Attention\n---\n\n## L1 Intuition\n\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = ic.main(argv + ["--repo", str(self.repo)])
        return code, out.getvalue(), err.getvalue()

    def convert_into_page(self):
        raw = self.repo / "content-raw" / "self-attention" / "l1.md"
        return self.run_main(
            [
                str(raw),
                "--lesson-id", "self-attention",
                "--segment", "l1",
                "--base-level", "3",
                "--image-map", str(raw.parent / "images.json"),
                "--into", str(self.page),
            ]
        )

    def test_convert_writes_page_and_sidecar(self):
        code, _, err = self.convert_into_page()
        self.assertEqual(code, 0)
        self.assertIn("removed 1 image", err)
        expected = (FIXTURES / "expected.mdx").read_text(encoding="utf-8")
        self.assertIn(expected, self.page.read_text(encoding="utf-8"))
        sidecar = json.loads((self.repo / "content-raw" / "self-attention" / "l1.import.json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["version"], ic.__version__)
        self.assertEqual(sidecar["input"], "content-raw/self-attention/l1.md")
        self.assertEqual(len(sidecar["input_sha256"]), 64)
        self.assertEqual(sidecar["params"]["base_level"], 3)
        self.assertEqual(sidecar["params"]["segment"], "l1")
        self.assertEqual(sidecar["output"], "content/docs/transformer/self-attention.mdx")
        self.assertNotIn(self.tmp.name, json.dumps(sidecar))

    def test_convert_twice_replaces_block(self):
        self.convert_into_page()
        first = self.page.read_text(encoding="utf-8")
        self.convert_into_page()
        self.assertEqual(self.page.read_text(encoding="utf-8"), first)

    def test_stdout_mode(self):
        raw = self.repo / "content-raw" / "self-attention" / "l1.md"
        code, out, _ = self.run_main([str(raw), "--segment", "l1", "--lesson-id", "self-attention", "--no-sidecar"])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("{/* chatgpt:begin l1 */}\n"))
        self.assertTrue(out.endswith("{/* chatgpt:end l1 */}\n"))

    def test_check_passes(self):
        self.convert_into_page()
        code, out, _ = self.run_main(["--check", "--lesson-id", "self-attention"])
        self.assertEqual((code, out), (0, ""))
        code, _, _ = self.run_main(["--check", "--all"])
        self.assertEqual(code, 0)
        code, _, _ = self.run_main(["--check", "--manifest", str(self.manifest)])
        self.assertEqual(code, 0)

    def test_check_fails_on_edit_and_reports_line(self):
        self.convert_into_page()
        text = self.page.read_text(encoding="utf-8")
        text = text.replace("the idea is free", "the idea is cheap")
        self.page.write_text(text, encoding="utf-8")
        code, out, _ = self.run_main(["--check", "--all"])
        self.assertEqual(code, 1)
        line = next(i for i, ln in enumerate(text.split("\n"), 1) if "cheap" in ln)
        self.assertIn("lesson self-attention segment l1", out)
        self.assertIn(f"self-attention.mdx:{line}:", out)

    def test_check_fails_when_markers_missing(self):
        code, out, _ = self.run_main(["--check", "--all"])
        self.assertEqual(code, 1)
        self.assertIn("markers not found", out)

    def test_check_fails_when_raw_changes(self):
        self.convert_into_page()
        raw = self.repo / "content-raw" / "self-attention" / "l1.md"
        raw.write_text(raw.read_text(encoding="utf-8") + "\nExtra line.\n", encoding="utf-8")
        code, _, _ = self.run_main(["--check", "--all"])
        self.assertEqual(code, 1)

    def test_check_bad_manifest_exit_2(self):
        self.manifest.write_text("{not json", encoding="utf-8")
        code, _, err = self.run_main(["--check", "--all"])
        self.assertEqual(code, 2)
        self.assertNotIn(self.tmp.name, err)

    def test_check_without_scope_exit_2(self):
        code, _, _ = self.run_main(["--check"])
        self.assertEqual(code, 2)

    def test_visual_cli_missing_entry_exit_1_and_no_write(self):
        raw = self.repo / "content-raw" / "self-attention" / "l1.md"
        raw.write_text(VISUAL_DOC, encoding="utf-8")
        vm = raw.parent / "visuals.json"
        vm.write_text(json.dumps({"1": VISUALS["1"]}), encoding="utf-8")
        before = self.page.read_text(encoding="utf-8")
        code, _, err = self.run_main(
            [str(raw), "--lesson-id", "self-attention", "--segment", "l1", "--visual-map", str(vm), "--into", str(self.page)]
        )
        self.assertEqual(code, 1)
        self.assertIn("visual block 2", err)
        self.assertEqual(self.page.read_text(encoding="utf-8"), before)

    def test_visual_cli_sidecar_and_check(self):
        raw = self.repo / "content-raw" / "self-attention" / "l1.md"
        raw.write_text(VISUAL_DOC, encoding="utf-8")
        vm = raw.parent / "visuals.json"
        vm.write_text(json.dumps(VISUALS), encoding="utf-8")
        code, _, _ = self.run_main(
            [str(raw), "--lesson-id", "self-attention", "--segment", "l1", "--visual-map", str(vm), "--into", str(self.page)]
        )
        self.assertEqual(code, 0)
        sidecar = json.loads((raw.parent / "l1.import.json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["visual_blocks"], 2)
        self.assertEqual(sidecar["params"]["visual_map_entries"], VISUALS)
        self.assertEqual(sidecar["params"]["visual_map"], "content-raw/self-attention/visuals.json")
        # manifest without visual_map: check must fail, not silently drop the widgets
        code, out, _ = self.run_main(["--check", "--all"])
        self.assertEqual(code, 1)
        self.assertIn("no entry in --visual-map", out)
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        manifest["segments"][0]["visual_map"] = "visuals.json"
        self.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(self.run_main(["--check", "--all"])[0], 0)

    def test_unused_visual_map_entry_is_error(self):
        raw = self.repo / "content-raw" / "self-attention" / "l1.md"
        vm = raw.parent / "visuals.json"
        vm.write_text(json.dumps({"3": {"file": "x.png"}}), encoding="utf-8")
        code, _, err = self.run_main([str(raw), "--lesson-id", "self-attention", "--segment", "l1", "--visual-map", str(vm), "--no-sidecar"])
        self.assertEqual(code, 1)  # positional numbering: extra entries mean screenshots would land in the wrong place
        self.assertIn("visual map entries 3 match no visual block", err)

    def test_check_rejects_bad_manifest_values(self):
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        for key, value in [("base_level", "three"), ("raw", "../../outside.md"), ("target", "/abs/page.mdx")]:
            seg = dict(manifest["segments"][0], **{key: value})
            self.manifest.write_text(json.dumps(dict(manifest, segments=[seg])), encoding="utf-8")
            code, _, _ = self.run_main(["--check", "--all"])
            self.assertEqual(code, 2, key)
        self.assertEqual(self.run_main(["--check", "--lesson-id", "../x"])[0], 2)
        for key, value in [("image_map", "../../x.json"), ("visual_map", "/abs/v.json")]:
            seg = dict(manifest["segments"][0], **{key: value})
            self.manifest.write_text(json.dumps(dict(manifest, segments=[seg])), encoding="utf-8")
            self.assertEqual(self.run_main(["--check", "--all"])[0], 2, key)
        self.manifest.write_text(json.dumps(dict(manifest, lesson_id="Bad Id")), encoding="utf-8")
        self.assertEqual(self.run_main(["--check", "--all"])[0], 2)

    def test_lint_blocks_convert_and_check(self):
        raw = self.repo / "content-raw" / "self-attention" / "l1.md"
        raw.write_text("Intro\n  <grid>\n  </grid>\nend\n", encoding="utf-8")  # indented: not a visual block
        before = self.page.read_text(encoding="utf-8")
        code, _, err = self.run_main([str(raw), "--lesson-id", "self-attention", "--segment", "l1", "--into", str(self.page)])
        self.assertEqual(code, 1)
        self.assertIn("lint: fragment line 2", err)
        self.assertEqual(self.page.read_text(encoding="utf-8"), before)
        self.assertFalse((raw.parent / "l1.import.json").exists())
        code, _, _ = self.run_main([str(raw), "--lesson-id", "self-attention", "--segment", "l1", "--into", str(self.page), "--no-lint"])
        self.assertEqual(code, 0)
        code, out, _ = self.run_main(["--check", "--all"])
        self.assertEqual(code, 1)
        self.assertIn("leftover DIL syntax at line 2", out)

    def test_sidecar_records_version(self):
        self.convert_into_page()
        sidecar = json.loads((self.repo / "content-raw" / "self-attention" / "l1.import.json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["version"], ic.__version__)

    def test_usage_errors(self):
        raw = self.repo / "content-raw" / "self-attention" / "l1.md"
        self.assertEqual(self.run_main([str(raw)])[0], 2)  # no segment
        self.assertEqual(self.run_main([str(raw), "--segment", "bad name"])[0], 2)
        self.assertEqual(self.run_main([str(raw), "--segment", "l1", "--lesson-id", "../x"])[0], 2)
        self.assertEqual(self.run_main(["--all"])[0], 2)


if __name__ == "__main__":
    unittest.main()
