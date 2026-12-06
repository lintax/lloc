"""[app].language_names: a project's own name for a language (pt next to pt-BR)."""
import json
import unittest

from lloc.config import ConfigError, load
from lloc.hashes import text_hash
from lloc.prompts import build_translate_prompt
from lloc.store import classify, entry_src, locale_path

from .helpers import L10N_TOML, make_project, make_tmpdir
from .test_workspace import WS_CONFIG, make_workspace, member

LANGS = 'languages = ["ru", "de"]'


def _toml(langs: str, names: str = "") -> str:
    toml = L10N_TOML.replace(LANGS, f"languages = {langs}")
    if names:
        toml = toml.replace('base_language = "en"\n', f'base_language = "en"\nlanguage_names = {names}\n')
    return toml


def _write_locale(project, lang: str, src_of) -> None:
    p = locale_path(project.root, lang)
    p.parent.mkdir(parents=True, exist_ok=True)
    strings = {k: {"text": f"[{lang}] {e.text}", "src": src_of(k, e), "model": "m"}
               for k, e in project.strings.items()}
    p.write_text(json.dumps({"version": 1, "language": lang, "strings": strings}), encoding="utf-8")


class TestLanguageNames(unittest.TestCase):
    def test_prompt_takes_the_project_name(self):
        project = make_project(make_tmpdir(self), _toml('["pt", "pt-BR"]', '{ pt = "Portuguese (Portugal)" }'))
        batch = list(project.strings.values())[:1]
        self.assertIn("Portuguese (Portugal)", build_translate_prompt(project, "pt", batch, {}))
        self.assertIn("Brazilian Portuguese", build_translate_prompt(project, "pt-BR", batch, {}))

    def test_unknown_language_or_empty_name_rejected(self):
        with self.assertRaises(ConfigError):
            make_project(make_tmpdir(self), _toml('["pt"]', '{ fr = "French (France)" }'))
        with self.assertRaises(ConfigError):
            make_project(make_tmpdir(self), _toml('["pt"]', '{ pt = " " }'))

    def test_without_names_entries_keep_the_plain_hash(self):
        # projects that set no names see no change: src stays the base hash
        project = make_project(make_tmpdir(self), _toml('["pt", "pt-BR"]'))
        for k, e in project.strings.items():
            self.assertEqual(entry_src(project, "pt", k), text_hash(e.text))
        same = make_project(make_tmpdir(self), _toml('["pt"]', '{ pt = "Portuguese" }'))
        k, e = next(iter(same.strings.items()))
        self.assertEqual(entry_src(same, "pt", k), text_hash(e.text))  # the built-in name itself

    def test_renamed_language_goes_stale_and_only_it(self):
        tmp = make_tmpdir(self)
        before = make_project(tmp, _toml('["pt", "pt-BR"]'))
        for lang in ("pt", "pt-BR"):
            _write_locale(before, lang, lambda k, e: text_hash(e.text))
        self.assertTrue(classify(before, "pt").clean)

        after = make_project(tmp, _toml('["pt", "pt-BR"]', '{ pt = "Portuguese (Portugal)" }'))
        st = classify(after, "pt")
        self.assertEqual(sorted(st.stale), sorted(after.strings))
        self.assertTrue(classify(after, "pt-BR").clean)

        # retranslated under the new name: up to date again
        _write_locale(after, "pt", lambda k, e: entry_src(after, "pt", k))
        self.assertTrue(classify(after, "pt").clean)

    def test_ambiguous_bare_code_is_reported(self):
        project = make_project(make_tmpdir(self), _toml('["pt", "pt-BR", "es", "zh", "zh-Hant", "ru"]'))
        found = project.ambiguous_languages()
        self.assertEqual(len(found), 1)  # es has no variant here, zh is already "Simplified Chinese"
        self.assertTrue(found[0].startswith("pt "))
        named = make_project(make_tmpdir(self), _toml('["pt", "pt-BR"]', '{ pt = "Portuguese (Portugal)" }'))
        self.assertEqual(named.ambiguous_languages(), [])

    def test_ambiguity_not_hidden_by_the_builtin_name_or_an_underscore(self):
        # naming pt plainly "Portuguese" is no naming at all; pt_BR is a variant of pt too
        same = make_project(make_tmpdir(self), _toml('["pt", "pt_BR"]', '{ pt = "Portuguese" }'))
        self.assertEqual(len(same.ambiguous_languages()), 1)

    def test_base_language_may_be_named_and_salts_nothing(self):
        project = make_project(make_tmpdir(self), _toml('["de"]', '{ en = "British English" }'))
        batch = list(project.strings.values())[:1]
        self.assertIn("British English", build_translate_prompt(project, "de", batch, {}))
        k, e = next(iter(project.strings.items()))
        self.assertEqual(entry_src(project, "de", k), text_hash(e.text))

    def test_workspace_tables_reach_members_with_fewer_languages(self):
        # [app] and [models] are inherited whole: a member without "de" must still load
        cfg = WS_CONFIG.replace('languages = ["ru", "de"]\n',
                                'languages = ["ru", "de"]\nlanguage_names = { de = "German (Austria)" }\n') \
            + '\n[models]\nde = "some-model"\n'
        ws = load(make_workspace(self, {"l10n/config.toml": cfg}))
        mobile = member(ws, "apps/mobile")  # languages = ["ru"]
        self.assertEqual(mobile.language_names, {})
        self.assertEqual(mobile.models, {})
        web = member(ws, "apps/web")
        self.assertEqual(web.language_name("de"), "German (Austria)")
        self.assertEqual(web.models, {"de": "some-model"})
        # a language of neither is still a typo
        bad = WS_CONFIG.replace('languages = ["ru", "de"]\n',
                                'languages = ["ru", "de"]\nlanguage_names = { dee = "German" }\n')
        with self.assertRaises(ConfigError):
            load(make_workspace(self, {"l10n/config.toml": bad}))

    def test_sibling_of_another_variant_gives_no_examples(self):
        from lloc.prompts import select_examples
        from lloc.store import save_locale
        # web names ru otherwise than core: core's ru is another variant, not an example for web's
        web_cfg = 'group = "tracker"\n\n[app]\ndescription = "Web."\nlanguage_names = { ru = "Russian (Belarus)" }\n' \
            '\n[output]\nadapter = "android-xml"\n[output.android-xml]\nres_dir = "res"\n'
        ws = load(make_workspace(self, {"apps/web/l10n.toml": web_cfg}))
        core = member(ws, "libs/core")
        save_locale(core.root, "ru", {"core_lock": {"text": "Проект заблокирован",
                                                    "src": text_hash("Project is locked"),
                                                    "model": "imported"}}, ["core_lock"])
        web = member(ws, "apps/web")
        self.assertEqual(select_examples(web, [web.strings["project_open"]], {}, lang="ru"), [])
        # mobile goes by the same name as core: it still learns from it
        mobile = member(ws, "apps/mobile")
        mobile.strings["project_open"] = web.strings["project_open"]
        self.assertIn(("Project is locked", "Проект заблокирован"),
                      select_examples(mobile, [mobile.strings["project_open"]], {}, lang="ru"))


if __name__ == "__main__":
    unittest.main()
