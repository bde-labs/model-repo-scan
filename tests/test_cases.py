import io
import json
import tempfile
import unittest
from pathlib import Path
from model_repo_scan.cli import scan_source
from model_repo_scan.source import InputError, Member, Source, load_archive, load_dir
from tests.helpers import make_tar, make_zip


class TicketCases(unittest.TestCase):

    def test_folder_clean_config_and_tokenizer(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('tokenizer_config.json', 'file', '')], {'config.json': b'{"model_type": "demo"}', 'tokenizer_config.json': b'{"chat_template": "{{ x }}"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_clean_empty_folder(self) -> None:
        source = Source("folder", [], {})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_clean_other_json_files_are_not_read(self) -> None:
        source = Source("folder", [('generation_config.json', 'file', '')], {'generation_config.json': b'{"auto_map": {"A": "x--y.Z"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_auto_map_string(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'config.json': b'{"auto_map": {"AutoModel": "modeling_demo.DemoModel"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoModel value modeling_demo.DemoModel\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_list_skips_null(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'config.json': b'{"auto_map": {"AutoTokenizer": [null, "modeling_demo.Tok"]}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoTokenizer value modeling_demo.Tok\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_list_both_entries(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'config.json': b'{"auto_map": {"AutoTokenizer": ["modeling_demo.Slow", "modeling_demo.Fast"]}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoTokenizer value modeling_demo.Slow\nconfig.json: remote-code: auto_map.AutoTokenizer value modeling_demo.Fast\nsummary: 2 findings, 0 info\n', 1))

    def test_folder_auto_map_module_missing(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"auto_map": {"AutoModel": "modeling_demo.DemoModel"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoModel value modeling_demo.DemoModel\nconfig.json: module-missing: auto_map.AutoModel module file modeling_demo.py not in folder\nsummary: 2 findings, 0 info\n', 1))

    def test_folder_auto_map_module_directory_is_not_a_file(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('modeling_demo.py', 'dir', '')], {'config.json': b'{"auto_map": {"AutoModel": "modeling_demo.DemoModel"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoModel value modeling_demo.DemoModel\nconfig.json: module-missing: auto_map.AutoModel module file modeling_demo.py not in folder\nsummary: 2 findings, 0 info\n', 1))

    def test_folder_auto_map_cross_repo(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"auto_map": {"AutoModel": "other-org/demo--modeling_demo.DemoModel"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoModel value other-org/demo--modeling_demo.DemoModel\nconfig.json: cross-repo-code: auto_map.AutoModel repo other-org/demo\nsummary: 2 findings, 0 info\n', 1))

    def test_folder_auto_map_dotted_module_present(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('pkg/mod.py', 'file', '')], {'config.json': b'{"auto_map": {"AutoModel": "pkg.mod.Cls"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoModel value pkg.mod.Cls\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_dotted_module_missing(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"auto_map": {"AutoModel": "pkg.mod.Cls"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoModel value pkg.mod.Cls\nconfig.json: module-missing: auto_map.AutoModel module file pkg/mod.py not in folder\nsummary: 2 findings, 0 info\n', 1))

    def test_folder_auto_map_value_without_dot(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"auto_map": {"AutoModel": "onlymodule"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoModel value onlymodule\nconfig.json: module-missing: auto_map.AutoModel module file onlymodule.py not in folder\nsummary: 2 findings, 0 info\n', 1))

    def test_folder_auto_map_in_tokenizer_config(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'tokenizer_config.json': b'{"auto_map": {"AutoTokenizer": "modeling_demo.Tok"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: remote-code: auto_map.AutoTokenizer value modeling_demo.Tok\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_in_processor_config(self) -> None:
        source = Source("folder", [('processor_config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'processor_config.json': b'{"auto_map": {"AutoProcessor": "modeling_demo.Proc"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nprocessor_config.json: remote-code: auto_map.AutoProcessor value modeling_demo.Proc\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_in_preprocessor_config(self) -> None:
        source = Source("folder", [('preprocessor_config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'preprocessor_config.json': b'{"auto_map": {"AutoImageProcessor": "modeling_demo.Img"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\npreprocessor_config.json: remote-code: auto_map.AutoImageProcessor value modeling_demo.Img\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_keys_in_file_order(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'config.json': b'{"auto_map": {"B": "modeling_demo.B", "A": "modeling_demo.A"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.B value modeling_demo.B\nconfig.json: remote-code: auto_map.A value modeling_demo.A\nsummary: 2 findings, 0 info\n', 1))

    def test_folder_auto_map_long_value_is_cut(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm.py', 'file', '')], {'config.json': b'{"auto_map": {"AutoModel": "mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm.C"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.AutoModel value mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm...\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_empty_object_or_null_or_empty_list(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('tokenizer_config.json', 'file', ''), ('processor_config.json', 'file', '')], {'config.json': b'{"auto_map": {}}', 'tokenizer_config.json': b'{"auto_map": null}', 'processor_config.json': b'{"auto_map": {"A": []}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_auto_map_not_an_object(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"auto_map": ["x"]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map is not an object\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_non_string_entry(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"auto_map": {"A": 5}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.A has a non-string entry\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_auto_map_non_string_list_entry(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"auto_map": {"A": [["x"]]}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.A has a non-string entry\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_custom_generate_python_file(self) -> None:
        source = Source("folder", [('custom_generate/generate.py', 'file', '')], {})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ncustom_generate/generate.py: custom-generate: python file in custom_generate\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_custom_generate_nested_python_file(self) -> None:
        source = Source("folder", [('custom_generate/sub/x.py', 'file', '')], {})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ncustom_generate/sub/x.py: custom-generate: python file in custom_generate\nsummary: 1 findings, 0 info\n', 1))

    def test_sensitive_folder_links_are_reported_without_following(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sub').mkdir()
            (root / 'sub' / 'payload').write_text('{"auto_map":{"AutoModel":"x.Y"}}')
            (root / 'config.json').symlink_to('sub/payload')
            (root / 'custom_generate').mkdir()
            (root / 'custom_generate' / 'generate.py').symlink_to('../sub/payload')
            output, code = scan_source(load_dir(str(root)))
            self.assertEqual(code, 1)
            self.assertIn('config is a link and was not scanned', output)
            self.assertIn('custom-generate: link in custom_generate was not scanned', output)

    def test_sensitive_archive_links_and_directory_links_are_reported(self) -> None:
        for maker in (make_tar, make_zip):
            for path in ('./config.json', 'custom_generate', './custom_generate/generate.py', 'custom_generate/sub'):
                with self.subTest(format=maker.__name__, path=path):
                    output, code = scan_source(load_archive(maker([(path, 'symlink', 'safe')])))
                    self.assertEqual(code, 1)
                    self.assertTrue('config is a link' in output or 'custom-generate:' in output)

    def test_sensitive_archive_hardlinks_are_reported(self) -> None:
        for path in ('config.json', 'custom_generate', 'custom_generate/generate.py'):
            with self.subTest(path=path):
                output, code = scan_source(load_archive(make_tar([(path, 'hardlink', 'safe')])))
                self.assertEqual(code, 1)
                self.assertTrue('config is a link' in output or 'custom-generate:' in output)

    def test_archive_custom_generate_normalized_paths(self) -> None:
        for maker in (make_tar, make_zip):
            for path in ('./custom_generate/payload.py', 'custom_generate//./sub/payload.py',
                         r'custom_generate\sub\payload.py'):
                with self.subTest(format=maker.__name__, path=path):
                    output, code = scan_source(load_archive(maker([(path, 'file', '')])))
                    self.assertEqual(code, 1)
                    self.assertIn('custom-generate: python file in custom_generate', output)

    def test_archive_custom_generate_normalization_does_not_match_other_directories(self) -> None:
        source = load_archive(make_tar([('./other/custom_generate/payload.py', 'file', '')]))
        self.assertEqual(scan_source(source)[1], 0)

    def test_folder_custom_generate_without_python_is_clean(self) -> None:
        source = Source("folder", [('custom_generate/readme.txt', 'file', ''), ('custom_generate', 'dir', '')], {})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_custom_generate_py_named_directory_is_clean(self) -> None:
        source = Source("folder", [('custom_generate/x.py', 'dir', '')], {})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_top_level_py_outside_custom_generate_is_clean(self) -> None:
        source = Source("folder", [('generate.py', 'file', ''), ('other/custom_generate/x.py', 'file', '')], {})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_chat_template_string_is_clean(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": "../../x"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_chat_template_list_dot_dot_name(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": [{"name": "default", "template": "x"}, {"name": "../../x", "template": "y"}]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: path-field-escape: chat_template[1] name ../../x\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_chat_template_list_slash_name(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": [{"name": "a/b"}]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: path-field-escape: chat_template[0] name a/b\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_chat_template_list_backslash_name(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": [{"name": "a\\\\b"}]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: path-field-escape: chat_template[0] name a\\b\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_chat_template_list_nul_name(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": [{"name": "a\\u0000b"}]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: path-field-escape: chat_template[0] name a?b\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_chat_template_list_drive_letter_name(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": [{"name": "C:x"}]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: path-field-escape: chat_template[0] name C:x\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_chat_template_list_embedded_dots_name(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": [{"name": "a..b"}]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: path-field-escape: chat_template[0] name a..b\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_chat_template_list_plain_names_are_clean(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": [{"name": "default"}, {"name": "tool_use"}, {"name": "a.b"}, {"name": "x;y"}]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_chat_template_list_odd_items_are_skipped(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": [1, "x", {"template": "t"}, {"name": 5}, null]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_chat_template_dict_bad_key(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": {"default": "x", "../x": "y"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: path-field-escape: chat_template key ../x\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_chat_template_dict_plain_keys_are_clean(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": {"default": "../x", "rag": "y"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_chat_template_null_or_number_is_clean(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', ''), ('config.json', 'file', '')], {'tokenizer_config.json': b'{"chat_template": null}', 'config.json': b'{"chat_template": 5}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_chat_template_in_config_json(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"chat_template": {"a/b": "x"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: chat_template key a/b\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_absolute_posix(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path": "/etc/model"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: name_or_path value /etc/model\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_windows_drive_backslash(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path": "C:\\\\models\\\\x"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: name_or_path value C:\\models\\x\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_windows_drive_slash(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path": "d:/models"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: name_or_path value d:/models\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_windows_drive_relative(self) -> None:
        for value in ('C:outside', 'd:'):
            source = Source('folder', [Member('config.json', 'file', '')],
                            {'config.json': json.dumps({'name_or_path': value}).encode()})
            text, code = scan_source(source)
            self.assertEqual(code, 1)
            self.assertIn('path-field-escape', text)

    def test_folder_name_or_path_windows_current_drive_root(self) -> None:
        data = json.dumps({"name_or_path": "\\models\\x"}).encode()
        source = Source("folder", [Member("config.json", "file", "")], {"config.json": data})
        text, code = scan_source(source)
        self.assertEqual(code, 1)
        self.assertIn("path-field-escape", text)

    def test_folder_name_or_path_unc(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path": "\\\\\\\\host\\\\share"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: name_or_path value \\\\host\\share\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_dot_dot_segment(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path": "models/../x"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: name_or_path value models/../x\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_dot_dot_backslash_segment(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path": "..\\\\x"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: name_or_path value ..\\x\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_nested_speculators_verifier(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"speculators_config": {"verifier": {"name_or_path": "/srv/other"}}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: speculators_config.verifier.name_or_path value /srv/other\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_suffix_key(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"base_name_or_path": "/x"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: base_name_or_path value /x\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_inside_list(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"items": [{"name_or_path": "ok/x"}, {"name_or_path": "/bad"}]}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: items[1].name_or_path value /bad\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_in_tokenizer_config(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"name_or_path": "../x"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: path-field-escape: name_or_path value ../x\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_name_or_path_hub_and_relative_values_are_clean(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path": "org/model", "a": {"name_or_path": "./local"}, "b": {"name_or_path": "..hidden"}, "c": {"name_or_path": "a..b"}, "e": {"name_or_path": "models/x"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_name_or_path_non_string_is_ignored(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path": 5, "a": {"name_or_path": null}, "b": {"name_or_path": ["/x"]}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_name_or_path_prefix_key_is_clean(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"name_or_path_x": "/x", "my_name": "/x"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_folder_name_or_path_findings_follow_file_order(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"b": {"name_or_path": "/1"}, "a": {"name_or_path": "/2"}, "name_or_path": "/0"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: path-field-escape: b.name_or_path value /1\nconfig.json: path-field-escape: a.name_or_path value /2\nconfig.json: path-field-escape: name_or_path value /0\nsummary: 3 findings, 0 info\n', 1))

    def test_folder_json_invalid(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: unreadable-json: invalid JSON\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_json_duplicate_key(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"a": 1, "a": 2}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: unreadable-json: duplicate key\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_json_duplicate_key_nested(self) -> None:
        source = Source("folder", [('tokenizer_config.json', 'file', '')], {'tokenizer_config.json': b'{"x": {"auto_map": {}, "auto_map": {"A": "m.C"}}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\ntokenizer_config.json: unreadable-json: duplicate key\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_json_nan_constant(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'{"a": NaN}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: unreadable-json: invalid JSON\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_json_array_top_level(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'[]'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: unreadable-json: not an object\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_json_too_deep(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'[' * 100000})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: unreadable-json: invalid JSON\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_json_bom_is_accepted(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'config.json': b'\xef\xbb\xbf{"auto_map": {"A": "modeling_demo.C"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: remote-code: auto_map.A value modeling_demo.C\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_json_one_bad_file_does_not_hide_the_next(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('tokenizer_config.json', 'file', ''), ('modeling_demo.py', 'file', '')], {'config.json': b'{', 'tokenizer_config.json': b'{"auto_map": {"A": "modeling_demo.C"}}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: unreadable-json: invalid JSON\ntokenizer_config.json: remote-code: auto_map.A value modeling_demo.C\nsummary: 2 findings, 0 info\n', 1))

    def test_folder_json_too_large(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'x' * 1048577})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: unreadable-json: too large\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_json_not_utf8(self) -> None:
        source = Source("folder", [('config.json', 'file', '')], {'config.json': b'\xff'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nconfig.json: unreadable-json: not valid UTF-8\nsummary: 1 findings, 0 info\n', 1))

    def test_folder_order_members_then_files_then_custom_generate(self) -> None:
        source = Source("folder", [('config.json', 'file', ''), ('tokenizer_config.json', 'file', ''), ('modeling_demo.py', 'file', ''), ('custom_generate/g.py', 'file', ''), ('evil', 'symlink', '/etc')], {'config.json': b'{"auto_map": {"A": "modeling_demo.C"}}', 'tokenizer_config.json': b'{"name_or_path": "/x"}'})
        source = Source(source.label, [Member(*item) for item in source.members], source.files)
        self.assertEqual(scan_source(source), ('source: folder\nevil: archive-escape: symlink target /etc\nconfig.json: remote-code: auto_map.A value modeling_demo.C\ntokenizer_config.json: path-field-escape: name_or_path value /x\ncustom_generate/g.py: custom-generate: python file in custom_generate\nsummary: 4 findings, 0 info\n', 1))

    def test_member_name_absolute_posix(self) -> None:
        source = Source("tar", [Member(*item) for item in [('/etc/x', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\n/etc/x: archive-escape: absolute path\nsummary: 1 findings, 0 info\n', 1))

    def test_member_name_absolute_backslash(self) -> None:
        source = Source("tar", [Member(*item) for item in [('\\x', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\n\\x: archive-escape: absolute path\nsummary: 1 findings, 0 info\n', 1))

    def test_member_name_drive_letter(self) -> None:
        source = Source("tar", [Member(*item) for item in [('C:x', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nC:x: archive-escape: absolute path\nsummary: 1 findings, 0 info\n', 1))

    def test_member_name_dot_dot_segment(self) -> None:
        source = Source("tar", [Member(*item) for item in [('a/../b', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\na/../b: archive-escape: dot-dot segment\nsummary: 1 findings, 0 info\n', 1))

    def test_member_name_dot_dot_only(self) -> None:
        source = Source("tar", [Member(*item) for item in [('..', 'dir', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\n..: archive-escape: dot-dot segment\nsummary: 1 findings, 0 info\n', 1))

    def test_member_name_dot_dot_backslash_segment(self) -> None:
        source = Source("tar", [Member(*item) for item in [('a\\..\\b', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\na\\..\\b: archive-escape: dot-dot segment\nsummary: 1 findings, 0 info\n', 1))

    def test_member_name_absolute_and_dot_dot_reports_absolute_only(self) -> None:
        source = Source("tar", [Member(*item) for item in [('/a/../b', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\n/a/../b: archive-escape: absolute path\nsummary: 1 findings, 0 info\n', 1))

    def test_member_name_dot_dot_inside_word_is_clean(self) -> None:
        source = Source("tar", [Member(*item) for item in [('a..b/c..d', 'file', ''), ('..hidden', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_member_name_plain_members_are_clean(self) -> None:
        source = Source("tar", [Member(*item) for item in [('model/', 'dir', ''), ('model/config.json', 'file', ''), ('model/weights.bin', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_member_name_non_ascii_is_shown_with_question_mark(self) -> None:
        source = Source("tar", [Member(*item) for item in [('/é', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\n/?: archive-escape: absolute path\nsummary: 1 findings, 0 info\n', 1))

    def test_member_name_long_is_cut(self) -> None:
        source = Source("tar", [Member(*item) for item in [('/nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn', 'file', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\n/nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn...: archive-escape: absolute path\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_inside_folder_is_clean(self) -> None:
        source = Source("tar", [Member(*item) for item in [('b/link', 'symlink', '../a'), ('link2', 'symlink', 'a/b'), ('link3', 'symlink', '.'), ('link4', 'symlink', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_member_symlink_escapes_from_subfolder(self) -> None:
        source = Source("tar", [Member(*item) for item in [('b/link', 'symlink', '../../x')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nb/link: archive-escape: symlink target ../../x\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_escapes_from_top(self) -> None:
        source = Source("tar", [Member(*item) for item in [('link', 'symlink', '../x')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nlink: archive-escape: symlink target ../x\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_absolute_target(self) -> None:
        source = Source("tar", [Member(*item) for item in [('link', 'symlink', '/etc')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nlink: archive-escape: symlink target /etc\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_backslash_absolute_target(self) -> None:
        source = Source("tar", [Member(*item) for item in [('link', 'symlink', '\\etc')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nlink: archive-escape: symlink target \\etc\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_drive_target(self) -> None:
        source = Source("tar", [Member(*item) for item in [('link', 'symlink', 'C:\\x')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nlink: archive-escape: symlink target C:\\x\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_escape_by_dot_dot_after_name(self) -> None:
        source = Source("tar", [Member(*item) for item in [('link', 'symlink', 'x/../..')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nlink: archive-escape: symlink target x/../..\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_to_parent_exactly_is_clean(self) -> None:
        source = Source("tar", [Member(*item) for item in [('b/link', 'symlink', '..')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_member_symlink_one_too_many_dot_dots(self) -> None:
        source = Source("tar", [Member(*item) for item in [('b/link', 'symlink', '../..')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nb/link: archive-escape: symlink target ../..\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_backslash_separator_target(self) -> None:
        source = Source("tar", [Member(*item) for item in [('link', 'symlink', '..\\x')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nlink: archive-escape: symlink target ..\\x\nsummary: 1 findings, 0 info\n', 1))

    def test_member_hardlink_inside_folder_is_clean(self) -> None:
        source = Source("tar", [Member(*item) for item in [('h', 'hardlink', 'a/b'), ('d/h2', 'hardlink', 'a/../b')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_member_hardlink_escape(self) -> None:
        source = Source("tar", [Member(*item) for item in [('h', 'hardlink', '../x')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nh: archive-escape: hardlink target ../x\nsummary: 1 findings, 0 info\n', 1))

    def test_member_hardlink_target_is_relative_to_archive_root_not_member_folder(self) -> None:
        source = Source("tar", [Member(*item) for item in [('d/h', 'hardlink', 'x/../../y')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nd/h: archive-escape: hardlink target x/../../y\nsummary: 1 findings, 0 info\n', 1))

    def test_member_hardlink_absolute_target(self) -> None:
        source = Source("tar", [Member(*item) for item in [('h', 'hardlink', '/etc/passwd')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nh: archive-escape: hardlink target /etc/passwd\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_with_dot_dot_in_own_name_reports_name_only(self) -> None:
        source = Source("tar", [Member(*item) for item in [('a/../l', 'symlink', '../../x')]], {})
        self.assertEqual(scan_source(source), ('source: tar\na/../l: archive-escape: dot-dot segment\nsummary: 1 findings, 0 info\n', 1))

    def test_member_symlink_absolute_name_and_target_reports_both(self) -> None:
        source = Source("tar", [Member(*item) for item in [('/l', 'symlink', '/x')]], {})
        self.assertEqual(scan_source(source), ('source: tar\n/l: archive-escape: absolute path\n/l: archive-escape: symlink target /x\nsummary: 2 findings, 0 info\n', 1))

    def test_member_special_device(self) -> None:
        source = Source("tar", [Member(*item) for item in [('dev', 'device', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\ndev: archive-escape: special file (device)\nsummary: 1 findings, 0 info\n', 1))

    def test_member_special_fifo(self) -> None:
        source = Source("tar", [Member(*item) for item in [('pipe', 'fifo', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\npipe: archive-escape: special file (fifo)\nsummary: 1 findings, 0 info\n', 1))

    def test_member_special_other(self) -> None:
        source = Source("tar", [Member(*item) for item in [('odd', 'other', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nodd: archive-escape: special file (other)\nsummary: 1 findings, 0 info\n', 1))

    def test_member_members_reported_in_order(self) -> None:
        source = Source("tar", [Member(*item) for item in [('b', 'fifo', ''), ('a', 'device', '')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nb: archive-escape: special file (fifo)\na: archive-escape: special file (device)\nsummary: 2 findings, 0 info\n', 1))

    def test_member_non_file_member_named_config_json_is_not_read(self) -> None:
        source = Source("tar", [Member(*item) for item in [('config.json', 'symlink', 'x')]], {})
        self.assertEqual(scan_source(source), ('source: tar\nconfig.json: unreadable-json: config is a link and was not scanned\nsummary: 1 findings, 0 info\n', 1))

    def test_archive_tar_plain_members_are_clean(self) -> None:
        source = load_archive(make_tar([("model/", "dir", ""), ("model/config.json", "file", "")]))
        self.assertEqual(scan_source(source), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_tar_zip_polyglot_starting_with_zip_magic_is_rejected(self) -> None:
        archive = make_tar([('PK\x03\x04x', 'file', ''), ('../evil', 'file', '')]) + make_zip([('safe', 'file', '')])
        with self.assertRaises(InputError):
            load_archive(archive)

    def test_zip_after_tar_is_not_silently_clean(self) -> None:
        archive = make_tar([('safe', 'file', '')]) + make_zip([('../evil', 'file', '')])
        with self.assertRaises(InputError):
            load_archive(archive)

    def test_zip_with_zero_tar_preamble_is_not_silently_clean(self) -> None:
        archive = bytes(1024) + make_zip([('../evil', 'file', '')])
        with self.assertRaises(InputError):
            load_archive(archive)

    def test_archive_tar_empty_archive_is_clean(self) -> None:
        source = load_archive(b"\x00" * 1024)
        self.assertEqual(scan_source(source), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_archive_tar_gz_hardlink_symlink_and_specials(self) -> None:
        source = load_archive(make_tar([("h", "hardlink", "../x"), ("b/l", "symlink", "../../x"), ("d", "chr", ""), ("p", "fifo", ""), ("bd", "blk", "")], gz=True))
        self.assertEqual(scan_source(source), ('source: tar\nh: archive-escape: hardlink target ../x\nb/l: archive-escape: symlink target ../../x\nd: archive-escape: special file (device)\np: archive-escape: special file (fifo)\nbd: archive-escape: special file (device)\nsummary: 5 findings, 0 info\n', 1))

    def test_archive_tar_absolute_and_dot_dot_names(self) -> None:
        source = load_archive(make_tar([("/etc/x", "file", ""), ("a/../b", "file", ""), ("ok", "file", "")]))
        self.assertEqual(scan_source(source), ('source: tar\n/etc/x: archive-escape: absolute path\na/../b: archive-escape: dot-dot segment\nsummary: 2 findings, 0 info\n', 1))

    def test_archive_tar_gz_clean_links_are_clean(self) -> None:
        source = load_archive(make_tar([("a", "file", ""), ("b/l", "symlink", "../a"), ("h", "hardlink", "a")], gz=True))
        self.assertEqual(scan_source(source), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_archive_zip_plain_members_are_clean(self) -> None:
        source = load_archive(make_zip([("model/", "dir", ""), ("model/c.json", "file", "")]))
        self.assertEqual(scan_source(source), ('source: zip\nsummary: 0 findings, 0 info\n', 0))

    def test_archive_zip_symlink_fifo_and_device(self) -> None:
        source = load_archive(make_zip([("l", "symlink", "/etc"), ("ok", "symlink", "a/b"), ("p", "fifo", ""), ("c", "chr", "")]))
        self.assertEqual(scan_source(source), ('source: zip\nl: archive-escape: symlink target /etc\np: archive-escape: special file (fifo)\nc: archive-escape: special file (device)\nsummary: 3 findings, 0 info\n', 1))

    def test_archive_zip_absolute_and_dot_dot_names(self) -> None:
        source = load_archive(make_zip([("/x", "file", ""), ("a/../b", "file", "")]))
        self.assertEqual(scan_source(source), ('source: zip\n/x: archive-escape: absolute path\na/../b: archive-escape: dot-dot segment\nsummary: 2 findings, 0 info\n', 1))

    def test_archive_zip_symlink_with_long_link_text(self) -> None:
        source = load_archive(make_zip([("l", "symlink", "x" * 5000)]))
        self.assertEqual(scan_source(source), ('source: zip\nl: archive-escape: symlink target /(link text too long)\nsummary: 1 findings, 0 info\n', 1))
