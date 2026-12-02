import inspect
import io
import os
import stat
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from model_repo_scan import cli, source as source_module
from model_repo_scan.load import InputError
from model_repo_scan.report import render
from model_repo_scan.rules import Finding, show
from model_repo_scan.source import CappedReader, Member, Source, load_archive, load_dir
from tests.helpers import make_tar, make_zip

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / 'samples'
TAR = [('h', 'hardlink', '../x'), ('b/l', 'symlink', '../../x'), ('d', 'chr', ''), ('p', 'fifo', ''), ('bd', 'blk', '')]
ZIP = [('l', 'symlink', '/etc'), ('ok', 'symlink', 'a/b'), ('p', 'fifo', ''), ('c', 'chr', '')]


class OtherTests(unittest.TestCase):
    def test_zip_unix_socket_is_reported(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as archive:
            info = zipfile.ZipInfo('socket')
            info.create_system = 3
            info.external_attr = (stat.S_IFSOCK | 0o600) << 16
            archive.writestr(info, b'')
        output, code = cli.scan_source(load_archive(buf.getvalue()))
        self.assertEqual(code, 1)
        self.assertIn('socket: archive-escape: special file (other)', output)
    def assert_archive_error(self, data: bytes, message: str) -> None:
        with self.assertRaises(InputError) as error:
            load_archive(data)
        self.assertEqual(str(error.exception), message)

    def assert_cli(self, args: list, output: str, error: str, code: int, reader: object = None) -> None:
        out, err = io.StringIO(), io.StringIO()
        self.assertEqual(cli.main(args, out, err, reader), code)
        self.assertEqual(out.getvalue(), output)
        self.assertEqual(err.getvalue(), error)

    def test_zip_unpacked_budget_checks_all_members_before_reading(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("a/data.pkl", b"x" * 24)
            archive.writestr("b/data.pkl", b"y" * 24)
        with patch.object(source_module, "UNPACKED_LIMIT", 47):
            self.assert_archive_error(buf.getvalue(), "archive is too large when unpacked")
        with patch.object(source_module, "UNPACKED_LIMIT", 48):
            self.assertEqual(load_archive(buf.getvalue()).label, "zip")

    def test_sparse_tar_logical_size_exceeds_unpack_limit(self) -> None:
        info = tarfile.TarInfo('sparse')
        info.type = tarfile.GNUTYPE_SPARSE
        header = bytearray(info.tobuf(format=tarfile.GNU_FORMAT))
        header[483:495] = b'%011o\0' % (source_module.UNPACKED_LIMIT + 1)
        header[148:156] = b'        '
        header[148:156] = b'%06o\0 ' % sum(header)
        self.assert_archive_error(bytes(header) + bytes(1024), 'archive is too large when unpacked')

    def test_prefixed_zip_is_detected_and_scanned(self) -> None:
        data = b'MZ self-extracting stub' + make_zip([('/etc/x', 'file', '')])
        source = load_archive(data)
        self.assertEqual(source.label, 'zip')
        self.assertEqual(source.members[0].name, '/etc/x')
        self.assertEqual(cli.scan_source(source)[1], 1)

    def test_tar_with_embedded_zip_is_scanned_as_tar(self) -> None:
        nested = make_zip([('harmless', 'file', '')])
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w') as archive:
            archive.addfile(tarfile.TarInfo('../escape'))
            info = tarfile.TarInfo('nested.zip')
            info.size = len(nested)
            archive.addfile(info, io.BytesIO(nested))
        with self.assertRaises(InputError):
            load_archive(buf.getvalue())

    def test_archive_error_empty_bytes(self) -> None:
        self.assert_archive_error(b'', 'cannot read archive')

    def test_archive_error_garbage_bytes(self) -> None:
        self.assert_archive_error(b'garbage' * 100, 'cannot read archive')

    def test_archive_error_bad_gzip_bytes(self) -> None:
        self.assert_archive_error(b'\x1f\x8bxx', 'cannot read archive')

    def test_archive_error_truncated_zip(self) -> None:
        self.assert_archive_error(make_zip([('a', 'file', '')])[:30], 'cannot read archive')

    def test_archive_error_truncated_tar(self) -> None:
        self.assert_archive_error(make_tar([('a', 'file', '')])[:100], 'cannot read archive')

    def test_archive_error_tar_with_20001_members(self) -> None:
        self.assert_archive_error(make_tar([('m%d' % i, 'file', '') for i in range(20001)]), 'archive has too many members')

    def test_archive_error_zip_with_20001_members(self) -> None:
        self.assert_archive_error(make_zip([('m%d' % i, 'file', '') for i in range(20001)]), 'archive has too many members')

    def test_archive_exactly_20000_members_is_accepted(self) -> None:
        data = make_tar([('m%d' % i, 'file', '') for i in range(20000)])
        self.assertEqual(cli.scan_source(load_archive(data)), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_archive_capped_reader_raises_over_the_limit(self) -> None:
        with self.assertRaisesRegex(InputError, '^archive is too large when unpacked$'):
            CappedReader(io.BytesIO(b'x' * 10), 5).read(10)

    def test_archive_capped_reader_passes_at_the_limit(self) -> None:
        self.assertEqual(CappedReader(io.BytesIO(b'x' * 5), 5).read(5), b'xxxxx')

    def test_load_dir_remote_code_model_members(self) -> None:
        result = load_dir(str(SAMPLES / 'remote-code-model'))
        self.assertEqual(result.label, 'folder')
        self.assertEqual(result.members, [Member('config.json', 'file', ''), Member('custom_generate', 'dir', ''), Member('custom_generate/generate.py', 'file', ''), Member('modeling_demo.py', 'file', '')])
        self.assertEqual(list(result.files), ['config.json'])

    def test_load_dir_clean_model_reads_two_config_files(self) -> None:
        self.assertEqual(list(load_dir(str(SAMPLES / 'clean-model')).files), ['config.json', 'tokenizer_config.json'])

    def test_load_dir_reads_through_the_seam(self) -> None:
        calls = []
        def reader(path: str, size: int) -> bytes:
            calls.append((path, size))
            return b'{}'
        load_dir(str(SAMPLES / 'clean-model'), reader)
        self.assertEqual(calls, [(str(SAMPLES / 'clean-model' / name), 1048577) for name in ('config.json', 'tokenizer_config.json')])

    def test_load_dir_too_many_entries(self) -> None:
        with patch.object(source_module, 'MEMBER_LIMIT', 2):
            with self.assertRaisesRegex(InputError, '^folder has too many entries$'):
                load_dir(str(SAMPLES / 'remote-code-model'))

    def test_directory_enumeration_stops_at_limit(self) -> None:
        seen = []
        @contextmanager
        def entries(_folder):
            def generate():
                for index in range(100):
                    seen.append(index)
                    yield SimpleNamespace(name=str(index))
            yield generate()
        with patch.object(source_module, 'MEMBER_LIMIT', 2), patch.object(source_module, 'scandir', entries):
            with self.assertRaisesRegex(InputError, 'folder has too many entries'):
                load_dir('/virtual')
        self.assertEqual(len(seen), 3)

    def test_reparse_directory_is_not_traversed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            junction = root / 'junction'
            junction.mkdir()
            (junction / 'modeling_secret.py').write_text('x')
            original_lstat = Path.lstat
            def fake_lstat(path, *args, **kwargs):
                info = original_lstat(path, *args, **kwargs)
                if path == junction:
                    return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
                return info
            with patch.object(Path, 'lstat', fake_lstat):
                source = load_dir(directory)
            self.assertNotIn('junction/modeling_secret.py', [member.name for member in source.members])
            output, code = cli.scan_source(source)
            self.assertEqual(code, 1)
            self.assertIn('junction: archive-escape:', output)

    def test_failed_member_lstat_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'file').touch()
            with patch.object(Path, 'lstat', side_effect=OSError('inaccessible')):
                with self.assertRaisesRegex(InputError, 'cannot read input'):
                    load_dir(directory)

    def test_load_dir_does_not_follow_a_symlink_member(self) -> None:
        self.assertEqual(cli.scan_source(Source('folder', [Member('link', 'symlink', '/etc')], {})), ('source: folder\nlink: archive-escape: symlink target /etc\nsummary: 1 findings, 0 info\n', 1))

    def test_member_beneath_symlink_is_reported(self) -> None:
        members = [Member('a', 'symlink', '.'), Member('a/b', 'symlink', '../outside')]
        text, code = cli.scan_source(Source('tar', members, {}))
        self.assertEqual(code, 1)
        self.assertIn('a/b: archive-escape: member has a symlink ancestor', text)

    def test_symlink_ancestor_alias_is_reported(self) -> None:
        members = [Member('./A/', 'symlink', '.'), Member('a//nested/file', 'file', '')]
        text, code = cli.scan_source(Source('zip', members, {}))
        self.assertEqual(code, 1)
        self.assertIn('a//nested/file: archive-escape: member has a symlink ancestor', text)

    def test_target_through_link_before_dotdot_is_reported(self) -> None:
        for kind in ("folder", "tar", "zip"):
            members = [Member("a", "symlink", "."), Member("link", "symlink", "a/../outside")]
            text, code = cli.scan_source(Source(kind, members, {}))
            self.assertEqual(code, 1)
            self.assertIn("link: archive-escape: symlink target a/../outside", text)

    def test_safe_link_chain_is_clean(self) -> None:
        members = [Member("weights", "file", ""), Member("current", "symlink", "weights"),
                   Member("latest", "symlink", "current")]
        self.assertEqual(cli.scan_source(Source("folder", members, {}))[1], 0)

    def test_link_cycle_is_reported(self) -> None:
        members = [Member("a", "symlink", "b"), Member("b", "symlink", "a")]
        self.assertEqual(cli.scan_source(Source("tar", members, {}))[1], 1)

    def test_duplicate_link_name_is_reported_as_ambiguous(self) -> None:
        members = [Member("a", "symlink", "safe"), Member("a", "symlink", ".."),
                   Member("b", "symlink", "a/file")]
        text, code = cli.scan_source(Source("tar", members, {}))
        self.assertEqual(code, 1)
        self.assertIn("b: archive-escape", text)

    def test_oversized_link_target_is_reported(self) -> None:
        members = [Member("link", "symlink", "a/" * 20000)]
        text, code = cli.scan_source(Source("tar", members, {}))
        self.assertEqual(code, 1)
        self.assertIn("link: archive-escape", text)

    def test_hardlink_target_through_symlink_is_reported(self) -> None:
        members = [Member("a", "symlink", "."), Member("hard", "hardlink", "a/../outside")]
        text, code = cli.scan_source(Source("tar", members, {}))
        self.assertEqual(code, 1)
        self.assertIn("hard: archive-escape: hardlink target a/../outside", text)

    def test_show_short_unchanged(self) -> None:
        self.assertEqual(show('abc'), 'abc')
        self.assertEqual(show('x' * 40), 'x' * 40)

    def test_show_cuts_at_40_with_dots(self) -> None:
        self.assertEqual(show('x' * 41), 'x' * 40 + '...')

    def test_show_replaces_non_ascii_and_control(self) -> None:
        self.assertEqual(show('a\u00e9\tb'), 'a??b')
        self.assertEqual(show('a\x00b'), 'a?b')

    def test_show_empty(self) -> None:
        self.assertEqual(show(''), '')

    def test_render_clean(self) -> None:
        self.assertEqual(render('folder', []), ('source: folder\nsummary: 0 findings, 0 info\n', 0))

    def test_render_findings_then_summary(self) -> None:
        findings = [Finding('a', 'remote-code', 'd1', False), Finding('b', 'archive-escape', 'd2', False)]
        self.assertEqual(render('zip', findings), ('source: zip\na: remote-code: d1\nb: archive-escape: d2\nsummary: 2 findings, 0 info\n', 1))

    def test_render_info_line_does_not_change_exit(self) -> None:
        self.assertEqual(render('folder', [Finding('p', 'pickle-present', 'd', True)]), ('source: folder\np: info pickle-present: d\nsummary: 0 findings, 1 info\n', 0))

    def test_cli_clean_model_exit_0(self) -> None:
        self.assert_cli([str(SAMPLES / 'clean-model')], 'source: folder\nsummary: 0 findings, 0 info\n', '', 0)

    def test_cli_remote_code_model_exit_1(self) -> None:
        expected = 'source: folder\nconfig.json: remote-code: auto_map.AutoConfig value configuration_demo.DemoConfig\nconfig.json: module-missing: auto_map.AutoConfig module file configuration_demo.py not in folder\nconfig.json: remote-code: auto_map.AutoModel value modeling_demo.DemoModel\nconfig.json: remote-code: auto_map.AutoTokenizer value example-org/other-repo--tokenization_dem...\nconfig.json: cross-repo-code: auto_map.AutoTokenizer repo example-org/other-repo\ncustom_generate/generate.py: custom-generate: python file in custom_generate\nsummary: 6 findings, 0 info\n'
        self.assert_cli([str(SAMPLES / 'remote-code-model')], expected, '', 1)

    def test_cli_path_fields_model_exit_1(self) -> None:
        expected = 'source: folder\nconfig.json: path-field-escape: speculators_config.verifier.name_or_path value /srv/other-model\ntokenizer_config.json: path-field-escape: chat_template[1] name ../../evil\nsummary: 2 findings, 0 info\n'
        self.assert_cli([str(SAMPLES / 'path-fields-model')], expected, '', 1)

    def assert_archive_cli(self, data: bytes, expected: str, code: int) -> None:
        def reader(path: str, size: int) -> bytes:
            return data[:size]
        self.assert_cli(['fake.tar'], expected, '', code, reader)

    def test_cli_tar_gz_exit_1(self) -> None:
        self.assert_archive_cli(make_tar(TAR, gz=True), 'source: tar\nh: archive-escape: hardlink target ../x\nb/l: archive-escape: symlink target ../../x\nd: archive-escape: special file (device)\np: archive-escape: special file (fifo)\nbd: archive-escape: special file (device)\nsummary: 5 findings, 0 info\n', 1)

    def test_cli_zip_exit_1(self) -> None:
        self.assert_archive_cli(make_zip(ZIP), 'source: zip\nl: archive-escape: symlink target /etc\np: archive-escape: special file (fifo)\nc: archive-escape: special file (device)\nsummary: 3 findings, 0 info\n', 1)

    def test_cli_tar_clean_exit_0(self) -> None:
        self.assert_archive_cli(make_tar([('model/', 'dir', ''), ('model/config.json', 'file', '')]), 'source: tar\nsummary: 0 findings, 0 info\n', 0)

    def test_cli_no_arguments(self) -> None:
        self.assert_cli([], '', 'error: expected one PATH argument\n', 2)

    def test_cli_two_arguments(self) -> None:
        self.assert_cli(['a', 'b'], '', 'error: expected one PATH argument\n', 2)

    def test_cli_unknown_option(self) -> None:
        self.assert_cli(['--x'], '', 'error: unknown option\n', 2)

    def test_cli_dash_is_unknown_option(self) -> None:
        self.assert_cli(['-'], '', 'error: unknown option\n', 2)

    def test_cli_unreadable(self) -> None:
        def reader(path: str, size: int) -> bytes:
            raise OSError()
        self.assert_cli(['fake.tar'], '', 'error: cannot read input\n', 2, reader)

    def test_cli_too_large(self) -> None:
        with patch.object(source_module, 'ARCHIVE_LIMIT', 10):
            self.assert_cli(['fake.tar'], '', 'error: input is too large\n', 2, lambda path, size: b'x' * 11)

    def test_cli_not_an_archive(self) -> None:
        self.assert_cli(['fake.tar'], '', 'error: cannot read archive\n', 2, lambda path, size: b'hello')

    def test_cli_folder_config_too_large_is_a_finding(self) -> None:
        self.assert_cli([str(SAMPLES / 'clean-model')], 'source: folder\nconfig.json: unreadable-json: too large\ntokenizer_config.json: unreadable-json: too large\nsummary: 2 findings, 0 info\n', '', 1, lambda path, size: b'x' * size)

    def test_cli_folder_unreadable_config(self) -> None:
        def reader(path: str, size: int) -> bytes:
            raise OSError()
        self.assert_cli([str(SAMPLES / 'clean-model')], '', 'error: cannot read input\n', 2, reader)

    def test_cli_error_does_not_echo_input(self) -> None:
        self.assert_cli(['fake.tar'], '', 'error: cannot read archive\n', 2, lambda path, size: b'secretvalue')

    def test_cli_module_runs_as_main(self) -> None:
        self.assertIn('if __name__ == "__main__":\n    sys.exit(main(sys.argv[1:], sys.stdout, sys.stderr))', inspect.getsource(cli))

    def test_check_script_is_executable(self) -> None:
        self.assertTrue(os.access(ROOT / 'check', os.X_OK))

    def test_code_has_no_forbidden_calls(self) -> None:
        for path in (ROOT / 'model_repo_scan').glob('*.py'):
            text = path.read_text()
            for term in ('os.environ', 'os.getenv', 'import os', 'subprocess', 'importlib', 'eval(', 'exec(', 'socket', 'urllib', 'tempfile', 'splitlines', 'extract', 'pickle.load', 'Unpickler', 'from pickle ', 'import pickle\n'):
                self.assertNotIn(term, text)
