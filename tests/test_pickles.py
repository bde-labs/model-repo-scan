import io
import subprocess
import sys
import stat
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from model_repo_scan import cli, pickles as pickles_module, source as source_module
from model_repo_scan.load import default_read
from model_repo_scan.pickles import pickle_items as walk_pickle, zip_items as walk_zip
from model_repo_scan.source import Member, Source, load_archive, load_dir
from tests.helpers import make_tar
from tests.pickle_helpers import short, glob2, stack4, wrap, make_zip_with, OD

def pickle_items(where: str, data: bytes, cap: int = 16777216) -> list:
    return walk_pickle(where, data, cap)


def zip_items(where: str, data: io.BytesIO, cap: int = 16777216) -> list:
    return walk_zip(where, data, cap)


SAMPLES = Path(__file__).resolve().parent.parent / "samples"


class PickleTests(unittest.TestCase):
    def test_empty_stop_pickle_is_unreadable(self) -> None:
        for data in (b'.', b'0N.', b'1N.', b'\x94N.'):
            with self.subTest(data=data):
                items = pickle_items('empty.pkl', data)
                self.assertEqual(items, [('empty.pkl', 'unreadable-pickle', 'cannot parse opcodes', False)])

    def test_missing_optional_lzma_keeps_folder_scanning_available(self) -> None:
        program = r"""
import importlib.abc
import sys
for name in ('lzma', '_lzma', 'zipfile'):
    sys.modules.pop(name, None)
class BlockLzma(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == '_lzma':
            raise ModuleNotFoundError('_lzma unavailable')
sys.meta_path.insert(0, BlockLzma())
from model_repo_scan import cli
raise SystemExit(cli.main([sys.argv[1]], sys.stdout, sys.stderr))
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-B', '-c', program, directory],
                                    capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('summary: 0 findings, 0 info', result.stdout)

    def test_unresolved_global_positions_are_bounded(self) -> None:
        data = b'\x80\x02' + (b'\x82\x01' + b'0') * 1000 + b'N.'
        with patch.object(pickles_module, 'MAX_UNRESOLVED', 3):
            result = pickles_module.walk_pickles(data)
            self.assertEqual(len(result.unresolved), 3)
            self.assertTrue(result.unresolved_overflow)
            items = pickle_items('x.pkl', data, pickles_module.PICKLE_CAP)
        self.assertEqual(len(items), 4)
        self.assertTrue(all(item[1] == 'unresolved-global' and not item[3] for item in items))
        self.assertIn('remaining positions omitted', items[-1][2])

    def test_archive_directory_budget_precedes_zipfile_allocation(self) -> None:
        data = make_zip_with([('one', b'')])
        with patch.object(pickles_module, 'ZIP_DIRECTORY_LIMIT', 1), \
             patch.object(source_module.zipfile, 'ZipFile', side_effect=AssertionError('must not construct')):
            with self.assertRaisesRegex(source_module.InputError, 'zip directory is too large'):
                load_archive(data)

    def test_archive_member_budget_precedes_zipfile_allocation(self) -> None:
        data = make_zip_with([('one', b''), ('two', b'')])
        with patch.object(pickles_module, 'MEMBER_LIMIT', 1), \
             patch.object(source_module.zipfile, 'ZipFile', side_effect=AssertionError('must not construct')):
            with self.assertRaisesRegex(source_module.InputError, 'archive has too many members'):
                load_archive(data)

    def test_forged_eocd_count_is_checked_before_allocation(self) -> None:
        data = bytearray(make_zip_with([('one', b''), ('two', b''), ('three', b'')]))
        offset = data.rfind(b'PK\x05\x06')
        data[offset + 8:offset + 12] = b'\x01\x00\x01\x00'
        with patch.object(pickles_module, 'MEMBER_LIMIT', 2), \
             patch.object(source_module.zipfile, 'ZipFile', side_effect=AssertionError('must not construct')):
            with self.assertRaisesRegex(source_module.InputError, 'archive has too many members'):
                load_archive(bytes(data))

    def test_forged_checkpoint_count_is_checked_before_allocation(self) -> None:
        data = bytearray(make_zip_with([('one', b''), ('two', b''), ('three', b'')]))
        offset = data.rfind(b'PK\x05\x06')
        data[offset + 8:offset + 12] = b'\x01\x00\x01\x00'
        with patch.object(pickles_module, 'MEMBER_LIMIT', 2), \
             patch.object(pickles_module.zipfile, 'ZipFile', side_effect=AssertionError('must not construct')):
            self.assertEqual(zip_items('model.pt', io.BytesIO(data)),
                             [('model.pt', 'too-large', 'archive has too many members', False)])

    def test_zip64_classic_end_record_location(self) -> None:
        buffer = io.BytesIO()
        with patch.object(zipfile, 'ZIP64_LIMIT', 1):
            with zipfile.ZipFile(buffer, 'w') as archive:
                archive.writestr('data.pkl', wrap(glob2('os', 'system')))
        data = buffer.getvalue()
        end = zipfile._EndRecData(io.BytesIO(data))
        self.assertEqual(end[zipfile._ECD_SIGNATURE], zipfile.stringEndArchive64)
        self.assertEqual(pickles_module.zip_directory_problem(io.BytesIO(data)), '')
        end[zipfile._ECD_LOCATION] = data.rfind(zipfile.stringEndArchive)
        with patch.object(zipfile, '_EndRecData', return_value=end):
            self.assertEqual(pickles_module.zip_directory_problem(io.BytesIO(data)), '')

    def test_config_case_alias_is_read_on_case_insensitive_filesystem(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'CONFIG.JSON').write_text('{"auto_map":{"AutoModel":"modeling.X"}}')
            with patch.object(Path, 'samefile', return_value=True):
                output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertIn('config.json: remote-code:', output)

    def test_ambiguous_config_aliases_do_not_pass_clean(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'config.json').write_text('{}')
            if (Path(directory) / 'CONFIG.JSON').exists():
                self.skipTest('filesystem does not permit distinct case variants')
            (Path(directory) / 'CONFIG.JSON').write_text('{}')
            with patch.object(Path, 'samefile', return_value=True):
                output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertIn('ambiguous config filenames', output)

    def test_canonical_config_directory_is_reported_as_unscanned(self) -> None:
        for name in source_module.CONFIG_NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / name).mkdir()
                output, code = cli.scan_source(load_dir(directory))
                self.assertEqual(code, 1)
                self.assertIn(name + ': unreadable-json: config is not a regular file and was not scanned', output)

    def test_canonical_config_symlink_is_reported_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').symlink_to('missing.json')
            output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertEqual(output.count('config.json: unreadable-json:'), 1)
            self.assertIn('config is a link and was not scanned', output)

    def test_config_case_alias_link_is_reported_without_following(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'target').write_text('{}')
            (Path(directory) / 'CONFIG.JSON').symlink_to('target')
            with patch.object(Path, 'samefile', return_value=True):
                output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertIn('config is not a regular file and was not scanned', output)

    def test_canonical_config_is_scanned_even_with_case_variant_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text('{"auto_map":{"AutoModel":"modeling.X"}}')
            if (root / 'CONFIG.JSON').exists():
                self.skipTest('filesystem does not permit distinct case variants')
            (root / 'CONFIG.JSON').symlink_to('config.json')
            output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertIn('config.json: remote-code:', output)
            self.assertIn('ambiguous config filenames', output)

    def test_unresolvable_config_alias_does_not_hide_canonical_findings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text('{"auto_map":{"AutoModel":"modeling.X"}}')
            if (root / 'CONFIG.JSON').exists():
                self.skipTest('filesystem does not permit distinct case variants')
            (root / 'CONFIG.JSON').symlink_to('CONFIG.JSON')
            output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertIn('config alias cannot be resolved', output)
            self.assertIn('config.json: remote-code:', output)
    def test_dangling_case_variant_is_reported_with_or_without_canonical(self) -> None:
        for canonical in (False, True):
            with self.subTest(canonical=canonical), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                if canonical:
                    (root / 'config.json').write_text('{"auto_map":{"AutoModel":"modeling.X"}}')
                    if (root / 'CONFIG.JSON').exists():
                        self.skipTest('filesystem does not permit distinct case variants')
                (root / 'CONFIG.JSON').symlink_to('missing')
                output, code = cli.scan_source(load_dir(directory))
                self.assertEqual(code, 1)
                self.assertIn('CONFIG.JSON: unreadable-json: config alias cannot be resolved', output)
                if canonical:
                    self.assertIn('config.json: remote-code:', output)

    def test_case_variant_regular_file_with_missing_canonical_is_not_alias(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'CONFIG.JSON').write_text('{}')
            if (root / 'config.json').exists():
                self.skipTest('filesystem is case insensitive')
            output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 0)

    def test_prefixed_checkpoint_scans_zip_and_pickle_interpretations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            path.write_bytes(b'N.' + make_zip_with([('data.pkl', wrap(glob2('os', 'system')))]))
            output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertIn('model.pt:data.pkl: unexpected-global: os.system', output)

    def test_prefixed_checkpoint_does_not_hide_pickle_interpretation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            path.write_bytes(wrap(glob2('os', 'system')) + make_zip_with([('data.pkl', b'N.')]))
            output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertIn('model.pt: unexpected-global: os.system', output)

    def test_bad_archive_probe_becomes_input_error(self) -> None:
        for error in (ValueError('bad offset'), zipfile.BadZipFile('bad zip64')):
            with self.subTest(error=type(error).__name__):
                out, err = io.StringIO(), io.StringIO()
                with patch.object(source_module.zipfile, 'is_zipfile', side_effect=error):
                    code = cli.main(['fake.zip'], out, err, lambda path, size: b'not a zip')
                self.assertEqual(code, 2)
                self.assertEqual(out.getvalue(), '')
                self.assertEqual(err.getvalue(), 'error: cannot read archive\n')

    def test_bad_checkpoint_probe_is_a_finding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'model.pt').write_bytes(b'not a zip')
            with patch.object(source_module.zipfile, 'is_zipfile', side_effect=ValueError('bad offset')):
                output, code = cli.scan_source(load_dir(directory))
            self.assertEqual(code, 1)
            self.assertIn('model.pt: unreadable-pickle: cannot probe zip', output)
    def assert_items(self, items: list, expected: str) -> None:
        code = 0 if "summary: 0 findings" in expected else 1
        self.assertEqual(cli.scan_source(Source("folder", [], {}, tuple(items))), (expected, code))

    def test_folder_checkpoint_zip_member_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'model.pt'
            with patch.object(pickles_module, 'MEMBER_LIMIT', 2):
                checkpoint.write_bytes(make_zip_with([('one', b''), ('two', b'')]))
                self.assertEqual(cli.scan_source(load_dir(directory))[1], 0)
                checkpoint.write_bytes(make_zip_with([('one', b''), ('two', b''), ('three', b'')]))
                output, code = cli.scan_source(load_dir(directory))
                self.assertEqual(code, 1)
                self.assertIn('model.pt: too-large: archive has too many members', output)

    def test_checkpoint_directory_cap_is_checked_before_zipfile_allocation(self) -> None:
        data = make_zip_with([('one', b'')])
        with patch.object(pickles_module, 'ZIP_DIRECTORY_LIMIT', 1), \
             patch.object(pickles_module.zipfile, 'ZipFile', side_effect=AssertionError('must not construct')):
            items = zip_items('model.pt', io.BytesIO(data))
        self.assertEqual(items, [('model.pt', 'too-large', 'zip directory is too large', False)])

    def test_checkpoint_member_cap_is_checked_before_zipfile_allocation(self) -> None:
        data = make_zip_with([('one', b''), ('two', b'')])
        with patch.object(pickles_module, 'MEMBER_LIMIT', 1), \
             patch.object(pickles_module.zipfile, 'ZipFile', side_effect=AssertionError('must not construct')):
            items = zip_items('model.pt', io.BytesIO(data))
        self.assertEqual(items, [('model.pt', 'too-large', 'archive has too many members', False)])

    def test_pickle_allowlisted_globals_only_is_information(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(glob2("collections", "OrderedDict") + b")R" + glob2("torch._utils", "_rebuild_tensor_v2") + glob2("torch", "FloatStorage"))), 'source: folder\nw.bin: info pickle-present: 3 globals, all on the allowlist\nsummary: 0 findings, 1 info\n')

    def test_pickle_no_globals_is_information(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(b"N")), 'source: folder\nw.bin: info pickle-present: 0 globals, all on the allowlist\nsummary: 0 findings, 1 info\n')

    def test_pickle_all_ten_storage_types_are_allowed(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(b"".join(glob2("torch", name + "Storage") for name in ["Float", "Double", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte", "Bool"]))), 'source: folder\nw.bin: info pickle-present: 10 globals, all on the allowlist\nsummary: 0 findings, 1 info\n')

    def test_pickle_rebuild_parameter_is_allowed_via_stack_global(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(stack4("torch._utils", "_rebuild_parameter"), 4)), 'source: folder\nw.bin: info pickle-present: 1 globals, all on the allowlist\nsummary: 0 findings, 1 info\n')

    def test_pickle_traceback_frame_summary(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(glob2("traceback", "FrameSummary"))), 'source: folder\nw.bin: unexpected-global: traceback.FrameSummary\nsummary: 1 findings, 0 info\n')

    def test_pickle_pkgutil_resolve_name_via_stack_global(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(stack4("pkgutil", "resolve_name"), 4)), 'source: folder\nw.bin: unexpected-global: pkgutil.resolve_name\nsummary: 1 findings, 0 info\n')

    def test_pickle_protocol_0_text_pickle_os_system(self) -> None:
        self.assert_items(pickle_items("w.bin", b"cos\nsystem\n(S'ls'\ntR."), 'source: folder\nw.bin: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_pickle_inst_opcode_is_a_global(self) -> None:
        self.assert_items(pickle_items("w.bin", b"(ios\nsystem\n."), 'source: folder\nw.bin: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_pickle_near_miss_names_are_not_allowed(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(glob2("torch", "ComplexFloatStorage") + glob2("torch._utils", "_rebuild_tensor") + glob2("collections", "defaultdict") + glob2("torch", "floatstorage"))), 'source: folder\nw.bin: unexpected-global: torch.ComplexFloatStorage\nw.bin: unexpected-global: torch._utils._rebuild_tensor\nw.bin: unexpected-global: collections.defaultdict\nw.bin: unexpected-global: torch.floatstorage\nsummary: 4 findings, 0 info\n')

    def test_pickle_repeated_global_is_listed_once(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(glob2("os", "system") + glob2("os", "system"))), 'source: folder\nw.bin: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_pickle_globals_in_order_of_first_use_allowed_ones_skipped(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(glob2("os", "system") + OD + glob2("builtins", "eval"))), 'source: folder\nw.bin: unexpected-global: os.system\nw.bin: unexpected-global: builtins.eval\nsummary: 2 findings, 0 info\n')

    def test_pickle_stack_global_with_memoized_strings(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(short("os") + b"\x94" + short("system") + b"\x94" + b"h\x00h\x01\x93", 4)), 'source: folder\nw.bin: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_pickle_stack_global_with_binput_and_dup(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(short("os") + b"q\x00" + b"2" + b"0" + b"h\x00" + short("system") + b"\x93", 4)), 'source: folder\nw.bin: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_pickle_stack_global_with_unknown_memo_is_unresolved(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(b"h\x07" + short("system") + b"\x93", 4)), 'source: folder\nw.bin: unresolved-global: STACK_GLOBAL or extension code at byte 12\nsummary: 1 findings, 0 info\n')

    def test_pickle_stack_global_without_strings_is_unresolved(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(b"NN\x93", 4)), 'source: folder\nw.bin: unresolved-global: STACK_GLOBAL or extension code at byte 4\nsummary: 1 findings, 0 info\n')

    def test_pickle_stack_global_on_empty_stack_is_unresolved(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(b"\x93", 4)), 'source: folder\nw.bin: unresolved-global: STACK_GLOBAL or extension code at byte 2\nsummary: 1 findings, 0 info\n')

    def test_pickle_extension_opcode_is_unresolved(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(b"\x82\x01")), 'source: folder\nw.bin: unresolved-global: STACK_GLOBAL or extension code at byte 2\nsummary: 1 findings, 0 info\n')

    def test_pickle_unexpected_and_unresolved_both_reported(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(glob2("os", "system") + b"NN\x93", 4)), 'source: folder\nw.bin: unexpected-global: os.system\nw.bin: unresolved-global: STACK_GLOBAL or extension code at byte 15\nsummary: 2 findings, 0 info\n')

    def test_pickle_second_pickle_in_the_file_is_walked(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(OD) + wrap(glob2("os", "system"))), 'source: folder\nw.bin: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_later_pickle_crossing_cap_is_reported(self) -> None:
        later = wrap(b'X' + (100).to_bytes(4, 'little') + b'x' * 100 + glob2('os', 'system'))
        self.assert_items(pickle_items('w.bin', wrap(OD) + later, 64),
                          'source: folder\nw.bin: too-large: possible later pickle crosses 64 byte cap\nsummary: 1 findings, 0 info\n')

    def test_ambiguous_raw_storage_crossing_cap_is_conservatively_reported(self) -> None:
        storage = b'X' + (100).to_bytes(4, 'little') + b'x' * 100
        self.assert_items(pickle_items('w.bin', wrap(OD) + storage, 64),
                          'source: folder\nw.bin: too-large: possible later pickle crosses 64 byte cap\nsummary: 1 findings, 0 info\n')

    def test_later_truncation_keeps_earlier_global_finding(self) -> None:
        later = wrap(b'X' + (100).to_bytes(4, 'little') + b'x' * 100)
        self.assert_items(pickle_items('w.bin', wrap(glob2('os', 'system')) + later, 48),
                          'source: folder\nw.bin: unexpected-global: os.system\nw.bin: too-large: possible later pickle crosses 48 byte cap\nsummary: 2 findings, 0 info\n')

    def test_pickle_raw_bytes_after_the_pickle_are_ignored(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(OD) + b"\x00\x01raw storage bytes"), 'source: folder\nw.bin: info pickle-present: 1 globals, all on the allowlist\nsummary: 0 findings, 1 info\n')

    def test_pickle_only_eight_pickles_are_walked(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(OD) * 8 + wrap(glob2("os", "system"))), 'source: folder\nw.bin: info pickle-present: 8 globals, all on the allowlist\nsummary: 0 findings, 1 info\n')

    def test_pickle_empty_file_is_unreadable(self) -> None:
        self.assert_items(pickle_items("w.bin", b""), 'source: folder\nw.bin: unreadable-pickle: cannot parse opcodes\nsummary: 1 findings, 0 info\n')

    def test_pickle_not_a_pickle_is_unreadable(self) -> None:
        self.assert_items(pickle_items("w.bin", b"not a pickle"), 'source: folder\nw.bin: unreadable-pickle: cannot parse opcodes\nsummary: 1 findings, 0 info\n')

    def test_pickle_truncated_pickle_is_unreadable(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(glob2("os", "system"))[:-1]), 'source: folder\nw.bin: unreadable-pickle: cannot parse opcodes\nsummary: 1 findings, 0 info\n')

    def test_pickle_truncated_pickle_over_cap_is_too_large(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(glob2("os", "system")), 10), 'source: folder\nw.bin: too-large: pickle is larger than 10 bytes\nsummary: 1 findings, 0 info\n')

    def test_pickle_complete_pickle_followed_by_data_over_cap_is_walked(self) -> None:
        self.assert_items(pickle_items("w.bin", wrap(OD) + b"x" * 100, 33), 'source: folder\nw.bin: info pickle-present: 1 globals, all on the allowlist\nsummary: 0 findings, 1 info\n')

    def test_pickle_too_many_opcodes(self) -> None:
        with patch.object(pickles_module, 'MAX_OPS', 3):
            self.assert_items(pickle_items("w.bin", wrap(b"NNNNN")), 'source: folder\nw.bin: too-large: more than 3 opcodes\nsummary: 1 findings, 0 info\n')

    def test_pickle_too_many_distinct_globals(self) -> None:
        with patch.object(pickles_module, 'MAX_DISTINCT', 2):
            self.assert_items(pickle_items("w.bin", wrap(glob2("a", "b") + glob2("c", "d") + glob2("e", "f"))), 'source: folder\nw.bin: unexpected-global: a.b\nw.bin: unexpected-global: c.d\nw.bin: too-large: more than 2 distinct globals\nsummary: 3 findings, 0 info\n')

    def test_distinct_collection_is_bounded(self) -> None:
        data = wrap(b"".join(glob2("module", str(i)) for i in range(20000)))
        with patch.object(pickles_module, "MAX_DISTINCT", 2):
            result = pickles_module.walk_pickles(data)
        self.assertEqual(len(result.globals), 2)
        self.assertEqual(len(result.seen), 2)
        self.assertTrue(result.distinct_overflow)

    def test_malformed_deflate_in_pickle_is_a_finding(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("data.pkl", wrap(OD))
        data = bytearray(buf.getvalue())
        # Local file header is 30 bytes, followed by the nine-byte filename.
        data[39] = 0x07  # reserved DEFLATE block type
        items = zip_items("model.pt", io.BytesIO(data))
        self.assertEqual(items, [("model.pt", "unreadable-pickle", "cannot read zip", False)])
        source = load_archive(bytes(data))
        self.assertIn("unreadable-pickle", cli.scan_source(source)[0])

    @unittest.skipUnless(zipfile.lzma is not None, 'optional LZMA support unavailable')
    def test_corrupt_lzma_pickle_is_a_finding(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_LZMA) as archive:
            archive.writestr('data.pkl', wrap(OD))
        data = bytearray(buf.getvalue())
        name_len, extra_len = struct.unpack_from('<HH', data, 26)
        data[30 + name_len + extra_len + 4] = 0xff
        self.assertEqual(zip_items('model.pt', io.BytesIO(data)),
                         [('model.pt', 'unreadable-pickle', 'cannot read zip', False)])
        output, code = cli.scan_source(load_archive(bytes(data)))
        self.assertEqual(code, 1)
        self.assertIn('unreadable-pickle', output)

    @unittest.skipUnless(zipfile.lzma is not None, 'optional LZMA support unavailable')
    def test_corrupt_lzma_symlink_is_an_input_error(self) -> None:
        buf = io.BytesIO()
        info = zipfile.ZipInfo('link')
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        info.compress_type = zipfile.ZIP_LZMA
        with zipfile.ZipFile(buf, 'w') as archive:
            archive.writestr(info, 'target')
        data = bytearray(buf.getvalue())
        name_len, extra_len = struct.unpack_from('<HH', data, 26)
        data[30 + name_len + extra_len + 4] = 0xff
        with self.assertRaisesRegex(source_module.InputError, 'cannot read archive'):
            load_archive(bytes(data))

    def test_pickle_zip_unpacked_budget_checks_all_members(self) -> None:
        data = make_zip_with([("one/data.pkl", b"x" * 24), ("two/data.pkl", b"y" * 24)])
        with patch.object(pickles_module, "UNPACKED_LIMIT", 47):
            items = zip_items("model.pt", io.BytesIO(data))
        self.assertEqual(items, [("model.pt", "too-large", "archive is too large when unpacked", False)])

    def test_large_non_pickle_zip_members_do_not_hide_pickle_findings(self) -> None:
        data = make_zip_with([("weights", b"x" * 50), ("data.pkl", wrap(glob2("os", "system")))])
        with patch.object(pickles_module, "UNPACKED_LIMIT", 20):
            items = zip_items("model.pt", io.BytesIO(data))
        self.assertIn(("model.pt:data.pkl", "unexpected-global", "os.system", False), items)

    def test_zip_data_pkl_allowlisted(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("archive/data.pkl", wrap(OD)), ("archive/data/0", b"xxxx")]))), 'source: folder\nmodel.pt:archive/data.pkl: info pickle-present: 1 globals, all on the allowlist\nsummary: 0 findings, 1 info\n')

    def test_zip_data_pkl_unexpected(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("archive/data.pkl", wrap(glob2("pkgutil", "resolve_name")))]))), 'source: folder\nmodel.pt:archive/data.pkl: unexpected-global: pkgutil.resolve_name\nsummary: 1 findings, 0 info\n')

    def test_zip_top_level_data_pkl(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("data.pkl", wrap(glob2("os", "system")))]))), 'source: folder\nmodel.pt:data.pkl: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_zip_nested_data_pkl(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("a/b/data.pkl", wrap(glob2("os", "system")))]))), 'source: folder\nmodel.pt:a/b/data.pkl: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_zip_two_data_pkl_in_member_order(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("b/data.pkl", wrap(glob2("os", "system"))), ("a/data.pkl", wrap(OD))]))), 'source: folder\nmodel.pt:b/data.pkl: unexpected-global: os.system\nmodel.pt:a/data.pkl: info pickle-present: 1 globals, all on the allowlist\nsummary: 1 findings, 1 info\n')

    def test_zip_lookalike_names_are_ignored(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("archive/data.pkl.bak", wrap(glob2("os", "system"))), ("archive/mydata.pkl", wrap(glob2("os", "system")))]))), 'source: folder\nsummary: 0 findings, 0 info\n')

    def test_zip_without_data_pkl(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("archive/weights", b"xxxx")]))), 'source: folder\nsummary: 0 findings, 0 info\n')

    def test_zip_member_not_a_pickle(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("archive/data.pkl", b"not a pickle")]))), 'source: folder\nmodel.pt:archive/data.pkl: unreadable-pickle: cannot parse opcodes\nsummary: 1 findings, 0 info\n')

    def test_zip_member_over_cap(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(make_zip_with([("archive/data.pkl", wrap(OD))])), 10), 'source: folder\nmodel.pt:archive/data.pkl: too-large: pickle is larger than 10 bytes\nsummary: 1 findings, 0 info\n')

    def test_zip_garbage_bytes(self) -> None:
        self.assert_items(zip_items("model.pt", io.BytesIO(b"PK\x03\x04" + b"junk" * 50)), 'source: folder\nmodel.pt: unreadable-pickle: cannot read zip\nsummary: 1 findings, 0 info\n')

    def test_zip_without_where_prefix(self) -> None:
        self.assert_items(zip_items("", io.BytesIO(make_zip_with([("archive/data.pkl", wrap(glob2("os", "system")))]))), 'source: folder\narchive/data.pkl: unexpected-global: os.system\nsummary: 1 findings, 0 info\n')

    def test_archive_zip_input_walks_data_pkl(self) -> None:
        data = make_zip_with([('archive/data.pkl', wrap(glob2('pkgutil', 'resolve_name'))), ('archive/data/0', b'xxxx')])
        self.assertEqual(cli.scan_source(load_archive(data)), ('source: zip\narchive/data.pkl: unexpected-global: pkgutil.resolve_name\nsummary: 1 findings, 0 info\n', 1))

    def test_cli_zip_with_data_pkl_exit_1(self) -> None:
        data = make_zip_with([('archive/data.pkl', wrap(glob2('pkgutil', 'resolve_name'))), ('archive/data/0', b'xxxx')])
        def reader(path: str, size: int) -> bytes:
            return data[:size]
        out, err = io.StringIO(), io.StringIO()
        self.assertEqual(cli.main(['fake.zip'], out, err, reader), 1)
        self.assertEqual(out.getvalue(), 'source: zip\narchive/data.pkl: unexpected-global: pkgutil.resolve_name\nsummary: 1 findings, 0 info\n')
        self.assertEqual(err.getvalue(), '')

    def test_archive_tar_is_not_read_for_pickles(self) -> None:
        self.assertEqual(cli.scan_source(load_archive(make_tar([('model/data.pkl', 'file', '')]))), ('source: tar\nsummary: 0 findings, 0 info\n', 0))

    def test_load_dir_pickle_model_items(self) -> None:
        self.assertEqual(load_dir(str(SAMPLES / 'pickle-model')).pickle_items, (('ordered.bin', 'pickle-present', '1 globals, all on the allowlist', True), ('resolve.pt', 'unexpected-global', 'pkgutil.resolve_name', False), ('traceback.pkl', 'unexpected-global', 'traceback.FrameSummary', False)))

    def test_load_dir_zip_checkpoint_through_the_seams(self) -> None:
        data = make_zip_with([('archive/data.pkl', wrap(glob2('pkgutil', 'resolve_name')))])
        def reader(path: str, size: int) -> bytes:
            return b'PK\x03\x04'[:size] if path.endswith('resolve.pt') else default_read(path, size)
        def opener(path: str):
            return io.BytesIO(data) if path.endswith('resolve.pt') else open(path, 'rb')
        result = load_dir(str(SAMPLES / 'pickle-model'), reader, opener)
        self.assertEqual(cli.scan_source(result), ('source: folder\nordered.bin: info pickle-present: 1 globals, all on the allowlist\nresolve.pt:archive/data.pkl: unexpected-global: pkgutil.resolve_name\ntraceback.pkl: unexpected-global: traceback.FrameSummary\nsummary: 2 findings, 1 info\n', 1))

    def test_load_dir_pickle_file_limit(self) -> None:
        with patch.object(source_module, 'MAX_PICKLE_FILES', 2):
            self.assertEqual(cli.scan_source(load_dir(str(SAMPLES / 'pickle-model'))), ('source: folder\nordered.bin: info pickle-present: 1 globals, all on the allowlist\nresolve.pt: unexpected-global: pkgutil.resolve_name\ntraceback.pkl: too-large: more than 2 pickle files\nsummary: 2 findings, 1 info\n', 1))

    def test_cli_pickle_read_error(self) -> None:
        def reader(path: str, size: int) -> bytes:
            raise OSError()
        out, err = io.StringIO(), io.StringIO()
        self.assertEqual(cli.main([str(SAMPLES / 'pickle-model')], out, err, reader), 2)
        self.assertEqual(out.getvalue(), '')
        self.assertEqual(err.getvalue(), 'error: cannot read input\n')

    def test_cli_pickle_model_exit_1(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        self.assertEqual(cli.main([str(SAMPLES / 'pickle-model')], out, err), 1)
        self.assertEqual(out.getvalue(), 'source: folder\nordered.bin: info pickle-present: 1 globals, all on the allowlist\nresolve.pt: unexpected-global: pkgutil.resolve_name\ntraceback.pkl: unexpected-global: traceback.FrameSummary\nsummary: 2 findings, 1 info\n')
        self.assertEqual(err.getvalue(), '')

    def test_cli_pickle_findings_come_after_custom_generate(self) -> None:
        source = Source('folder', [Member('custom_generate/g.py', 'file', '')], {}, (('w.bin', 'unexpected-global', 'os.system', False),))
        self.assertEqual(cli.scan_source(source), ('source: folder\ncustom_generate/g.py: custom-generate: python file in custom_generate\nw.bin: unexpected-global: os.system\nsummary: 2 findings, 0 info\n', 1))

    def test_render_counts_pickle_info_separately(self) -> None:
        source = Source('folder', [], {}, (('a.bin', 'pickle-present', '1 globals, all on the allowlist', True), ('b.bin', 'unexpected-global', 'os.system', False)))
        self.assertEqual(cli.scan_source(source), ('source: folder\na.bin: info pickle-present: 1 globals, all on the allowlist\nb.bin: unexpected-global: os.system\nsummary: 1 findings, 1 info\n', 1))

    def test_pickle_where_and_global_are_shown_through_show(self) -> None:
        source = Source('folder', [], {}, (('w' * 45, 'unexpected-global', 'm' * 45 + '.f', False),))
        self.assertEqual(cli.scan_source(source), ('source: folder\n' + 'w' * 40 + '...: unexpected-global: ' + 'm' * 40 + '...\nsummary: 1 findings, 0 info\n', 1))
