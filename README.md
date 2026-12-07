# model-repo-scan

See where a downloaded model folder or archive tells software to run code, unpickle objects, or touch files outside the folder.

[![Checks](https://github.com/bde-labs/model-repo-scan/actions/workflows/checks.yml/badge.svg)](https://github.com/bde-labs/model-repo-scan/actions/workflows/checks.yml) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue) ![Zero Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen) ![MIT License](https://img.shields.io/badge/license-MIT-green)

## Quickstart

```sh
# Run once without installing
uvx --from git+https://github.com/bde-labs/model-repo-scan model-repo-scan path/to/model

# Or install the command
pipx install git+https://github.com/bde-labs/model-repo-scan

# Or run from a clone
git clone https://github.com/bde-labs/model-repo-scan.git && cd model-repo-scan
python3 -B -m model_repo_scan.cli samples/clean-model
bash check    # unit tests plus the sample runs
```

A clean sample (exit 0):

```console
$ python3 -B -m model_repo_scan.cli samples/clean-model
source: folder
summary: 0 findings, 0 info
```

A sample with findings (exit 1):

```console
$ python3 -B -m model_repo_scan.cli samples/remote-code-model
source: folder
config.json: remote-code: auto_map.AutoConfig value configuration_demo.DemoConfig
config.json: module-missing: auto_map.AutoConfig module file configuration_demo.py not in folder
config.json: remote-code: auto_map.AutoModel value modeling_demo.DemoModel
...
```

## Details

An offline, read-only scanner for a downloaded model folder or a tar, tar.gz, or zip archive. A clean result does not mean a model is safe. This tool lists places where files tell software to run code, write files, or read files outside the folder, and nothing more. It does not import or run input code, extract archives, or go online.

From this directory, run:

```sh
python3 -B -m model_repo_scan.cli PATH
```

Exit 0 means no findings, 1 means one or more findings, and 2 means an input or command error. Output is ordered by members, config files, custom generation files, then pickle findings.

For folders only, the scanner reads these top-level regular files: `config.json`, `tokenizer_config.json`, `processor_config.json`, and `preprocessor_config.json`. Config checks apply to a folder only. Archives get member checks and zip archives also get pickle checks. Inputs that resemble both TAR and ZIP are rejected, including some TAR files containing a ZIP. A folder is walked without following symlinks.

On case-insensitive filesystems, a case-variant config name is checked when it resolves to the same file. Ambiguous or unresolvable aliases are reported. ZIP directory size and member count are checked before member metadata is allocated.

- `remote-code` lists `auto_map` references and malformed entries. `module-missing` identifies local module files absent from the folder. `cross-repo-code` identifies references to another repository.
- `custom-generate` lists Python files under `custom_generate/`.
- `path-field-escape` lists path-style `chat_template` names and escaping `name_or_path` values, including nested values.
- `unreadable-json` reports invalid JSON, duplicate keys, NaN, deep nesting, non-UTF-8 data, non-object roots, and oversized config files; these are never silently skipped.
- `archive-escape` checks folder and archive member names, link targets, and special files for extraction risks.

Limits are 1 MiB per config file, 64 MiB per archive file, 256 MiB when unpacked, and 20,000 members. Newer Transformers versions may read other `*_config.json` files with `auto_map`; this was not surveyed. Jinja template cost is not checked.

The scanner walks pickle opcodes without loading pickles or importing their named globals. It checks up to 200 regular files ending in `.bin`, `.pt`, `.pth`, `.ckpt`, or `.pkl` in a folder, at any depth. It also checks zip members named `data.pkl` or ending in `/data.pkl` in zip checkpoints and in a `.zip` given as PATH. Zip members other than `data.pkl` are not read. Tar archives are not read for pickles; no member bodies are read.

The allowlist is exactly: `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, `torch._utils._rebuild_parameter`, and `torch.<T>Storage` for T in Float, Double, Half, BFloat16, Long, Int, Short, Char, Byte, Bool. This allowlist is short on purpose: the full PyTorch `weights_only` allowlist was not read, so more real checkpoints show `unexpected-global` than PyTorch would refuse. Findings list imports only and are not a malware verdict. `pickle-present` means the pickle names only allowlisted globals, not that the file is safe. An unparseable pickle is `unreadable-pickle`.

The pickle cap is 16 MiB read from a raw pickle file. A larger file is still walked. If bytes after a complete pickle look like another pickle that crosses the cap, the scanner reports `too-large`. Those bytes may instead be raw tensor storage, so this conservative result can be a false positive. At most 2,000,000 opcodes and 8 consecutive pickles per file are walked; bytes after them are ignored. A zip checkpoint is opened by random access so its size does not matter, but a `.zip` given as PATH is read whole and limited to 64 MiB.

Samples are synthetic, with made-up names. Placeholder `.py` files contain only a comment and are never run. Tests build archives in memory. The tool was written from the Goal's plain statement of the rules, with no code copied from Transformers, vLLM, Keras, ONNX, PyTorch, or picklescan.

Sources: Transformers [GHSA-xrqw-3rrv-vx5w](https://github.com/advisories/GHSA-xrqw-3rrv-vx5w) and [GHSA-x9r9-c232-4q39](https://github.com/advisories/GHSA-x9r9-c232-4q39); vLLM [GHSA-h3rc-6mm3-gc2m](https://github.com/advisories/GHSA-h3rc-6mm3-gc2m) and [GHSA-qrj2-j723-m6w8](https://github.com/advisories/GHSA-qrj2-j723-m6w8); Keras [GHSA-hqp4-2352-xf5r](https://github.com/advisories/GHSA-hqp4-2352-xf5r) and [GHSA-58hv-7753-xmfq](https://github.com/advisories/GHSA-58hv-7753-xmfq); PyTorch [GHSA-v32g-mr63-3j83](https://github.com/advisories/GHSA-v32g-mr63-3j83).

## Contributing

Bug reports and false-positive or false-negative cases are welcome. Open an issue at https://github.com/bde-labs/model-repo-scan/issues. For questions and ideas, use https://github.com/bde-labs/model-repo-scan/discussions. Please use synthetic samples only.
