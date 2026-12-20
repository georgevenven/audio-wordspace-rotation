"""Collect local research evidence and verify a clean extraction using Python 3.11."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from check_record import ROOT, digest, entries
from preflight import list_manifests

TITLE = 'audio-bridge-record'
GROUPS = {'__pycache__', '.git', 'models', 'cache', 'release', 'tools', 'sources', 'exhibit'}
TYPES = {'.md', '.txt', '.csv', '.json', '.jsonl', '.py', '.cpp', '.sh', '.sha256', '.npz', '.npy', '.gz'}
SKIP = {
    'sources/beans.txt': 'Full paper extracted locally. Use the published PDF.',
    'anchors/vocabulary.npz': 'Large table derived from native language-model embeddings.',
    'transport/vocab.npz': 'Large table derived from native language-model embeddings.',
    'switch/slots.npz': 'Large derived speech inputs. See switch preparation code.',
    'native/slots.npz': 'Large derived speech inputs. See native preparation code.',
    'timbre/views.npz': 'Large multi-encoder feature cache. See timbre preparation code.',
    'syllables/songmae.npz': 'Layer-six SongMAE features derived from the development recordings.',
    'song_attention/observation.so': 'Platform-specific Glimmer capture library. Rebuild with song_attention/compile.sh.',
}
VIEWS = {'song_view/template.html', 'song_view/inspect.js', 'song_view/check.cjs',
         'song_recall/reader.html', 'song_recall/recall.js', 'song_recall/check.cjs',
         'song_vocabulary/samples.html', 'song_vocabulary/samples.js', 'song_vocabulary/check.cjs'}
FORBIDDEN = {'.wav', '.flac', '.mp3', '.ogg', '.opus', '.m4a', '.webm', '.mp4', '.gguf',
             '.onnx', '.bin', '.so', '.pt', '.pdf', '.safetensors'}
PURPOSE = """# Local research record

Run the following from this directory with Python 3.11 or newer. No packages or network are required for this check.

    python -I tools/check_record.py

The verifier hashes the archived files and cross-checks the original experiment manifests. It lists external inputs whose hashes were verified on the research workstation when this archive was built. Matching hashes establish internal consistency. They cannot establish authorship or evaluation chronology.

Start at [the overview](README.md), [the ordinary chat result](question/REPORT.md), [how the interface works](METHOD.md) and [the BEANS-Next table](results/SCORECARD.md). For a quick test, run `python -I -B limits/stronger.py` from here to verify the limit on fixed letter biases. The [worked example](limits/README.md) walks through one pair by hand.

For compact standalone experiments, unpack [the question demo](release/ask-five-sounds.zip), [the five-vector replay](release/rotate-and-listen.zip), [the score check](release/beans-next-regrade.zip), [the syllable regrade](release/check-songs.zip) or [the rotation check](release/check-the-rotation.zip) into separate directories. Each archive has its own instructions and manifest. The interactive exhibits with listening samples stay on the original workstation. This record includes the source for rebuilding them.

This package preserves local research code, preread experiment notes, prediction records, interventions and derived measurements. Experiment code may refer to local paths and adjacent checkouts. Recomputing from raw audio requires separate model weights, datasets, published scoring code, native libraries and large local caches. No pretrained checkpoints, raw audio, full papers, built executables or private lab checkout are included. Review the original dataset and model terms before any distribution. Nothing has been uploaded.
"""


def gather():
    manifests = [str(p.relative_to(ROOT)) for p in list_manifests()]
    refs = {}
    for name in manifests:
        for rel, h in entries(ROOT / name):
            if refs.setdefault(rel, h) != h:
                raise ValueError(f'Inconsistent original hashes at {rel}')
    for rel, h in refs.items():
        if digest(ROOT / rel) != h:
            raise ValueError(f'An experiment input has changed at {rel}')
    selected = set(refs) | set(manifests)
    for part in ROOT.iterdir():
        if part.name in GROUPS or part.name.startswith('.'):
            continue
        for p in ([part] if part.is_file() else part.rglob('*')):
            if not p.is_file() or p.suffix not in TYPES or p.name == 'STATUS.md':
                continue
            rel = str(p.relative_to(ROOT))
            if p.suffix == '.jsonl' and rel not in refs:
                raise ValueError(f'Unsealed predictions {rel}')
            selected.add(rel)
    for folder, types in [('tools', {'.sh', '.cpp', '.py'}), ('exhibit', {'.py', '.tpl', '.js', '.cjs'})]:
        for p in (ROOT / folder).iterdir():
            if p.is_file() and p.suffix in types:
                selected.add(str(p.relative_to(ROOT)))
    selected.update(['sources/LICENSE', 'sources/USAGE_POLICY.md', 'sources/bn_LICENSE',
                     'release/five-sounds.zip', 'release/rotate-and-listen.zip', 'release/beans-next-regrade.zip',
                     'release/snr-source-audit.zip', 'release/ask-five-sounds.zip',
                     'release/check-songs.zip', 'release/check-the-rotation.zip',
                     'release/sound-keys.zip', 'release/check-presence.zip'])
    selected.update(VIEWS)
    missing = [dict(path=k, sha256=refs[k], reason=why, bytes=(ROOT / k).stat().st_size)
               for k, why in SKIP.items() if k in refs]
    selected -= set(SKIP)
    for rel in sorted(selected):
        path = ROOT / rel
        if (not path.is_file() or path.resolve() != path or not path.is_relative_to(ROOT)
                or path.suffix.lower() in FORBIDDEN or (path.suffix == '.html' and rel not in VIEWS)):
            raise ValueError(f'Invalid member {rel}')
        if path.suffix == '.zip':
            with zipfile.ZipFile(path) as inner:
                for member in inner.namelist():
                    part = Path(member)
                    if (part.suffix.lower() in FORBIDDEN | {'.zip', '.html'} or
                            part.is_absolute() or '..' in part.parts):
                        raise ValueError(f'Unexpected embedded member {rel} / {member}')
        if rel.startswith('cache/') and not (rel in refs and path.suffix == '.json'):
            raise ValueError(f'Unexpected cache entry {rel}')
    info = dict(format_version=1, experiment_manifests=manifests, external=missing)
    return selected, info


def pack():
    selected, info = gather()
    name = ROOT / 'release' / (TITLE + '.zip')
    tmp = name.with_suffix('.partial')
    static = {
        'record-index.json': (json.dumps(info, indent=2) + '\n').encode(),
        'START-HERE.md': PURPOSE.encode(),
    }
    def write(pack, rel, content):
        item = zipfile.ZipInfo(TITLE + '/' + rel, (2026, 12, 19, 0, 0, 0))
        item.compress_type = zipfile.ZIP_STORED if rel.endswith(('.zip', '.gz')) else zipfile.ZIP_DEFLATED
        item.external_attr = 0o100644 << 16
        pack.writestr(item, content, compresslevel=5)

    import hashlib
    with zipfile.ZipFile(tmp, 'w') as package:
        rows = []
        for rel in sorted(selected | static.keys()):
            data = static[rel] if rel in static else (ROOT / rel).read_bytes()
            rows.append(hashlib.sha256(data).hexdigest() + '  ' + rel + '\n')
            write(package, rel, data)
        write(package, 'SHA256SUMS.txt', ''.join(rows).encode())
    with tempfile.TemporaryDirectory(dir=ROOT / 'cache') as folder:
        with zipfile.ZipFile(tmp) as source:
            source.extractall(folder)
        for script in ['tools/check_record.py', 'limits/stronger.py']:
            subprocess.run([sys.executable, '-I', '-B', script], cwd=Path(folder) / TITLE, check=True)
    tmp.replace(name)
    checksum = digest(name)
    name.with_suffix('.zip.sha256').write_text(checksum + '  ' + name.name + '\n')
    print(name.name, name.stat().st_size, 'bytes', checksum)


if __name__ == '__main__':
    pack()
