"""scripts/site_table.py: the TCRMP site package, read for VEGA.

Covers, against the TCRMP_site_metadata 0.1.0 release the temperature module
pins (read only) and stand-in copies of it in a temporary folder:
- where the package is found: VEGA_SITE_METADATA first, then
  paths.site_metadata of the settings, then the clone of record in the
  platform tree; a relative value is refused;
- a release zip and an extracted folder read the same, each with its form,
  version and hash; a zip without the tables, a missing package and a
  package that does not hold together are refused in one sentence;
- a site code resolves to itself, an alias to its site (MSR to MRS, Meri
  Shoal), and a code the table does not hold raises naming it; every site
  is written with its name;
- code_in_name reads the code before the T number and nothing else;
- verify_record holds for an untouched package and names a changed or a
  missing one.

Run: env/bin/python scripts/tests/test_site_table.py   (CUDA_VISIBLE_DEVICES="")
"""
import hashlib
import os
import shutil
import sys
import tempfile
import traceback
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
sys.dont_write_bytecode = True
import _isolation  # noqa: E402
_isolation.install()
import run_snapshots_home as RSH  # noqa: E402
import site_table as ST  # noqa: E402

_R = []
_TMP = []
ROOT = RSH._read_settings(RSH.settings_file())['paths']['vicarius_root']
PINNED = os.path.join(ROOT, 'modules', 'tcrmp_temperature', 'github_repo', 'seed', 'reference',
                      'TCRMP_site_metadata_v0.1.0.zip')
SETTINGS_TEXT = "paths:\n  vicarius_root: {root}\n  site_metadata: '{site}'\n"


def check(c, m):
    if not c:
        raise AssertionError(m)


def run(fn):
    try:
        fn()
        _R.append((fn.__name__, True, ''))
        print(f"  PASS {fn.__name__}")
    except Exception as e:  # noqa: BLE001
        _R.append((fn.__name__, False, f"{e}\n{traceback.format_exc()}"))
        print(f"  FAIL {fn.__name__}: {str(e)[:300]}")


def tmpdir(prefix):
    d = tempfile.mkdtemp(prefix=prefix)
    _TMP.append(d)
    return d


def settings(site='', root=ROOT):
    path = os.path.join(tmpdir('st_settings_'), 'pipeline.yaml')
    with open(path, 'w') as fh:
        fh.write(SETTINGS_TEXT.format(root=root, site=site))
    return path


def refused(fn, words):
    try:
        fn()
    except ST.SiteTableError as e:
        msg = str(e)
        check(all(w in msg for w in words), f"refused, saying {words}: {msg}")
        return msg
    raise AssertionError(f"must refuse ({words})")


def extracted(prefix):
    folder = tmpdir(prefix)
    with zipfile.ZipFile(PINNED) as z:
        for n in z.namelist():
            if n.count('/') == 1 and not n.endswith('/'):
                with open(os.path.join(folder, n.split('/', 1)[1]), 'wb') as fh:
                    fh.write(z.read(n))
    return folder


def sha(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def test_where_the_package_is_found():
    os.environ.pop(ST.ENV_KEY, None)
    clone = os.path.join(ROOT, 'modules', 'tcrmp_site_metadata', 'github_repo')
    check(str(ST.package_path(settings())) == clone, f"blank: the clone of record: {ST.package_path(settings())}")
    check(str(ST.package_path(settings(PINNED))) == PINNED, "the setting wins over the clone")
    os.environ[ST.ENV_KEY] = PINNED
    try:
        check(str(ST.package_path(settings('/somewhere/else.zip'))) == PINNED, "the variable wins over the setting")
        os.environ[ST.ENV_KEY] = 'relative/site.zip'
        refused(lambda: ST.package_path(settings()), [ST.ENV_KEY, 'full path'])
    finally:
        os.environ.pop(ST.ENV_KEY, None)
    refused(lambda: ST.package_path(settings('relative/site.zip')), ['site_metadata'])
    refused(lambda: ST.package_path(settings(root="''")), ['platform tree'])


def test_a_release_zip_and_its_folder_read_the_same():
    z = ST.load(PINNED, settings())
    check(z.form == ST.FORM_ZIP and z.version == '0.1.0' and z.sha256 == sha(PINNED), f"the zip: {z.record()}")
    folder = extracted('st_folder_')
    f = ST.load(folder, settings())
    check(f.form == ST.FORM_FOLDER and f.version == '0.1.0' and len(f.sha256) == 64, f"the folder: {f.record()}")
    for code in ('CRB', 'MRS', 'MSR', 'GKT', 'BID'):
        check(z.resolve(code) == f.resolve(code), f"{code} reads the same both ways")
    rec = z.record()
    check(set(rec) == {'source', 'form', 'version', 'sha256', 'reader', 'reader_sha256'}
          and rec['reader'].endswith(os.path.join('tcrmp_site_metadata', 'reader.py')), f"the record: {rec}")


def test_codes_resolve_with_their_aliases_and_carry_names():
    t = ST.load(PINNED, settings())
    check(t.resolve('MSR') == 'MRS' and t.resolve('MRS') == 'MRS' and t.resolve('CRB') == 'CRB',
          "MSR is the short code of MRS")
    check(t.named('MRS') == 'MRS (Meri Shoal)' and t.named('CRB') == 'CRB (Coral Bay)', "names beside codes")
    check(t.named('ZQX') == 'ZQX' and t.name('ZQX') == '', "a code that is no site keeps no name")
    refused(lambda: t.resolve('ZQX'), ['ZQX'])


def test_code_in_name():
    cases = {'TCRMP20141208_clip_CRB_T108.jpeg': 'CRB', '/a/b/TCRMP20160301_clip_MSR_T601.jpg': 'MSR',
             'N1.jpg': None, 'TCRMP20141208_clip_CRB.jpeg': None, 'x_CRB_T5': 'CRB', 'CRB_T5': None, '': None,
             'TCRMP20141208_clip_CRB_T108_extra.jpeg': None}
    for name, want in cases.items():
        check(ST.code_in_name(name) == want, f"{name!r}: {ST.code_in_name(name)!r}, not {want!r}")


def test_bad_packages_are_refused_in_one_sentence():
    gone = os.path.join(tmpdir('st_gone_'), 'TCRMP_site_metadata_v9.9.9.zip')
    refused(lambda: ST.load(gone, settings()), ['missing', gone])
    empty = os.path.join(tmpdir('st_empty_'), 'empty.zip')
    with zipfile.ZipFile(empty, 'w') as z:
        z.writestr('TCRMP_site_metadata/README.md', 'nothing here')
    refused(lambda: ST.load(empty, settings()), ['VERSION', 'not a release'])
    junk = os.path.join(tmpdir('st_junk_'), 'junk.zip')
    with open(junk, 'wb') as fh:
        fh.write(b'not a zip at all')
    refused(lambda: ST.load(junk, settings()), ['cannot be read'])
    broken = extracted('st_broken_')
    with open(os.path.join(broken, 'code_aliases.csv'), 'a') as fh:
        fh.write('MSR,short_code,NOSUCH,,,\n')
    refused(lambda: ST.load(broken, settings()), ['does not hold together'])
    no_reader = os.path.join(tmpdir('st_noreader_'), 'platform')
    refused(lambda: ST.load(PINNED, settings(root=no_reader)), ['reader', 'missing'])


def test_verify_record_names_a_changed_or_missing_package():
    d = tmpdir('st_verify_')
    copy = os.path.join(d, 'TCRMP_site_metadata_v0.1.0.zip')
    shutil.copyfile(PINNED, copy)
    rec = ST.load(copy, settings()).record()
    check(ST.verify_record(rec) == [], "an untouched package holds")
    with open(copy, 'ab') as fh:
        fh.write(b'\0')
    check(any('changed' in p and '0.1.0' in p for p in ST.verify_record(rec)), "a changed package is named")
    os.unlink(copy)
    check(any('missing' in p for p in ST.verify_record(rec)), "a missing package is named")
    check(ST.verify_record({}) and ST.verify_record(None), "a freeze naming no table is named")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            run(fn)
    for t in _TMP:
        shutil.rmtree(t, ignore_errors=True)
    left = [t for t in _TMP if os.path.exists(t)]
    print("fixtures removed" if not left else f"fixtures NOT removed: {left}")
    ok = sum(1 for _, p, _ in _R if p)
    for n, p, det in _R:
        if not p:
            print(f"\n--- {n}\n{det}")
    print(f"{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) else 1)
