"""scripts/site_table.py: the TCRMP site package, read for VEGA from its releases only.

Covers, against the package's clone of record and the TCRMP_site_metadata
0.1.0 release the temperature module pins (both read only), and stand-in
platform trees in a temporary folder whose clone of record is a git clone of
the real package (its tags and its release list RELEASES.csv):
- where the release is named: VEGA_SITE_METADATA first, then
  paths.site_metadata of the settings, else nothing named (the default);
  a relative value is refused;
- only a release zip whose sha256 is a row of the clone of record's release
  list is read; a package folder is refused before any of its code runs; a
  zip with the same tables in other bytes is refused as no release;
- the zip is read once: its hash and its tables come from the same bytes;
- the reader is the package's own, taken from the release's tag in the
  clone of record, and recorded with its hash;
- the default is the newest release of the release list, built by the
  package's own zip command into VEGA's data folder only when that folder
  does not already hold it; nothing is written into the clone; a file of
  that name with other bytes is refused and left as it is;
- an oversized zip, and a listed release whose table member is oversized,
  are refused without being read whole;
- keep writes read-only copies of the zip and the reader into a folder,
  reuses equal copies and refuses a different file under the same name;
- load_kept reads the kept copies after checking both hashes, and names a
  changed copy before any of its code runs;
- a site code resolves to itself, an alias to its site (MSR to MRS, Meri
  Shoal), and a code the table does not hold raises naming it; every site
  is written with its name; code_in_name reads the code before the T number.

Run: env/bin/python scripts/tests/test_site_table.py   (CUDA_VISIBLE_DEVICES="")
"""
import builtins
import hashlib
import io
import os
import shutil
import stat
import subprocess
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
REAL_CLONE = os.path.join(ROOT, 'modules', 'tcrmp_site_metadata', 'github_repo')
SETTINGS_TEXT = ("vicarius:\n  module_name: reef_point_seg\npaths:\n  vicarius_root: {root}\n"
                 "  decisions_releases_dir: '{home}'\n  site_metadata: '{site}'\n")
GIT = '/usr/bin/git'
GIT_ENV = dict(os.environ, GIT_OPTIONAL_LOCKS='0', GIT_AUTHOR_NAME='LO', GIT_AUTHOR_EMAIL='lo@example.invalid',
               GIT_COMMITTER_NAME='LO', GIT_COMMITTER_EMAIL='lo@example.invalid')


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


def settings(site='', root=ROOT, home=None):
    path = os.path.join(tmpdir('st_settings_'), 'pipeline.yaml')
    with open(path, 'w') as fh:
        fh.write(SETTINGS_TEXT.format(root=root, site=site, home=home or tmpdir('st_home_')))
    return path


def stand_in_platform(prefix='st_platform_'):
    """A platform tree whose clone of record is a git clone of the real package, a data
    home, and a settings file naming both with the site setting blank.

    Returns (settings path, clone folder, data home).
    """
    tree = tmpdir(prefix)
    clone = os.path.join(tree, 'modules', 'tcrmp_site_metadata', 'github_repo')
    subprocess.run([GIT, 'clone', '--quiet', '--no-hardlinks', REAL_CLONE, clone], check=True, env=GIT_ENV,
                   capture_output=True)
    home = os.path.join(tree, 'data_home')
    os.makedirs(home)
    return settings(root=tree, home=home), clone, home


def git(clone, *args):
    return subprocess.run([GIT, '-C', clone, *args], check=True, env=GIT_ENV, capture_output=True,
                          text=True).stdout


def ledger_row(clone, version):
    import csv
    with open(os.path.join(clone, 'RELEASES.csv'), newline='') as fh:
        return next(r for r in csv.DictReader(fh) if r['version'] == version)


def add_release_row(clone, zip_path, version):
    """Append a row for zip_path to the stand-in clone's working RELEASES.csv (not committed)."""
    with open(os.path.join(clone, 'RELEASES.csv'), 'a') as fh:
        fh.write(f"{version},2026-12-31T00:00:00-04:00,LO,patch,,{os.path.basename(zip_path)},{sha(zip_path)},"
                 f"{os.path.getsize(zip_path)},57,1,,,,\n")


def rezipped(version):
    """The pinned 0.1.0 tables in other bytes, under the name of release version."""
    other = os.path.join(tmpdir('st_rezip_'), f'TCRMP_site_metadata_v{version}.zip')
    with zipfile.ZipFile(PINNED) as src, zipfile.ZipFile(other, 'w', compression=zipfile.ZIP_DEFLATED) as dst:
        for n in src.namelist():
            dst.writestr(n, src.read(n))
    return other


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


def test_where_the_release_is_named():
    os.environ.pop(ST.ENV_KEY, None)
    check(ST.named_source(settings()) is None, f"blank: nothing named, so the default: {ST.named_source(settings())}")
    check(str(ST.named_source(settings(PINNED))) == PINNED, "the setting names a release")
    os.environ[ST.ENV_KEY] = PINNED
    try:
        check(str(ST.named_source(settings('/somewhere/else.zip'))) == PINNED, "the variable wins over the setting")
        os.environ[ST.ENV_KEY] = 'relative/site.zip'
        refused(lambda: ST.named_source(settings()), [ST.ENV_KEY, 'full path'])
    finally:
        os.environ.pop(ST.ENV_KEY, None)
    refused(lambda: ST.named_source(settings('relative/site.zip')), ['site_metadata'])
    refused(lambda: ST.load(PINNED, settings(root="''")), ['platform tree'])


def test_a_folder_is_refused_before_any_of_its_code_runs():
    """G2 (a) and N14: a package folder is never read, and its own reader never runs."""
    folder = extracted('st_folder_')
    os.makedirs(os.path.join(folder, 'tcrmp_site_metadata'))
    marker = os.path.join(tmpdir('st_marker_'), 'ran')
    with open(os.path.join(folder, 'tcrmp_site_metadata', 'reader.py'), 'w') as fh:
        fh.write(f"open({marker!r}, 'w').write('the folder reader ran')\n")
    refused(lambda: ST.load(folder, settings()), ['folder', 'release zip', 'RELEASES.csv'])
    check(not os.path.exists(marker), "the folder's own reader did not run")


def test_only_a_zip_the_release_list_holds_is_read():
    """G2 (a): the same tables in other bytes are no release."""
    t = ST.load(PINNED, settings())
    check(t.form == ST.FORM_ZIP and t.version == '0.1.0' and t.sha256 == sha(PINNED)
          and t.sha256 == ledger_row(REAL_CLONE, '0.1.0')['zip_sha256'], f"the pinned release: {t.record()}")
    other = os.path.join(tmpdir('st_rezip_'), 'TCRMP_site_metadata_v0.1.0.zip')
    with zipfile.ZipFile(PINNED) as src, zipfile.ZipFile(other, 'w', compression=zipfile.ZIP_DEFLATED) as dst:
        for n in src.namelist():
            dst.writestr(n, src.read(n))
    refused(lambda: ST.load(other, settings()), ['not a release', sha(other), 'RELEASES.csv'])


def test_the_release_list_is_read_as_committed_on_the_main_line():
    """N17: a row added to RELEASES.csv by hand is no release until it is committed on the
    package's main line; the record names the commit the list was read at."""
    path, clone, home = stand_in_platform('st_n17_')
    bad = rezipped('0.1.9')
    git(clone, 'tag', 'v0.1.9', 'v0.1.1')
    add_release_row(clone, bad, '0.1.9')
    refused(lambda: ST.load(bad, path), ['not a release', sha(bad), 'committed', 'main line', 'RELEASES.csv'])
    git(clone, 'checkout', '--quiet', '-b', 'side')
    git(clone, 'commit', '--quiet', '-am', 'stand-in: a release row on a side branch')
    ST._CACHE.clear()
    refused(lambda: ST.load(bad, path), ['not a release', 'committed', 'main line'])
    git(clone, 'checkout', '--quiet', 'main')
    git(clone, 'merge', '--quiet', '--ff-only', 'side')
    tip = git(clone, 'rev-parse', 'main').strip()
    ST._CACHE.clear()
    t = ST.load(bad, path)
    check(t.version == '0.1.9' and t.record().get('release_list_commit') == tip,
          f"read once committed on the main line, naming its commit: {t.record()}")
    with open(os.path.join(clone, 'RELEASES.csv'), 'w') as fh:
        fh.write('version,zip_file,zip_sha256\n')
    ST._CACHE.clear()
    check(ST.load(bad, path).version == '0.1.9', "the working file is never read: emptied, the committed list stands")


def test_repeated_or_malformed_rows_of_the_release_list_refuse_naming_the_row():
    """N21 (and N19, rows checked): a release list with a repeated version, zip file or zip
    hash, or a row that is not a release, refuses every read, naming the rows."""
    import csv
    with open(os.path.join(REAL_CLONE, 'RELEASES.csv'), newline='') as fh:
        header = next(csv.reader(fh))
    first = ledger_row(REAL_CLONE, '0.1.0')

    def line(**changes):
        row = {**first, **changes}
        return ','.join(row[k] for k in header)
    cases = ((line(), ['Row 4', 'repeats', 'version 0.1.0', 'row 2']),
             (line(zip_sha256='e' * 64), ['Row 4', 'repeats', 'version 0.1.0', 'row 2']),
             (line(version='0.1.7', zip_file='TCRMP_site_metadata_v0.1.7.zip'),
              ['Row 4', 'repeats', 'zip_sha256', 'row 2']),
             (line(version='0.1.7'), ['Row 4', 'repeats', 'zip_file', 'row 2']),
             (line(version='1.0'), ['Row 4', 'not a release']),
             (line(zip_sha256=''), ['Row 4', 'not a release']))
    for n, (text, words) in enumerate(cases):
        path, clone, home = stand_in_platform(f'st_n21_{n}_')
        with open(os.path.join(clone, 'RELEASES.csv'), 'a') as fh:
            fh.write(text + '\n')
        git(clone, 'commit', '--quiet', '-am', 'stand-in: a bad row')
        ST._CACHE.clear()
        msg = refused(lambda: ST.load(PINNED, path), words + ['RELEASES.csv'])
        check('--' not in msg and '.py' not in msg, f"no command in the refusal: {msg}")


def test_the_zip_is_hashed_and_read_from_one_read():
    """G2 (d) and N15: the hash and the tables come from one read of the zip's bytes."""
    copy = os.path.join(tmpdir('st_once_'), 'TCRMP_site_metadata_v0.1.0.zip')
    shutil.copyfile(PINNED, copy)
    opened = []
    real_b, real_io = builtins.open, io.open

    def counting(file, *a, **k):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == copy:
            opened.append(a[0] if a else k.get('mode', 'r'))
        return real_b(file, *a, **k)
    builtins.open, io.open = counting, counting
    try:
        ST._CACHE.clear()
        ST.load(copy, settings())
    finally:
        builtins.open, io.open = real_b, real_io
    check(len(opened) == 1, f"the zip is opened once, for both its hash and its tables: {opened}")


def test_the_reader_comes_from_the_releases_own_tag():
    """G2 (d): the reader is the package's own, from the release's tag in the clone of record."""
    t = ST.load(PINNED, settings())
    tagged = subprocess.run([GIT, '-C', REAL_CLONE, 'show', 'v0.1.0:tcrmp_site_metadata/reader.py'], check=True,
                            capture_output=True, env=GIT_ENV).stdout
    rec = t.record()
    check(rec['reader_sha256'] == hashlib.sha256(tagged).hexdigest() and 'v0.1.0' in rec['reader'],
          f"the reader of tag v0.1.0 and its hash: {rec}")
    check({'source', 'form', 'version', 'sha256', 'zip_file', 'release_list', 'reader', 'reader_sha256'} <= set(rec),
          f"the record names the release and the reader: {rec}")


def test_the_default_is_the_newest_release_built_by_the_package():
    """G2 (c): with nothing named, the newest release of the release list, built once by
    the package's own zip command into VEGA's data folder; the clone is left as it was."""
    os.environ.pop(ST.ENV_KEY, None)
    path, clone, home = stand_in_platform()
    before = git(clone, 'status', '--porcelain', '--ignored')
    t = ST.load(None, path)
    row = ledger_row(clone, '0.1.1')
    built = os.path.join(home, ST.DEFAULT_FOLDER, row['zip_file'])
    check(t.version == '0.1.1' and t.sha256 == row['zip_sha256'] and t.source == built and os.path.isfile(built)
          and sha(built) == row['zip_sha256'], f"the newest release, built into the data folder: {t.record()}")
    check(git(clone, 'status', '--porcelain', '--ignored') == before, "nothing was written into the clone")
    stamp = os.stat(built).st_mtime_ns, os.stat(built).st_ino
    main = os.path.join(clone, 'tcrmp_site_metadata', '__main__.py')
    os.rename(main, main + '.away')  # the package's command cannot run now, so a second build would refuse
    try:
        ST._CACHE.clear()
        ST.load(None, path)
    finally:
        os.rename(main + '.away', main)
    check((os.stat(built).st_mtime_ns, os.stat(built).st_ino) == stamp, "a release already there is not built again")
    os.chmod(built, 0o644)
    with open(built, 'ab') as fh:
        fh.write(b'\0')
    ST._CACHE.clear()
    refused(lambda: ST.load(None, path), [built, 'not the release', '0.1.1'])
    check(os.path.getsize(built) == int(row['zip_bytes']) + 1, "the file of other bytes is left as it is")


def test_a_built_release_is_checked_against_its_row():
    """N19: a release the package's zip command built with other bytes than its row records
    is refused and never kept in VEGA's data folder."""
    os.environ.pop(ST.ENV_KEY, None)
    path, clone, home = stand_in_platform('st_built_')
    real = ST._run_package

    def builds_other_bytes(_clone, args):
        out = args[args.index('--out') + 1]
        shutil.copyfile(PINNED, os.path.join(out, ledger_row(clone, '0.1.1')['zip_file']))
    ST._run_package = builds_other_bytes
    try:
        ST._CACHE.clear()
        refused(lambda: ST.load(None, path), ['built release 0.1.1', sha(PINNED), 'not kept'])
    finally:
        ST._run_package = real
    folder = os.path.join(home, ST.DEFAULT_FOLDER)
    check(not os.path.isdir(folder) or os.listdir(folder) == [], f"nothing kept: {os.listdir(folder)}")


def test_a_kept_path_outside_site_tables_is_never_read():
    """N19: a record naming a kept copy anywhere but directly under site_tables/ gives no
    table, even when the file there holds the right bytes."""
    t = ST.load(PINNED, settings())
    d = tmpdir('st_outside_')
    kept, _made = ST.keep(t, d)
    os.makedirs(os.path.join(d, 'elsewhere'))
    for key, name in (('zip', 'x.zip'), ('reader', 'x.reader.py')):
        shutil.copyfile(os.path.join(d, kept[key]), os.path.join(d, 'elsewhere', name))
    shutil.copyfile(os.path.join(d, kept['zip']), os.path.join(d, ST.KEPT_FOLDER, '.hidden.zip'))
    for zip_rel, reader_rel in (('elsewhere/x.zip', 'elsewhere/x.reader.py'),
                                ('site_tables/../elsewhere/x.zip', 'site_tables/../elsewhere/x.reader.py'),
                                (os.path.join(d, 'elsewhere', 'x.zip'), os.path.join(d, 'elsewhere', 'x.reader.py')),
                                ('site_tables/.hidden.zip', kept['reader'])):
        ST._CACHE.clear()
        table, problems = ST.load_kept({**t.record(), 'kept': {'zip': zip_rel, 'reader': reader_rel}}, d)
        check(table is None and any('kept beside it' in p for p in problems), f"{zip_rel}: {problems}")


def test_oversized_zips_and_members_are_refused():
    """N16: a file larger than a release, and a listed release whose table member is
    larger than a site table, are refused without being read whole."""
    path, clone, home = stand_in_platform('st_big_')
    big = os.path.join(tmpdir('st_bigzip_'), 'TCRMP_site_metadata_v9.9.9.zip')
    with open(big, 'wb') as fh:
        fh.truncate(ST.MAX_ZIP_BYTES + 1)
    refused(lambda: ST.load(big, path), ['bytes', 'larger than a release'])
    bomb = os.path.join(tmpdir('st_bomb_'), 'TCRMP_site_metadata_v0.9.9.zip')
    with zipfile.ZipFile(PINNED) as src, zipfile.ZipFile(bomb, 'w', compression=zipfile.ZIP_DEFLATED) as dst:
        for n in src.namelist():
            dst.writestr(n, b'0' * (ST.MAX_ZIP_MEMBER_BYTES + 1) if n.endswith('/sites.csv') else src.read(n))
    add_release_row(clone, bomb, '0.9.9')
    git(clone, 'commit', '--quiet', '-am', 'stand-in: an oversized release')
    git(clone, 'tag', 'v0.9.9', 'v0.1.1')
    refused(lambda: ST.load(bomb, path), ['sites.csv', 'more than a site table holds'])


def test_keep_and_load_kept():
    """G2 (b) and N13: the kept copies are read only, reused when equal, refused when a
    different file holds the name; a changed copy is named before its code runs."""
    t = ST.load(PINNED, settings())
    d = tmpdir('st_keep_')
    kept, made = ST.keep(t, d)
    zp, rp = os.path.join(d, kept['zip']), os.path.join(d, kept['reader'])
    check(sha(zp) == t.sha256 and sha(rp) == t.reader_sha256 and sorted(made) == sorted([zp, rp]),
          f"both copies written: {kept} {made}")
    check(not os.stat(zp).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH), "the kept zip is read only")
    again, made2 = ST.keep(t, d)
    check(again == kept and made2 == [], "equal copies are reused")
    rec = {**t.record(), 'kept': kept}
    table, problems = ST.load_kept(rec, d)
    check(problems == [] and table.resolve('MSR') == 'MRS', f"the kept copies read: {problems}")
    marker = os.path.join(tmpdir('st_kmarker_'), 'ran')
    os.chmod(rp, 0o644)
    with open(rp, 'a') as fh:
        fh.write(f"\nopen({marker!r}, 'w').write('ran')\n")
    ST._CACHE.clear()
    table, problems = ST.load_kept(rec, d)
    check(table is None and any('reader' in p and 'kept' in p for p in problems) and not os.path.exists(marker),
          f"a changed kept reader is named and never runs: {problems}")
    refused(lambda: ST.keep(t, d), [rp, 'other bytes'])
    os.chmod(zp, 0o644)
    with open(zp, 'ab') as fh:
        fh.write(b'\0')
    table, problems = ST.load_kept(rec, d)
    check(table is None and any('0.1.0' in p and 'kept' in p for p in problems), f"a changed kept zip: {problems}")
    os.unlink(zp)
    table, problems = ST.load_kept(rec, d)
    check(table is None and any('missing' in p for p in problems), f"a missing kept zip: {problems}")


def _held_by_other_bytes(folder, rel, text):
    """A file under folder at rel (a kept name) that holds other bytes; returns its path."""
    path = os.path.join(folder, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write(text)
    return path


def test_a_refused_keep_takes_back_what_it_wrote():
    """G3: when one kept name is held by other bytes, keep refuses, leaves that file as it is
    and takes back the copy it had just written; a copy an earlier freeze kept stays."""
    t = ST.load(PINNED, settings())
    names = ST.kept_names(t)
    d = tmpdir('st_g3_reader_')
    other = _held_by_other_bytes(d, names['reader'], '# another reader\n')
    msg = refused(lambda: ST.keep(t, d), [other, 'other bytes', 'reader', '0.1.0', 'left as it is'])
    check('the the' not in msg, f"no doubled word: {msg}")
    check(os.listdir(os.path.join(d, ST.KEPT_FOLDER)) == [os.path.basename(other)],
          f"the zip this call wrote was taken back: {os.listdir(os.path.join(d, ST.KEPT_FOLDER))}")
    with open(other) as fh:
        check(fh.read() == '# another reader\n', "the file of other bytes is left as it is")
    d2 = tmpdir('st_g3_zip_')
    other_zip = _held_by_other_bytes(d2, names['zip'], 'not the release')
    msg = refused(lambda: ST.keep(t, d2), [other_zip, 'other bytes', 'zip', '0.1.0'])
    check('the the' not in msg, f"no doubled word: {msg}")
    check(os.listdir(os.path.join(d2, ST.KEPT_FOLDER)) == [os.path.basename(other_zip)],
          f"no reader was written beside the other zip: {os.listdir(os.path.join(d2, ST.KEPT_FOLDER))}")
    d3 = tmpdir('st_g3_reused_')
    ST.keep(t, d3)
    zp, rp = os.path.join(d3, names['zip']), os.path.join(d3, names['reader'])
    os.chmod(rp, 0o644)
    os.unlink(rp)
    _held_by_other_bytes(d3, names['reader'], '# another reader\n')
    refused(lambda: ST.keep(t, d3), ['other bytes', 'reader'])
    check(os.path.isfile(zp) and sha(zp) == t.sha256, "a copy an earlier freeze kept is not taken back")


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


def test_bad_releases_are_refused_in_one_sentence():
    gone = os.path.join(tmpdir('st_gone_'), 'TCRMP_site_metadata_v9.9.9.zip')
    refused(lambda: ST.load(gone, settings()), ['missing', gone])
    junk = os.path.join(tmpdir('st_junk_'), 'junk.zip')
    with open(junk, 'wb') as fh:
        fh.write(b'not a zip at all')
    refused(lambda: ST.load(junk, settings()), ['not a release'])
    no_clone = os.path.join(tmpdir('st_noclone_'), 'platform')
    refused(lambda: ST.load(PINNED, settings(root=no_clone)), ['RELEASES.csv', 'missing'])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            run(fn)
    for t in _TMP:
        for r, dirs, files in os.walk(t):
            for n in dirs + files:
                p = os.path.join(r, n)
                if not os.path.islink(p):
                    os.chmod(p, 0o755 if os.path.isdir(p) else 0o644)
        shutil.rmtree(t, ignore_errors=True)
    left = [t for t in _TMP if os.path.exists(t)]
    print("fixtures removed" if not left else f"fixtures NOT removed: {left}")
    ok = sum(1 for _, p, _ in _R if p)
    for n, p, det in _R:
        if not p:
            print(f"\n--- {n}\n{det}")
    print(f"{ok}/{len(_R)} passed")
    sys.exit(0 if ok == len(_R) and not left else 1)
