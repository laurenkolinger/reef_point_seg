#!/usr/bin/env python3
"""Headless verification of the `table` route in TCRMPclip_placePoints.

Run with the unified env python:
    env/bin/python scripts/TCRMPclip_placePoints/tests/test_table_route.py

A table frame takes its points from step 3's selected_points.csv and its photo
from the row's source_image, never from cpc_all, the letter reader or a lookup
of the photo by name. No GPU: the only ocr_needed frame in the mixed case has
no _pts image, so it never reaches detection.

Covers: routed frame end to end through /api/configure and /api/export_all,
a decoy photo with the frame's name, missing photo, missing / malformed points
file, frame without rows, a skipped non-numeric row, size mismatch, lores
scaling, re-configure (already_processed), a mixed table + cpc + ocr_needed
selection, and hostile text in the points file.
"""
# Keep this suite off the live mask registry, expert library and clip index
# when it is run alone: scripts/tests/_isolation.py sets the isolating
# variables to temp dirs and blocks any write to the live stores.
import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import os
import sys
import csv
import json
import shutil
import tempfile
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
PP_SRC = os.path.normpath(os.path.join(HERE, '..', 'src'))

passed = 0
failed = 0


def ok(cond, msg):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print('  FAIL:', msg)


try:
    from PIL import Image as PILImage
except Exception as e:  # noqa: BLE001
    print('  FAIL: Pillow unavailable for fixture:', repr(e))
    print('test_table_route: 0 passed, 1 failed')
    sys.exit(1)

TARGET = 'DUMMY'
BASE = 'TCRMP20201022_clip_SCP_T101'
BASE2 = 'TCRMP20201022_clip_SCP_T102'
POINT_COLUMNS = ['basename', 'year', 'letter', 'x', 'y', 'photo_w', 'photo_h',
                 'species_code', 'code_as_typed', 'species_name', 'category',
                 'survey', 'workbook_frame', 'numbering', 'table_source']
FRAME_COLUMNS = ['basename', 'date', 'year', 'site', 'transect', 'frame',
                 'species_present', 'route', 'coords_source', 'source_image',
                 'pts_image', 'image_found', 'point_source', 'point_source_path']

tmp = tempfile.mkdtemp(prefix='pp_table_')


def mkphoto(path, size=(640, 480), color=(10, 20, 30)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PILImage.new('RGB', size, color).save(path, 'JPEG')
    return path


def point_row(base, letter, x, y, w=640, h=480, code=TARGET, name='Dummy species',
              cat='coral'):
    return {'basename': base, 'year': 2020, 'letter': letter, 'x': x, 'y': y,
            'photo_w': w, 'photo_h': h, 'species_code': code,
            'code_as_typed': code, 'species_name': name, 'category': cat,
            'survey': 'S', 'workbook_frame': 1, 'numbering': 'same',
            'table_source': 'test'}


def write_points(path, rows, columns=POINT_COLUMNS):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    return path


def table_frame(base, source_image, points_path, route='table', year=2020,
                transect=1, frame=1):
    return {'basename': base, 'date': '2020-10-22', 'year': year, 'site': 'SCP',
            'transect': transect, 'frame': frame, 'species_present': TARGET,
            'route': route, 'coords_source': 'positions.csv',
            'source_image': source_image, 'pts_image': '', 'image_found': True,
            'point_source': route, 'point_source_path': points_path}


def write_frames(path, frames):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FRAME_COLUMNS, extrasaction='ignore')
        w.writeheader()
        for fr in frames:
            w.writerow(fr)
    return path


clip_dir = os.path.join(tmp, 'TCRMP_clip')
cpc_dir = os.path.join(tmp, 'cpc_all')
os.makedirs(clip_dir, exist_ok=True)

# Env BEFORE importing app.py.
os.environ['TCRMP_SELECTED_FRAMES'] = os.path.join(tmp, 'unused.csv')
os.environ['TCRMP_EXPORT_DIR'] = os.path.join(tmp, 'export_default')
os.environ['TCRMP_CPC_DIR'] = cpc_dir
os.environ['TCRMP_CLIP_DIR'] = clip_dir
os.environ['TCRMP_TARGET_SPECIES'] = TARGET
os.environ['TCRMP_REMAP_LOG'] = os.path.join(tmp, '_no_remap.json')
os.environ.pop('TCRMP_LORES_MODE', None)

counter = [0]


def run_case(frames, lores=False):
    """Configure (and optionally export_all) a fresh export dir for `frames`.

    Returns (configure_response, export_dir, report_by_basename, export_response).
    """
    counter[0] += 1
    case = os.path.join(tmp, f'case{counter[0]}')
    os.makedirs(case, exist_ok=True)
    sel = write_frames(os.path.join(case, 'selected_frames.csv'), frames)
    export_dir = os.path.join(case, 'export')
    r = client.post('/api/configure', json={
        'selected_frames': sel, 'export_dir': export_dir, 'species_filter': [],
        'review_batch_size': 999999, 'reference_mode': False, 'shuffle': False,
        'clip_dir': clip_dir})
    ok(r.status_code == 200, f'configure status {r.status_code}: {r.get_data(as_text=True)[:200]}')
    resp = r.get_json() or {}
    rep_path = os.path.join(export_dir, 'routing_report.json')
    report = {}
    if os.path.exists(rep_path):
        with open(rep_path) as f:
            report = {e['basename']: e for e in json.load(f)}
    return resp, export_dir, report, sel


def export_all():
    r = client.post('/api/export_all', json={})
    ok(r.status_code == 200, f'export_all status {r.status_code}: {r.get_data(as_text=True)[:200]}')
    return r.get_json() or {}


def read_bytes(p):
    with open(p, 'rb') as f:
        return f.read()


prev = os.getcwd()
try:
    os.chdir(PP_SRC)
    sys.path.insert(0, PP_SRC)
    spec = importlib.util.spec_from_file_location(
        'placepoints_app_table', os.path.join(PP_SRC, 'app.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    client = mod.app.test_client()

    photos = os.path.join(tmp, 'photos')

    # ── 1) Routed table frame + decoy with the frame's canonical name ──
    src = mkphoto(os.path.join(photos, 'real_photo_name.jpg'), color=(200, 10, 10))
    decoy = mkphoto(os.path.join(clip_dir, 'TCRMP2020_clip', 'SCP', BASE + '.jpeg'),
                    color=(10, 200, 10))
    pts_path = write_points(os.path.join(tmp, 'sel1', 'selected_points.csv'), [
        point_row(BASE, 'A', 100.5, 120.25),
        point_row(BASE, 'B', 300, 220, code='OTH', name='Other', cat='algae'),
    ])
    resp, export_dir, report, _ = run_case([table_frame(BASE, src, pts_path)])
    ok(resp.get('table_loaded') == 1, f"table_loaded={resp.get('table_loaded')} (expected 1)")
    ok(resp.get('table_missing') == 0 and resp.get('size_mismatch') == 0,
       f"table_missing/size_mismatch {resp.get('table_missing')}/{resp.get('size_mismatch')}")
    ok(resp.get('cpc_loaded') == 0 and resp.get('ocr_remaining') == 0, 'no cpc or ocr counts')
    ok(resp.get('reconciled') is True, f"reconciled={resp.get('reconciled')}")
    ok(resp.get('dropped') == [], f"dropped={resp.get('dropped')}")
    ok(report.get(BASE, {}).get('outcome') == 'routed', f"outcome {report.get(BASE)}")
    ok(report.get(BASE, {}).get('resolved_path') == src, 'report resolved_path is source_image')
    ex = export_all()
    ok(ex.get('exported_frames') == 1, f"exported_frames={ex.get('exported_frames')}")
    raw = os.path.join(export_dir, '2020', 'raw', BASE + '.jpeg')
    ok(os.path.isfile(raw), f'raw copy missing: {raw}')
    if os.path.isfile(raw):
        ok(read_bytes(raw) == read_bytes(src), 'raw copy is byte-identical to source_image')
        ok(read_bytes(raw) != read_bytes(decoy), 'raw copy is not the decoy photo')
    sam_path = os.path.join(export_dir, '2020', 'ids', 'sam_click_prompts.json')
    sam = json.load(open(sam_path)) if os.path.exists(sam_path) else {}
    entry = sam.get(BASE + '.jpeg', {})
    got = [(p['label'], p['species'], p['name'], p['category'], p['x'], p['y'])
           for p in entry.get('points', [])]
    ok(got == [('A', TARGET, 'Dummy species', 'coral', 100.5, 120.25),
               ('B', 'OTH', 'Other', 'algae', 300.0, 220.0)],
       f'sam prompts differ from table points: {got}')
    csv_path = os.path.join(export_dir, '2020', 'ids', 'point_coords.csv')
    rows = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    ok(len(rows) == 2 and {r['source'] for r in rows} == {'table'},
       f'point_coords sources: {[r.get("source") for r in rows]}')

    # ── 2) Re-configure on the same export dir -> already_processed ──
    sel_again = os.path.join(os.path.dirname(export_dir), 'selected_frames.csv')
    r = client.post('/api/configure', json={
        'selected_frames': sel_again, 'export_dir': export_dir, 'species_filter': [],
        'review_batch_size': 999999, 'clip_dir': clip_dir})
    resp2 = r.get_json() or {}
    ok(resp2.get('already_processed') == 1 and resp2.get('table_loaded') == 0,
       f"re-configure already_processed={resp2.get('already_processed')} "
       f"table_loaded={resp2.get('table_loaded')}")
    ok(resp2.get('reconciled') is True, 're-configure reconciles')

    # ── 3) source_image missing, same-name photo exists in the clip tree ──
    resp, _, report, _ = run_case([table_frame(BASE, os.path.join(photos, 'gone.jpg'), pts_path)])
    ok(report.get(BASE, {}).get('outcome') == 'image_missing',
       f"missing source_image outcome={report.get(BASE, {}).get('outcome')}")
    ok(resp.get('image_missing') == 1 and resp.get('table_loaded') == 0,
       f"counts image_missing={resp.get('image_missing')} table_loaded={resp.get('table_loaded')}")
    ok(resp.get('reconciled') is True, 'image_missing case reconciles')
    resp, _, report, _ = run_case([table_frame(BASE, '', pts_path)])
    ok(report.get(BASE, {}).get('outcome') == 'image_missing', 'empty source_image -> image_missing')

    # ── 4) points file missing / malformed / no rows / skipped row ──
    resp, _, report, _ = run_case([table_frame(BASE, src, os.path.join(tmp, 'nope', 'selected_points.csv'))])
    e = report.get(BASE, {})
    ok(e.get('outcome') == 'table_missing' and 'nope' in e.get('note', ''),
       f'missing points file: {e}')
    ok(resp.get('table_missing') == 1 and resp.get('reconciled') is True, 'table_missing counted')

    no_col = write_points(os.path.join(tmp, 'sel_nocol', 'selected_points.csv'),
                          [point_row(BASE, 'A', 1, 2)],
                          columns=[c for c in POINT_COLUMNS if c != 'photo_w'])
    resp, _, report, _ = run_case([table_frame(BASE, src, no_col)])
    e = report.get(BASE, {})
    ok(e.get('outcome') == 'table_missing' and 'photo_w' in e.get('note', ''),
       f'missing column: {e}')

    binary = os.path.join(tmp, 'sel_bin', 'selected_points.csv')
    os.makedirs(os.path.dirname(binary), exist_ok=True)
    with open(binary, 'wb') as f:
        f.write(b'\xff\xfe\x00\x80\x81binary\x00junk')
    resp, _, report, _ = run_case([table_frame(BASE, src, binary)])
    ok(report.get(BASE, {}).get('outcome') == 'table_missing', 'binary points file -> table_missing')

    empty = os.path.join(tmp, 'sel_empty', 'selected_points.csv')
    os.makedirs(os.path.dirname(empty), exist_ok=True)
    open(empty, 'w').close()
    resp, _, report, _ = run_case([table_frame(BASE, src, empty)])
    ok(report.get(BASE, {}).get('outcome') == 'table_missing', 'empty points file -> table_missing')

    other = write_points(os.path.join(tmp, 'sel_other', 'selected_points.csv'),
                         [point_row(BASE2, 'A', 1, 2)])
    resp, _, report, _ = run_case([table_frame(BASE, src, other)])
    e = report.get(BASE, {})
    ok(e.get('outcome') == 'table_missing' and BASE in e.get('note', ''),
       f'frame with no rows: {e}')

    bad_x = write_points(os.path.join(tmp, 'sel_badx', 'selected_points.csv'), [
        point_row(BASE, 'A', 'abc', 5), point_row(BASE, 'B', 40, 50),
        point_row(BASE, 'C', 'nan', 5), point_row(BASE, 'D', 'inf', 5)])
    resp, export_dir, report, _ = run_case([table_frame(BASE, src, bad_x)])
    e = report.get(BASE, {})
    ok(e.get('outcome') == 'routed' and '3 row(s) skipped' in e.get('note', ''),
       f'skipped rows note: {e}')
    ex = export_all()
    sam = json.load(open(os.path.join(export_dir, '2020', 'ids', 'sam_click_prompts.json')))
    ok([p['label'] for p in sam[BASE + '.jpeg']['points']] == ['B'], 'only the numeric row survives')

    only_bad = write_points(os.path.join(tmp, 'sel_onlybad', 'selected_points.csv'),
                            [point_row(BASE, 'A', 'abc', 5)])
    resp, _, report, _ = run_case([table_frame(BASE, src, only_bad)])
    e = report.get(BASE, {})
    ok(e.get('outcome') == 'table_missing' and '1 row(s) skipped' in e.get('note', ''),
       f'all rows skipped: {e}')

    # ── 5) size mismatch ──
    wrong = write_points(os.path.join(tmp, 'sel_size', 'selected_points.csv'),
                         [point_row(BASE, 'A', 1, 2, w=1920, h=1080)])
    resp, _, report, _ = run_case([table_frame(BASE, src, wrong)])
    e = report.get(BASE, {})
    ok(e.get('outcome') == 'size_mismatch' and '640x480' in e.get('note', '')
       and '1920x1080' in e.get('note', ''), f'size mismatch note: {e}')
    ok(resp.get('size_mismatch') == 1 and resp.get('reconciled') is True, 'size_mismatch counted')

    # ── 6) lores twin scales the points ──
    big = mkphoto(os.path.join(clip_dir, 'TCRMP2020_clip', 'SCP', 'big_photo.jpg'),
                  size=(3840, 2160), color=(5, 5, 5))
    twin = mkphoto(os.path.join(tmp, 'TCRMP_clip_lores', 'TCRMP2020_clip', 'SCP',
                                'big_photo_lores.jpg'), size=(1920, 1080), color=(6, 6, 6))
    big_pts = write_points(os.path.join(tmp, 'sel_lores', 'selected_points.csv'),
                           [point_row(BASE, 'A', 1000, 600, w=3840, h=2160)])
    resp, export_dir, report, _ = run_case([table_frame(BASE, big, big_pts)])
    ok(resp.get('table_loaded') == 1, 'lores frame routes')
    os.environ['TCRMP_LORES_MODE'] = '1'
    try:
        export_all()
    finally:
        os.environ.pop('TCRMP_LORES_MODE', None)
    sam = json.load(open(os.path.join(export_dir, '2020', 'ids', 'sam_click_prompts.json')))
    p0 = sam[BASE + '.jpeg']['points'][0]
    ok((p0['x'], p0['y']) == (500, 300), f'lores scaled point {p0["x"]},{p0["y"]} (expected 500,300)')
    ok(read_bytes(os.path.join(export_dir, '2020', 'raw', BASE + '.jpeg')) == read_bytes(twin),
       'lores delivery copies the twin')

    # ── 7) mixed selection: table + cpc + ocr_needed with no _pts image ──
    cpc_base = 'TCRMP20140926_clip_BWR_T101'
    ids_dir = os.path.join(cpc_dir, '2014', 'ids')
    os.makedirs(ids_dir, exist_ok=True)
    with open(os.path.join(ids_dir, 'point_coords.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['raw_image', 'label', 'species_code',
                                          'species_name', 'category', 'x', 'y', 'source'])
        w.writeheader()
        w.writerow({'raw_image': cpc_base + '.jpeg', 'label': 'A', 'species_code': TARGET,
                    'species_name': 'Dummy species', 'category': 'coral',
                    'x': 100.0, 'y': 120.0, 'source': 'cpc'})
    mkphoto(os.path.join(clip_dir, 'TCRMP2014_clip', cpc_base + '.jpeg'))
    ocr_base = 'TCRMP20211022_clip_SCP_T103'
    cpc_row = table_frame(cpc_base, '', '', route='cpc', year=2014)
    cpc_row.update({'date': '2014-09-26', 'site': 'BWR', 'point_source': '', 'point_source_path': ''})
    ocr_row = table_frame(ocr_base, '', '', route='ocr_needed', year=2021, transect=1, frame=3)
    ocr_row.update({'date': '2021-10-22', 'point_source': '', 'point_source_path': ''})
    calls = []
    real_detect = mod.detect_annotations
    mod.detect_annotations = lambda *a, **k: calls.append(a) or {}
    try:
        resp, export_dir, report, _ = run_case([
            table_frame(BASE, src, pts_path), cpc_row, ocr_row])
    finally:
        mod.detect_annotations = real_detect
    ok(resp.get('table_loaded') == 1 and resp.get('cpc_loaded') == 1,
       f"mixed table/cpc counts {resp.get('table_loaded')}/{resp.get('cpc_loaded')}")
    ok(resp.get('image_missing') == 1 and resp.get('ocr_remaining') == 0, 'ocr frame image_missing, queue empty')
    ok(resp.get('reconciled') is True, 'mixed selection reconciles')
    ok(calls == [], 'letter reader never called')
    ok(report.get(BASE, {}).get('outcome') == 'routed'
       and report.get(cpc_base, {}).get('outcome') == 'routed'
       and report.get(ocr_base, {}).get('outcome') == 'image_missing',
       f"mixed outcomes {[(k, v['outcome']) for k, v in report.items()]}")
    ex = export_all()
    ok((ex.get('years') or []) == [2014, 2020], f"mixed export years {ex.get('years')}")
    csv14 = os.path.join(export_dir, '2014', 'ids', 'point_coords.csv')
    ok(os.path.exists(csv14) and list(csv.DictReader(open(csv14)))[0]['source'] == 'cpc',
       'cpc frame keeps source cpc')

    # ── 8) hostile text survives unchanged ──
    hostile_name = 'He said "hi", <b>x</b> & \'y\'; DROP TABLE'
    hostile_label = 'A,"B'
    host = write_points(os.path.join(tmp, 'sel_host', 'selected_points.csv'), [
        point_row(BASE, hostile_label, 10, 20, name=hostile_name, cat='<script>1</script>')])
    resp, export_dir, report, _ = run_case([table_frame(BASE, src, host)])
    export_all()
    sam = json.load(open(os.path.join(export_dir, '2020', 'ids', 'sam_click_prompts.json')))
    p0 = sam[BASE + '.jpeg']['points'][0]
    ok(p0['name'] == hostile_name and p0['category'] == '<script>1</script>'
       and p0['label'] == hostile_label, f'hostile text altered: {p0}')

    # ── 8b) a size too large for a number is table_missing, never a 500 ──
    huge = write_points(os.path.join(tmp, 'sel_huge', 'selected_points.csv'), [
        point_row(BASE, 'A', 10, 20, w='inf'), point_row(BASE, 'B', 10, 20, h='1e400')])
    resp, _, report, _ = run_case([table_frame(BASE, src, huge)])
    e = report.get(BASE, {})
    ok(e.get('outcome') == 'table_missing' and '2 row(s) skipped' in e.get('note', ''),
       f'infinite photo size: {e}')

    # ── 8c) step 4 never applies the species remap to table points ──
    saved_remap = dict(mod.SPECIES_REMAP)
    mod.SPECIES_REMAP.clear()
    mod.SPECIES_REMAP.update({'MA': 'OA', TARGET: 'REMAPPED'})
    try:
        coded = write_points(os.path.join(tmp, 'sel_remap', 'selected_points.csv'), [
            point_row(BASE, 'A', 10, 20, code='MA'), point_row(BASE, 'B', 30, 40)])
        resp, export_dir, report, _ = run_case([table_frame(BASE, src, coded)])
        export_all()
        sam = json.load(open(os.path.join(export_dir, '2020', 'ids', 'sam_click_prompts.json')))
        codes = sorted(pt['species'] for pt in sam[BASE + '.jpeg']['points'])
        ok(codes == sorted(['MA', TARGET]), f'table codes must stay as step 3 wrote them: {codes}')
    finally:
        mod.SPECIES_REMAP.clear()
        mod.SPECIES_REMAP.update(saved_remap)

    # ── 9) scanner key ──
    sys.path.insert(0, PP_SRC)
    from scanner import pts_to_raw_name
    ok(pts_to_raw_name(BASE + '_table.json') == BASE + '.jpeg', 'scanner maps _table.json')
    ok(pts_to_raw_name(BASE + '_cpc.json') == BASE + '.jpeg', 'scanner still maps _cpc.json')
    ok(pts_to_raw_name(BASE + '_pts.jpg') == BASE + '.jpeg', 'scanner still maps _pts.jpg')

except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    failed += 1
    print('  FAIL: table route flow:', repr(e))
finally:
    os.chdir(prev)
    shutil.rmtree(tmp, ignore_errors=True)

print(f'test_table_route: {passed} passed, {failed} failed')
sys.exit(1 if failed else 0)
