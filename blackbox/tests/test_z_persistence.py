"""HTTP and independent file-level oracles for legacy and current VEGA projects."""
import json
from pathlib import Path

import pytest
from conftest import open_ok, close_project, mint_project


@pytest.fixture
def project(new_project, client):
    """An opened legacy project saved with MC: (project.json path, revision, HTTP client)."""
    root = Path(new_project)
    path = root / 'project.json'
    state = json.loads(path.read_text())
    state['steps']['3'].update(dir='/relocated/old', config={'target_species': 'MC'})
    del state['steps']['8']
    path.write_text(json.dumps(state))
    saved = open_ok(client, new_project)['state']
    assert saved['steps']['3']['dir'] == str(root / 'step3_chooseImages')
    assert saved['steps']['8']['dir'] == str(root / 'step8_inference')
    yield path, saved['config_revision'], client.get_httpx_client()
    close_project(client)


@pytest.mark.smoke
@pytest.mark.parametrize('record', ['{', '{"f":{"reviewed":true}}', '{"f":{"exported":true}}',
                                    '{"f":{"masks":[{"status":"accepted"}]}}'])
def test_locked_roster_unchanged(project, record):
    """Any annotation record locks Steps 1 to 3: every save is refused, nothing written."""
    path, rev, http = project
    store = path.parent / 'step4test_combinedAnnotate/segmentations/segmentations.json'
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(record)
    before = path.read_bytes()
    for step in (1, 2, 3):
        res = http.put(f'/api/project/config/{step}', json={'_revision':rev, 'target_species':'PA'})
        assert res.status_code == 409, res.text
    assert path.read_bytes() == before and store.read_text() == record
    assert http.get('/api/project/state').json()['state']['steps']['3']['config']['target_species'] == 'MC'


@pytest.mark.integration
def test_multi_label_round_trip_and_stale_page(project, client, projects_dir):
    """Four labels save and reopen; a stale page or another project's revision is refused."""
    path, rev, http = project
    data = {'_revision': rev, 'target_species':'AL, PA, SS, MC'}
    res = http.put('/api/project/config/3', json=data)
    assert res.status_code == 200, res.text
    stale = http.put('/api/project/config/3', json=dict(data, target_species='AL'))
    assert stale.status_code == 409
    reopened = open_ok(client, str(path.parent))['state']
    assert reopened['steps']['3']['config']['target_species'] == data['target_species']
    other = mint_project(projects_dir, 'other')
    open_ok(client, other)
    assert http.put('/api/project/config/3', json=dict(data, _revision=reopened['config_revision'])).status_code == 409
    assert json.loads(path.read_text())['steps']['3']['config']['target_species'] == data['target_species']


@pytest.mark.integration
@pytest.mark.parametrize('step,data', [(3,{'target_species':'PA,pa'}),(3,{'target_species':' '}),
    (3,{'target_species':'REVIEW'}),(6,{'include_classes':[]}),(6,{'include_classes':[1,1]})])
def test_refuse_empty_or_ambiguous_selection(project, step, data):
    """Empty, duplicate or REVIEW selections get 400 and the file is untouched."""
    path, rev, http = project
    before = path.read_bytes()
    assert http.put(f'/api/project/config/{step}', json=dict(data,_revision=rev)).status_code == 400
    assert path.read_bytes() == before


@pytest.mark.integration
@pytest.mark.parametrize('labels', ['PA', 'MC, PA', 'mc'])
def test_label_set_fixed_once_class_ids_exist(project, labels):
    """Once the export's class map gives MC an id, any other code list is refused unwritten."""
    path, rev, http = project
    export = path.parent / 'step4test_combinedAnnotate'
    export.mkdir(parents=True, exist_ok=True)
    (export / 'class_map.json').write_text('{"MC": 0}')
    before = path.read_bytes()
    res = http.put('/api/project/config/3', json={'_revision': rev, 'target_species': labels})
    assert res.status_code == 409, res.text
    assert 'MC = 0' in res.json()['error']
    assert path.read_bytes() == before and (export / 'class_map.json').read_text() == '{"MC": 0}'
    assert http.get('/api/project/state').json()['state']['steps']['3']['config']['target_species'] == 'MC'


@pytest.mark.integration
def test_oversized_settings_refused_unread(project):
    """A settings body over the size limit gets 413 and the file is untouched."""
    path, rev, http = project
    before = path.read_bytes()
    res = http.put('/api/project/config/4', json={'_revision': rev, 'notes': 'x' * (2 * 1024 * 1024)})
    assert res.status_code == 413, res.text
    assert path.read_bytes() == before
