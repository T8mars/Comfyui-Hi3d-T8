"""Topology, reporting and Windows regressions for issue #1."""
from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from test_asset_pipeline import _fake_stages, _pipeline_request
from hi3d_native.runtime import check_refined_topology
from hi3d_workbench import common, geometry, pipeline_worker, worker


@pytest.mark.parametrize('faces,components,edges,reject', [
    (1_000_000, 88_320, 109_906, True),   # Issue #1, seed 0
    (999_999, 87_688, 108_526, True),     # Issue #1, seed 1
    (1_000_000, 1, 0, False),
    (1_000_000, 34, 42, False),
    (2_000_000, 73, 83, False),
    (1_000_000, 90_000, 0, False),        # Separate parts alone are insufficient
    (1_000_000, 1, 120_000, False),
    (5_000, 4_095, 4_095, False),
    (1_000_000, 40_000, 40_000, True),
])
def test_fragmentation_requires_both_abnormal_rates_and_absolute_counts(faces, components, edges, reject):
    assert geometry.severely_fragmented(dict(faces=faces, components=components, nonmanifold_edges=edges)) is reject


@pytest.fixture
def shattered():
    # Triplicate every face: each edge occurs six times, so the face adjacency
    # through manifold edges is empty. Use real topology, no mocked counters.
    sphere = trimesh.creation.icosphere(subdivisions=4)
    return trimesh.Trimesh(sphere.vertices, np.repeat(sphere.faces, 3, axis=0), process=False)


def test_native_node_blocks_shattered_mesh_without_changing_resolution(shattered):
    assert check_refined_topology(trimesh.creation.box()) == 0
    with pytest.raises(RuntimeError, match='严重碎裂.*512'):
        check_refined_topology(shattered)


@pytest.mark.parametrize('resolution', [512, 1024, 1536])
def test_acceptable_mesh_preserves_native_output_and_skips_reprocessing(resolution):
    mesh = trimesh.creation.box()
    output = SimpleNamespace(mesh=mesh, resolution=resolution)
    selected, actual, info, fallback = worker.select_refinement(None, output, None)
    assert selected is mesh and actual == resolution and info['watertight'] and fallback is None


@pytest.mark.parametrize('resolution', [1024, 1536])
def test_recovery_uses_first_extraction_and_official_face_budget(monkeypatch, shattered, resolution):
    original = trimesh.creation.icosphere(subdivisions=1)
    recovered = trimesh.creation.box()
    def postprocess(mesh, *, target_face_count):
        assert mesh is original and target_face_count == 1_000_000
        return recovered
    monkeypatch.setitem(sys.modules, 'sparc3d.pipelines.sparc3d_pipeline',
                        SimpleNamespace(TARGET_FACE_COUNTS=(1_000_000, 1_000_000, 2_000_000)))
    pipe = SimpleNamespace(_postprocess_mesh=postprocess)
    output = SimpleNamespace(mesh=shattered, resolution=resolution)
    selected, actual, info, fallback = worker.select_refinement(pipe, output, original)
    assert selected is recovered and actual == 512 and info['components'] == 1
    assert fallback['rejected_resolution'] == resolution
    assert fallback['rejected_geometry']['components'] == len(shattered.faces)
    assert '512' in fallback['message']
    with pytest.raises(RuntimeError, match='停止导出'):
        worker.select_refinement(pipe, SimpleNamespace(mesh=shattered, resolution=512), None)
    pipe._postprocess_mesh = lambda *a, **kw: shattered
    with pytest.raises(RuntimeError, match='512.*停止导出'):
        worker.select_refinement(pipe, output, original)


def test_recovered_resolution_survives_texturing_and_final_report(tmp_path, monkeypatch):
    calls = _fake_stages(monkeypatch)
    child = pipeline_worker.run_child
    fallback = {'reason': 'severe_fragmentation', 'message': '1024 → 512'}
    def recovered(command, request, directory, stage):
        child(command, request, directory, stage)
        if stage == 'refine':
            common.atomic_json(directory/'report.json', {
                'status':'succeeded', 'requested_resolution':1024, 'actual_resolution':512,
                'refinement_fallback':fallback, 'geometry':geometry.inspect_mesh(trimesh.creation.box())})
    monkeypatch.setattr(pipeline_worker, 'run_child', recovered)
    pipeline_worker.run(_pipeline_request(tmp_path, refine_geometry=True, resolution=1024))
    report = common.read_json(tmp_path/'report.json')
    assert calls[-1][1]['mesh_path'] == str(tmp_path/'refined.glb')
    assert report['texture_generated'] and report['actual_resolution'] == 512
    assert report['requested_resolution'] == 1024 and report['refinement_fallback'] == fallback


def test_old_shattered_file_cannot_reach_texture_worker(tmp_path, monkeypatch, shattered):
    calls = _fake_stages(monkeypatch)
    shattered.export(tmp_path/'coarse.glb')
    with pytest.raises(ValueError, match='贴图前停止'):
        pipeline_worker.run(_pipeline_request(tmp_path, mode='texture'))
    assert calls == []


def test_legacy_success_report_cannot_publish_shattered_refinement(tmp_path, monkeypatch, shattered):
    def child(command, request, directory, stage):
        assert stage == 'refine'
        shattered.export(directory/'refined.glb')
        common.atomic_json(directory/'report.json', {'status':'succeeded'})
    monkeypatch.setattr(pipeline_worker, 'run_child', child)
    trimesh.creation.box().export(tmp_path/'coarse.glb')
    with pytest.raises(RuntimeError, match='严重碎裂'):
        pipeline_worker.run(_pipeline_request(tmp_path, mode='refine', resolution=1024))
    assert not (tmp_path/'refined.glb').exists() and not (tmp_path/'report.json').exists()


@pytest.mark.parametrize('shell', ['powershell.exe', 'pwsh.exe'])
def test_setup_checks_python_version_without_embedded_quotes(tmp_path, shell):
    executable = shutil.which(shell)
    if not executable:
        pytest.skip(f'{shell} unavailable')
    body = (Path(__file__).parents[1]/'scripts/Setup.ps1').read_text(encoding='utf-8-sig')
    probe = tmp_path / 'setup probe.ps1'
    # Stop before any install. Test this interpreter as both accepted and rejected.
    prefix, sep, _ = body.partition('if (-not (Test-Path')
    assert sep and 'sys.version_info[:2] != (3, 10)' in prefix
    for expected, ok in [(sys.version_info[:2], True), ((0, 0), False)]:
        probe.write_text(prefix.replace('(3, 10)', str(expected)), encoding='utf-8-sig')
        proc = subprocess.run([executable, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                               '-File', str(probe), '-Python', sys.executable], capture_output=True, timeout=30)
        assert b'SyntaxError' not in proc.stderr
        assert (proc.returncode == 0) == ok, proc.stderr
