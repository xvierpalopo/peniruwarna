#!/usr/bin/env python3
"""Live After Effects 2025 verification for peniruwarna v3 (3 real scenarios, temp comps cleaned up).

Usage:
  .venv/bin/python scripts/ae_verify_v3.py

Safety:
- Creates temporary comps + temporary imported footage in the open AE project, then ALWAYS removes
  all temporary items in a finally block so any user project remains untouched.
- Strict 60-90s timeout per AE AppleScript command and clean error reporting.
- Read-only footage folders are never modified.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "engine"))

import ae_run  # noqa: E402
from peniruwarna_engine import colorspace as cs, skin  # noqa: E402

PY = os.path.join(ROOT, ".venv", "bin", "python")
OUT = os.path.join(ROOT, ".tmp", "ae_verify_v3")


def wait_file(path, timeout=45):
    last = -1
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(path):
            sz = os.path.getsize(path)
            if sz > 0 and sz == last:
                return path
            last = sz
        time.sleep(0.25)
    raise TimeoutError("Timed out waiting for AE file: " + path)


def ok(res, label):
    if not res.get("ok"):
        raise RuntimeError(f"JSX {label} failed: {res.get('error')}")
    return res["data"]


def import_temp_comp(media_path: str, seek_sec: float, comp_name: str, timeout=75):
    """Import media into AE, create temp comp at seek_sec, select footage layer, return {compId, footageId, layerRef}."""
    js = """
    var f = new File(%s);
    if (!f.exists) return pw_stringify({ok: false, error: "missing file"});
    app.beginSuppressDialogs();
    try {
      var io = new ImportOptions(f);
      var item = app.project.importFile(io);
      var w = item.width || 1920;
      var h = item.height || 1080;
      var dur = Math.max(item.duration || 5.0, %s + 1.0);
      var fps = item.frameRate || 24.0;
      var comp = app.project.items.addComp(%s, w, h, 1.0, dur, fps);
      var lyr = comp.layers.add(item);
      comp.time = Math.min(%s, Math.max(0, dur - 0.1));
      comp.openInViewer();
      pw_selectOnly(lyr);
      return pw_stringify({ok: true, compId: comp.id, footageId: item.id, layerIndex: lyr.index, layerName: lyr.name});
    } finally {
      app.endSuppressDialogs(false);
    }
    """ % (json.dumps(media_path), float(seek_sec), json.dumps(comp_name), float(seek_sec))
    raw = ae_run.run_jsx(js, timeout=timeout)
    data = json.loads(raw)
    if not data.get("ok"):
        raise RuntimeError("import_temp_comp failed: " + raw)
    return data


def list_project_ids(timeout=30) -> set[int]:
    js = "var a=[]; for(var i=1;i<=app.project.numItems;i++) a.push(app.project.item(i).id); return pw_stringify(a);"
    return set(json.loads(ae_run.run_jsx(js, timeout=timeout)))


def cleanup_new_items(existing_ids: set[int], timeout=60):
    """Remove ONLY items whose IDs did not exist before the scenario started (never touches user items)."""
    keep_js = json.dumps(sorted(existing_ids))
    js = """
    var keep = %s;
    function isKeep(id) {
      for (var i = 0; i < keep.length; i++) { if (keep[i] === id) return true; }
      return false;
    }
    app.beginSuppressDialogs();
    app.beginUndoGroup("peniruwarna: verify cleanup");
    try {
      // Two passes: remove comps first so footage/solids become unused, then remove newly-created solids/footage
      for (var pass = 0; pass < 2; pass++) {
        for (var k = app.project.numItems; k >= 1; k--) {
          var it = app.project.item(k);
          if (it && !isKeep(it.id)) {
            try { it.remove(); } catch (e) {}
          }
        }
      }
    } finally {
      app.endUndoGroup();
      app.endSuppressDialogs(false);
    }
    return "OK";
    """ % keep_js
    try:
        ae_run.run_jsx(js, timeout=timeout)
    except Exception as e:
        print(f"[warn] cleanup error: {e}", file=sys.stderr)


def run_engine_match(frame_path, ref_path, log, gamut, out_dir, name, strength=0.7):
    preview = os.path.join(out_dir, name + "_engine_preview.png")
    req = {
        "source": {"framePath": frame_path, "colorSpace": {"log": log, "gamut": gamut}},
        "reference": {"path": ref_path, "kind": "auto"},
        "options": {"strength": strength, "separateSkin": True, "protectSkin": True},
        "output": {"dir": out_dir, "name": name, "previewPath": preview},
    }
    p = subprocess.run(
        [PY, "-m", "peniruwarna_engine", "match"],
        cwd=os.path.join(ROOT, "engine"),
        input=json.dumps(req),
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    env = json.loads(p.stdout)
    if not env.get("ok"):
        raise RuntimeError(f"Engine match failed: {env.get('error')}")
    return env["data"], env["timingMs"], env.get("warnings", []), preview


def render_comp_png(comp_id: int, out_path: str, timeout=75):
    js = (
        "var c = app.project.itemByID(%d); "
        "try { c.saveFrameToPng(c.time, new File(%s)); } catch (e) {} "
        "return 'OK';"
    ) % (comp_id, json.dumps(out_path))
    ae_run.run_jsx(js, timeout=timeout)
    wait_file(out_path, timeout=45)


def compare_images(ae_png: str, eng_png: str):
    ae = cv2.imread(ae_png)[..., ::-1].astype(np.float64) / 255.0
    pv = cv2.imread(eng_png)[..., ::-1].astype(np.float64) / 255.0
    if ae.shape[:2] != pv.shape[:2]:
        ae = cv2.resize(ae.astype(np.float32), (pv.shape[1], pv.shape[0]),
                        interpolation=cv2.INTER_AREA).astype(np.float64)
    diff = np.abs(ae - pv)
    return float(diff.mean()), float(diff.max()), ae


def verify_scenario(name: str, media_path: str, seek_sec: float, ref_path: str,
                    log="rec709", gamut="rec709", check_controls=False, check_clip4_metrics=False):
    print(f"\n--- Live AE Scenario: {name} ---")
    case_dir = os.path.join(OUT, name)
    os.makedirs(case_dir, exist_ok=True)
    existing_ids = list_project_ids()
    report = {"scenario": name, "media": os.path.basename(media_path), "log": log, "gamut": gamut}

    try:
        info = import_temp_comp(media_path, seek_sec, f"[PW_TEST] {name}", timeout=75)
        ctx = ok(ae_run.dispatch("getContext", {}, timeout=60), "getContext")
        layer_ref = ctx["layer"]["ref"]

        frame_png = os.path.join(case_dir, "frame.png")
        t0 = time.time()
        ok(ae_run.dispatch("exportFrame", {"layer": layer_ref, "outPath": frame_png}, timeout=75), "exportFrame")
        wait_file(frame_png, timeout=45)
        report["exportFrameSec"] = round(time.time() - t0, 2)

        recipe, eng_ms, warns, pv_png = run_engine_match(
            frame_png, ref_path, log, gamut, case_dir, name, strength=0.7
        )
        report["engineMs"] = round(eng_ms, 1)
        report["warnings"] = [w["code"] for w in warns]

        g = ok(ae_run.dispatch("createGrade", {"layer": layer_ref, "recipe": recipe}, timeout=90), "createGrade")
        report["createdLayers"] = len(g["created"])
        report["lutAttach"] = g["lutAttach"]
        assert len(g["created"]) == 5, f"Expected 5 [PW] layers, got {len(g['created'])}"
        assert g["lutAttach"]["filmMatch"] == "preset", f"LUT not attached via preset: {g['lutAttach']}"
        if log != "rec709":
            assert g["lutAttach"]["cstIn"] == "preset", f"CST LUT not attached via preset: {g['lutAttach']}"

        ae_png = os.path.join(case_dir, "ae_render.png")
        render_comp_png(info["compId"], ae_png, timeout=75)
        mean_diff, max_diff, ae_rgb = compare_images(ae_png, pv_png)
        report["meanAbsDiff_AE_vs_engine"] = round(mean_diff, 5)
        report["maxAbsDiff_AE_vs_engine"] = round(max_diff, 4)
        assert mean_diff < 0.01, f"{name}: AE vs engine mean diff {mean_diff:.5f} >= 0.01"

        if check_clip4_metrics:
            src_raw = cv2.imread(frame_png)[..., ::-1].astype(np.float64) / 255.0
            src_rs = cv2.resize(src_raw.astype(np.float32), (ae_rgb.shape[1], ae_rgb.shape[0]),
                                interpolation=cv2.INTER_AREA).astype(np.float64)
            faces = skin.detect_faces(src_rs)
            sm = skin.build_model(src_rs, faces)
            mask = skin.skin_mask(src_rs, sm).reshape(-1)
            li = cs.display709_to_oklab(src_rs.reshape(-1, 3))
            lo = cs.display709_to_oklab(ae_rgb.reshape(-1, 3))
            ha = float(np.degrees(np.arctan2(li[mask, 2].mean(), li[mask, 1].mean())))
            hb = float(np.degrees(np.arctan2(lo[mask, 2].mean(), lo[mask, 1].mean())))
            hi_sk = li[mask, 0] > 0.70
            hi_c_in = float(np.hypot(li[mask][hi_sk, 1], li[mask][hi_sk, 2]).mean())
            hi_c_out = float(np.hypot(lo[mask][hi_sk, 1], lo[mask][hi_sk, 2]).mean())
            hi_c_ratio = hi_c_out / max(hi_c_in, 1e-6)
            m_hi = (li[:, 0] > 0.70) & (np.hypot(li[:, 1], li[:, 2]) < 0.04)
            # Also render 100% opacity in AE to check full-strength pink %
            ok(ae_run.dispatch("setStrength", {"compId": info["compId"], "opacity": 100.0}, timeout=60), "setStrength100")
            ae100_png = os.path.join(case_dir, "ae_render_100.png")
            render_comp_png(info["compId"], ae100_png, timeout=75)
            ae100_rgb = cv2.imread(ae100_png)[..., ::-1].astype(np.float64) / 255.0
            if ae100_rgb.shape[:2] != src_rs.shape[:2]:
                ae100_rgb = cv2.resize(ae100_rgb.astype(np.float32), (src_rs.shape[1], src_rs.shape[0]),
                                       interpolation=cv2.INTER_AREA).astype(np.float64)
            lo100 = cs.display709_to_oklab(ae100_rgb.reshape(-1, 3))
            o100 = lo100[m_hi]
            pink100 = float(((o100[:, 1] > 0.02) & (o100[:, 1] > o100[:, 2])).mean() * 100.0)
            report["ae_skin_hue_in_deg"] = round(ha, 2)
            report["ae_skin_hue_out_deg"] = round(hb, 2)
            report["ae_skin_hi_chroma_ratio"] = round(hi_c_ratio, 3)
            report["ae_hi_pink_pct_100"] = round(pink100, 1)
            assert 33.0 <= hb <= 58.0, f"clip4 AE skin hue {ha:.1f}->{hb:.1f} deg not in healthy corridor"
            assert hi_c_ratio >= 0.70, f"clip4 AE forehead highlight chroma crushed ({hi_c_ratio:.3f})"
            assert pink100 < 35.0, f"clip4 AE pink % {pink100:.1f}% >= 35%"

        if check_controls:
            s_res = ok(ae_run.dispatch("setStrength", {"compId": info["compId"], "opacity": 40.0}, timeout=60), "setStrength")
            t_res = ok(ae_run.dispatch("setTexture", {"compId": info["compId"], "enabled": True}, timeout=60), "setTexture")
            ctx_mid = ok(ae_run.dispatch("getContext", {}, timeout=60), "getContext_mid")
            assert abs(ctx_mid["grade"]["strength"] - 0.4) < 0.01, ctx_mid["grade"]
            assert ctx_mid["grade"]["textureEnabled"] is True, ctx_mid["grade"]
            report["setStrength"] = s_res
            report["setTexture"] = t_res

        # Restore Original check
        r_res = ok(ae_run.dispatch("restoreOriginal", {"compId": info["compId"]}, timeout=60), "restoreOriginal")
        ctx_end = ok(ae_run.dispatch("getContext", {}, timeout=60), "getContext_end")
        report["restoredRemoved"] = len(r_res.get("removed", []))
        report["pwLayersAfterRestore"] = len(ctx_end.get("pwLayers", []))
        assert report["pwLayersAfterRestore"] == 0, f"Leftover [PW] layers after restore: {ctx_end['pwLayers']}"
        report["ok"] = True
        print(json.dumps(report, indent=2))
        return report
    finally:
        cleanup_new_items(existing_ids)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT, exist_ok=True)

    ping = ok(ae_run.dispatch("ping", {}, timeout=30), "ping")
    print(f"AE connected: {ping}")
    ids_before = list_project_ids()

    results = []
    try:
        results.append(verify_scenario(
            "clip4_rec709",
            os.path.join(ROOT, "Clip Film", "4.mp4"), 3.0,
            os.path.join(ROOT, "Film Color Palette", "images (2).jpeg"),
            log="rec709", gamut="rec709", check_clip4_metrics=True,
        ))
        results.append(verify_scenario(
            "clip1_rec709",
            os.path.join(ROOT, "Clip Film", "1.mp4"), 3.0,
            os.path.join(ROOT, "Film Color Palette", "images.jpeg"),
            log="rec709", gamut="rec709", check_controls=True,
        ))
        results.append(verify_scenario(
            "real_slog3",
            os.path.join(ROOT, "REAL SLOG", "Sony A7S III movie XAVC HS PP 8 0EV.MP4"), 2.0,
            os.path.join(ROOT, "Film Color Palette", "images (2).jpeg"),
            log="slog3", gamut="sgamut3cine",
        ))
    finally:
        ids_after = list_project_ids()
        leftover_new = sorted(ids_after - ids_before)
        # Clean temporary PNGs/LUTs in .tmp/ae_verify_v3 to save disk
        if os.path.isdir(OUT):
            shutil.rmtree(OUT)

    summary = {
        "aeVersion": ping["aeVersion"],
        "projectItemsBefore": len(ids_before),
        "projectItemsAfter": len(ids_after),
        "leftoverNewIds": leftover_new,
        "allPassed": all(r.get("ok") for r in results) and len(leftover_new) == 0,
        "scenarios": results,
    }
    report_path = os.path.join(ROOT, ".audit", "v3_ae_verify.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== AE LIVE VERIFICATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if not summary["allPassed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
