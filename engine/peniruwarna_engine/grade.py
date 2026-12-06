"""End-to-end `match` pipeline: request dict -> (GradeRecipe dict, warnings)."""
from __future__ import annotations

import os

import cv2
import numpy as np

from . import aepreset
from . import colorspace as cs
from . import lut as lutmod
from . import match
from . import reference as ref
from . import skin
from .errors import EngineError

ANALYSIS_MAX_SIDE = 1280
FILM_TEXTURE_DEFAULTS = {"enabled": False, "grainIntensity": 0.12, "glowRadius": 40.0, "glowIntensity": 0.15}


def _downscale(img, max_side=ANALYSIS_MAX_SIDE):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def _warn(code, message):
    return {"code": code, "message": message}


def analyze_reference(path, kind="auto"):
    a = ref.analyze(path, kind)
    d = a.to_dict()
    scene = a.scene_pixels_2d()
    faces = skin.detect_faces(scene) if scene is not None else []
    h, w = (scene.shape[:2] if scene is not None else (1, 1))
    d["faces"] = [f.to_dict(w, h) for f in faces]
    return a, d, faces


def list_references(directory):
    if not os.path.isdir(directory):
        raise EngineError("FILE_NOT_FOUND", "Folder not found: " + directory)
    items = []
    for name in sorted(os.listdir(directory)):
        p = os.path.join(directory, name)
        if not name.lower().endswith(ref.SUPPORTED_EXT) or not os.path.isfile(p):
            continue
        try:
            a = ref.analyze(p)
            items.append({"path": p, "name": name, "detectedKind": a.detected_kind,
                          "confidence": round(a.confidence, 3)})
        except EngineError:
            items.append({"path": p, "name": name, "detectedKind": "unreadable", "confidence": 0.0})
    return {"dir": directory, "items": items}


def run_match(req: dict):
    warnings = []
    src_cs = req["source"]["colorSpace"]
    log_id, gamut_id = src_cs["log"], src_cs["gamut"]
    opts = req["options"]
    out = req["output"]
    if cs.LOG_CURVES[log_id].approximate:
        warnings.append(_warn("APPROXIMATE_CURVE", "%s has no published formula; using a chart-measured curve "
                              "and matrix (DJI Osmo Action 6)" % cs.LOG_CURVES[log_id].label))

    # 1. Source: camera values -> Rec.709 display through the SAME baked LUT layer 01 applies in AE,
    #    so the statistics see exactly what After Effects renders.
    frame = _downscale(ref.load_rgb(req["source"]["framePath"]))
    cst_table = None if cs.is_identity(log_id, gamut_id) else match.bake_cst_lut(log_id, gamut_id)
    src_disp = frame if cst_table is None else lutmod.apply(cst_table, frame)
    H, W = src_disp.shape[:2]

    # 2. Reference.
    ra, ref_dict, ref_faces = analyze_reference(req["reference"]["path"], req["reference"].get("kind", "auto"))
    if ra.kind != ra.detected_kind:
        warnings.append(_warn("KIND_OVERRIDDEN", "Using %s (auto-detect said %s)" % (ra.kind, ra.detected_kind)))
    if ra.confidence < 0.6:
        warnings.append(_warn("LOW_CONFIDENCE", "Reference layout is uncertain (%.2f)" % ra.confidence))
    ref_model, ref_mask = None, None
    if ra.kind != "swatch_only" and ref_faces:
        scene = ra.scene_pixels_2d()
        ref_model = skin.build_model(scene, ref_faces)
        ref_mask = skin.skin_mask(scene, ref_model)
    tgt, tgt_skin = ra.target(ref_mask)

    # 3. Faces + skin on the source (spatially anchored).
    faces = skin.detect_faces(src_disp)
    pre_model = skin.build_model(src_disp, faces) if faces else None
    pre_mask = skin.skin_mask(src_disp, pre_model)

    # 4. Pre-Balance (layer 02), then learn skin in the balanced domain (layer 03 input).
    pb = match.compute_prebalance(src_disp, pre_mask, tgt, protect_skin=opts["protectSkin"])
    src_bal = pb.apply(src_disp)
    skin_model = skin.build_model(src_bal, faces) if faces else None
    src_mask = skin.skin_mask(src_bal, skin_model)
    wants_skin = opts["separateSkin"] or opts["protectSkin"]
    if wants_skin and skin_model is None:
        warnings.append(_warn("NO_FACE_DETECTED", "No face found in the source frame: skin options were skipped"))
    if opts["separateSkin"] and skin_model is not None and ref_model is None:
        warnings.append(_warn("NO_REFERENCE_FACE",
                              "Reference has no face: skin keeps its own colour and only follows the tone curve"))

    # 5. Film Match model -> LUTs.
    anchors = [sw.rgb for sw in ra.swatches] if ra.kind != "film_still" else None
    gm = match.build_model(src_bal, src_mask, skin_model, tgt, tgt_skin, opts["separateSkin"], opts["protectSkin"],
                           swatches=anchors, ref_kind=ra.kind)
    table = match.bake_lut(gm)
    os.makedirs(out["dir"], exist_ok=True)
    match_path = os.path.join(out["dir"], out["name"] + "_match.cube")
    lutmod.write_cube(match_path, table, title="peniruwarna match " + out["name"])
    match_preset = match_path[:-5] + ".ffx"
    aepreset.write_lut_preset(match_preset, table, out["name"] + "_match")
    cst_path = cst_preset = None
    if cst_table is not None:
        cst_path = os.path.join(out["dir"], out["name"] + "_cst.cube")
        lutmod.write_cube(cst_path, cst_table, title="peniruwarna CST %s/%s to Rec709" % (log_id, gamut_id))
        cst_preset = cst_path[:-5] + ".ffx"
        aepreset.write_lut_preset(cst_preset, cst_table, out["name"] + "_cst")

    preview = out.get("previewPath")
    if preview:
        graded = lutmod.apply(table, src_bal)
        mixed = src_bal + opts["strength"] * (graded - src_bal)
        bgr = (np.clip(mixed[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
        os.makedirs(os.path.dirname(os.path.abspath(preview)), exist_ok=True)
        cv2.imwrite(preview, bgr)

    recipe = {
        "recipeVersion": 1,
        "source": {
            "framePath": req["source"]["framePath"], "colorSpace": {"log": log_id, "gamut": gamut_id},
            "size": [W, H], "faces": [f.to_dict(W, H) for f in faces],
            "skinCoverage": round(float(src_mask.mean()), 4),
            "skinHueDeg": None if skin_model is None else round(skin_model.hue_deg, 2),
        },
        "reference": ref_dict,
        "options": dict(opts),
        "layers": {
            "cstIn": {"identity": cst_path is None, "lutPath": cst_path, "presetPath": cst_preset,
                      "from": {"log": log_id, "gamut": gamut_id}, "to": "rec709"},
            "preBalance": pb.to_dict(),
            "filmMatch": {"lutPath": match_path, "presetPath": match_preset, "lutSize": lutmod.DEFAULT_SIZE,
                          "strength": opts["strength"], "opacity": round(opts["strength"] * 100, 2)},
            "skinTweak": {"separateSkin": opts["separateSkin"], "protectSkin": opts["protectSkin"],
                          "active": bool(wants_skin and skin_model is not None),
                          "skinHueDeg": None if skin_model is None else round(skin_model.hue_deg, 2),
                          "referenceSkinHueDeg": None if ref_model is None else round(ref_model.hue_deg, 2)},
            "filmTexture": dict(FILM_TEXTURE_DEFAULTS),
        },
        "lutStats": lutmod.stats(table),
        "previewPath": preview or None,
    }
    return recipe, warnings
