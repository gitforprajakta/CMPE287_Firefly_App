"""Requirement-level decision rules for Member 3 (M3-R1 .. M3-R9).

Each rule turns measurements from video_oracle / temporal_continuity /
semantic_validator into one of:

    PASS | PASS (minor) | FAIL | INCONCLUSIVE | BLOCKED | N/A

INCONCLUSIVE = the measurements could neither confirm nor refute the requirement (a human must judge).

and records the measurements and timestamps it used.  Rules are deterministic, so
identical inputs always give identical verdicts.  Precedence for the scenario
verdict: FAIL > BLOCKED > INCONCLUSIVE > PASS (minor) > PASS.

No rule reads historical PASS/FAIL labels.
"""

from __future__ import annotations

from video_checks.video_oracle import PERCEPTION_THRESHOLDS as PT
from video_checks.semantic_validator import R2_ATTRIBUTES, SEMANTIC_THRESHOLDS as ST

PASS, MINOR, FAIL, INC, BLOCKED, NA = "PASS", "PASS (minor)", "FAIL", "INCONCLUSIVE", "BLOCKED", "N/A"
ORDER = {FAIL: 5, BLOCKED: 4, INC: 3, MINOR: 2, PASS: 1, NA: 0}

DECISION_RULES = {
    "M3-R1": "SFace cosine of the student's near-frontal face (YuNet landmarks: nose within 35% of eye distance from the eye "
             "midpoint) vs. her reference face(s) on every frame where it is detected. "
             "FAIL: >= 3 consecutive observations below 0.20 or median < 0.363 (published SFace same-identity threshold). "
             "PASS: >= 4 observations, median >= 0.363, >= 70% of observations >= 0.363. Otherwise INCONCLUSIVE.",
    "M3-R2": "CLIP contrastive attributes on the student crop (lavender T-shirt, dark jeans, long dark hair, white sneakers, "
             "black backpack), gated by viewpoint (pose + frontal face) and body-part visibility (MediaPipe), crops >= 150 px. "
             "An attribute is used only if CLIP recognises it in >= 80% of anchor samples (first/last 0.5 s, which match the "
             "reference image). FAIL: a usable attribute is confidently absent (margin >= 0.25) for >= 1 s. PASS needs >= 2 usable anchors incl. one clothing item. PASS: every attribute the reference shows is shown in >= 80% of samples. "
             "Attributes CLIP cannot see in the reference are excluded; if none remain -> INCONCLUSIVE.",
    "M3-R3": "Direction + end state + action order. FAIL: student approaches the camera for >= 1 s while facing it (where the prompt "
             "requires moving away), or the last frame does not match the last reference frame (NCC < 0.50), or X-CLIP shows the "
             "expected actions in reverse order. PASS: direction/end-state checks pass AND every expected action is detected by "
             "X-CLIP in the expected order. Otherwise INCONCLUSIVE.",
    "M3-R4": "FAIL: hard cut, PySceneDetect cut, severe crossfade/ghost run (>= 3 frames, or >= 2 frames in dense analysis, "
             "covering >= 15% of the frame), duplicate student run, or same-track position jump >= 15% of frame width. "
             "PASS (minor): only local (< 15% of frame) blend-like runs. INCONCLUSIVE: unexplained SSIM dip or flow-residual "
             "spike with no confirmed cause. PASS otherwise.",
    "M3-R5": "Kinematics of the tracked student (freeze runs, pose shoulder/torso ratio stability) and X-CLIP detection of the "
             "final requested interaction. FAIL: freeze >= 0.5 s or pose ratio IQR > 0.6 (implausible body). PASS: kinematics clean and "
             "final interaction detected. Otherwise INCONCLUSIVE.",
    "M3-R6": "Lab lightness flicker (>= 10 L between consecutive frames), global drift (> 25 L when no location change is requested), "
             "CLIP scene-label sequence vs. the locations the prompt allows. FAIL: flicker, drift, or a scene-order reversal confirmed by a "
             "CLIP embedding jump. INCONCLUSIVE: unexpected scene label without an embedding jump. PASS otherwise.",
    "M3-R7": "Required objects (backpack; notebook for V5) present per frame = YOLO detection attached to the student OR CLIP positive; "
             "absence is only asserted when the CLIP attribute passed its anchor self-calibration. "
             "FAIL: object absent >= 1 s then present >= 0.5 s (materialises) or disappears for the rest of the clip. PASS: present in "
             ">= 80% of tracked frames with no such event. Otherwise INCONCLUSIVE.",
    "M3-R8": "FAIL: severe crossfade/ghost (>= 15% of frame; whole-video or dense window) or duplicate lavender-shirt person run. "
             "PASS (minor): only local (< 15% of frame) blend-like runs. "
             "INCONCLUSIVE: student tracked in < 50% of frames. PASS otherwise.",
    "M3-R9": "Duration variant (V7): PASS only if M3-R3, M3-R4 and M3-R8 all PASS at that duration; FAIL if any FAILs; else INCONCLUSIVE.",
}


def v(verdict: str, reason: str, evidence: dict | None = None, timestamps: list | None = None) -> dict:
    return {"verdict": verdict, "reason": reason, "evidence": evidence or {}, "timestamps_s": timestamps or []}


def worst(verdicts) -> str:
    vs = [x for x in verdicts if x != NA]
    return max(vs, key=lambda x: ORDER[x]) if vs else NA


def r1_identity(res: dict) -> dict:
    idn = res["identity"]
    ev = {k: idn[k] for k in ("reference_faces", "observations", "median_similarity", "min_similarity", "frac_at_or_above_threshold")}
    if idn["reference_faces"] == 0:
        return v(INC, "no student face found in the reference frame(s); SFace comparison impossible", ev)
    if idn["low_similarity_runs"]:
        r = idn["low_similarity_runs"][0]
        return v(FAIL, f"student face differs from reference (SFace < {PT['identity_cosine_mismatch']}) for "
                       f"{r['observations']} consecutive observations", ev, [r["start_s"], r["end_s"]])
    if idn["observations"] < PT["identity_min_observations"]:
        return v(INC, f"only {idn['observations']} student-face observations (< {PT['identity_min_observations']})", ev)
    if idn["median_similarity"] < PT["identity_cosine_same"]:
        return v(FAIL, f"median SFace similarity {idn['median_similarity']} < {PT['identity_cosine_same']}", ev)
    if idn["frac_at_or_above_threshold"] >= 0.70:
        return v(PASS, f"median SFace {idn['median_similarity']}, {idn['frac_at_or_above_threshold']:.0%} of "
                       f"{idn['observations']} observations >= threshold", ev)
    return v(INC, "identity similarity mixed around the threshold", ev)


def r2_appearance(res: dict, sem: dict) -> dict:
    attrs = sem.get("attributes", {}).get("attributes", {})
    track = res["student_tracking"]
    ev = {"student_present_frac": track["present_frac"], "lavender_median": track["lavender_median"]}
    if not attrs:
        return v(INC, "student crop never available for attribute scoring", ev)
    usable, failed, stamps = [], [], []
    for name in R2_ATTRIBUTES:
        a = attrs.get(name)
        if not a or not a["reference_shows"] or a["eligible_samples"] < 5:
            continue
        if not a.get("reliable"):
            ev.setdefault("excluded_unreliable", {})[name] = a.get("anchor_recognition")
            continue
        usable.append(name)
        ev[name] = {k: a[k] for k in ("view", "eligible_samples", "frac_frames_showing", "mean_positive_prob", "absent_runs")}
        if a["absent_runs"]:
            failed.append(name)
            stamps += [a["absent_runs"][0]["start_s"], a["absent_runs"][0]["end_s"]]
    ev["attributes_scored"] = usable
    if not usable:
        return v(INC, "CLIP did not recognise any anchor attribute in the reference crop", ev)
    if failed:
        return v(FAIL, f"appearance anchor(s) not shown for >= {ST['attribute_change_min_s']} s: {', '.join(failed)}", ev, stamps)
    clothing = {"lavender_tshirt", "dark_jeans", "white_sneakers", "black_backpack"}
    if len(usable) < 2 or not clothing & set(usable):
        return v(INC, f"too few reliable anchors to confirm appearance ({', '.join(usable)}); need >= 2 incl. clothing", ev)
    if all(attrs[n]["frac_frames_showing"] >= ST["attribute_stable_frac"] for n in usable):
        return v(PASS, f"anchors stable across the clip: {', '.join(usable)}", ev)
    return v(INC, "anchor attributes intermittently recognised", ev)


def r3_action(case: dict, res: dict, sem: dict) -> dict:
    ev, stamps = {}, []
    failures, unresolved = [], []
    # direction: approach-to-camera rule (only where prompt geometry requires moving away)
    if case.get("motion_expectation", {}).get("student_must_not_approach_camera"):
        ap = res["student_tracking"]["approach"]
        ev["approach"] = ap
        if ap is None:
            unresolved.append("student trajectory not measurable")
        elif ap["growth_runs"] and (ap.get("facing_toward_camera_during_growth") or 0) >= 0.6:
            r = ap["growth_runs"][0]
            failures.append(f"student grows to {ap['max_growth']:.2f}x her start height while facing the camera "
                            f"({r['start_s']}-{r['end_s']} s): moving toward the camera, i.e. away from the building")
            stamps += [r["start_s"], r["end_s"]]
    # end state
    last = res["reference_adherence"].get("last_frame", {})
    if last.get("applicable") and last.get("readable"):
        ev["last_frame_ncc"] = last["ncc"]
        if last["ncc"] < PT["reference_ncc_fail"]:
            failures.append(f"final frame does not reach the reference end state (NCC {last['ncc']})")
        elif last["ncc"] < PT["reference_ncc_pass"]:
            unresolved.append(f"final frame only partly matches reference end state (NCC {last['ncc']})")
    # action order (X-CLIP)
    ao = sem.get("action_order")
    if ao:
        ev["action_order"] = {"phrases": ao["phrases"], "ordered": ao["ordered"], "all_detected": ao["all_detected"],
                              "reversed_pairs": ao["reversed_pairs"]}
        if ao["reversed_pairs"] and ao["all_detected"]:
            failures.append(f"X-CLIP places actions out of order: {ao['reversed_pairs']}")
        elif not (ao["all_detected"] and ao["ordered"]):
            unresolved.append("X-CLIP could not confirm every expected action in order")
    else:
        unresolved.append("action-order model unavailable")
    if failures:
        return v(FAIL, "; ".join(failures), ev, stamps)
    if unresolved:
        return v(INC, "; ".join(unresolved), ev, stamps)
    return v(PASS, "direction, end state and action order confirmed", ev)


def _ghost_events(res: dict, dense: list[dict]) -> list[dict]:
    t = res["temporal"]
    out = [{"kind": e["kind"], "start_s": e["start_s"], "end_s": e["end_s"], "severity": e["severity"], **e["details"]}
           for e in t["crossfade_events"]]
    for d in dense:
        out += [{"kind": e["kind"], "start_s": e["start_s"], "end_s": e["end_s"], "severity": e["severity"], **e["details"]}
                for e in d["fine_ghost_events"]]
    return out


def r4_continuity(res: dict, dense: list[dict]) -> dict:
    t, track = res["temporal"], res["student_tracking"]
    ghosts = _ghost_events(res, dense)
    ev = {"hard_cuts": t["hard_cuts"], "pyscenedetect": t["pyscenedetect"], "crossfade_or_ghost": ghosts,
          "teleports": track["teleports"], "duplicate_student_runs": track["duplicate_student_runs"],
          "ssim_min": t["ssim"]["min"], "ssim_dips": t["ssim"]["dips"], "flow_unexplained_spike": t["unexplained_spike"]}
    problems, stamps = [], []
    for e in t["hard_cuts"]:
        problems.append(f"hard cut at {e['end_s']} s"); stamps.append(e["end_s"])
    for c in t["pyscenedetect"]["content_detector_cuts_s"] + t["pyscenedetect"]["adaptive_detector_cuts_s"]:
        problems.append(f"PySceneDetect boundary at {c} s"); stamps.append(c)
    minor = []
    for g in ghosts:
        txt = f"{g['kind']} {g['start_s']}-{g['end_s']} s (area {g.get('max_area_frac')})"
        (problems if g["severity"] == "major" else minor).append(txt)
        stamps += [g["start_s"], g["end_s"]]
    for tp in track["teleports"]:
        problems.append(f"student jumps {tp['jump_frac']:.0%} of frame width at {tp['t_s']} s"); stamps.append(tp["t_s"])
    for d in track["duplicate_student_runs"]:
        problems.append(f"two lavender-shirt persons {d['start_s']}-{d['end_s']} s"); stamps += [d["start_s"], d["end_s"]]
    if problems:
        return v(FAIL, "; ".join(sorted(set(problems + minor))), ev, sorted(set(stamps)))
    if minor:
        return v(MINOR, "local (< 15% of frame) blend-like frames only: " + "; ".join(minor), ev, sorted(set(stamps)))
    if t["ssim"]["dips"] or t["unexplained_spike"]:
        return v(INC, "unexplained SSIM dip / optical-flow residual spike without a confirmed cause", ev)
    return v(PASS, "no cut, ghost/crossfade, teleport or duplicate detected on any frame", ev)


def r5_natural(case: dict, res: dict, sem: dict) -> dict:
    t, pose = res["temporal"], res["pose"]
    ev = {"freeze_events": t["freeze_events"], "pose": pose}
    freezes = [e for e in t["freeze_events"] if e["end_s"] - e["start_s"] >= 0.5]
    if freezes:
        return v(FAIL, f"motion freezes for {freezes[0]['end_s'] - freezes[0]['start_s']:.2f} s", ev,
                 [freezes[0]["start_s"], freezes[0]["end_s"]])
    if pose["shoulder_torso_ratio_iqr"] is not None and pose["shoulder_torso_ratio_iqr"] > 0.6:
        return v(FAIL, f"implausible body-proportion variation (pose IQR {pose['shoulder_torso_ratio_iqr']})", ev)
    if pose["frames_with_pose"] < 10:
        return v(INC, "too few pose observations to judge motion", ev)
    ao = sem.get("action_order")
    if not ao:
        return v(INC, "interaction model unavailable", ev)
    final = ao["phrases"][-1]
    ev["final_interaction"] = final
    if final["detected"]:
        return v(PASS, f"smooth kinematics; final interaction '{final['phrase']}' detected (peak {final['peak_prob']})", ev,
                 [final["peak_t_s"]])
    return v(INC, f"kinematics clean, but interaction '{final['phrase']}' not confirmed by X-CLIP", ev)


def r6_environment(case: dict, res: dict, sem: dict) -> dict:
    light = res["temporal"]["lighting"]
    scene = sem.get("scene")
    ev = {"lighting": {k: light[k] for k in ("max_abs_drift_L", "max_consecutive_jump_L", "flicker_events")}}
    if light["flicker_events"]:
        e = light["flicker_events"][0]
        return v(FAIL, f"lighting jumps {e['details']['delta_L']} L at {e['end_s']} s", ev, [e["end_s"]])
    if not case.get("location_change_expected") and light["max_abs_drift_L"] > 25:
        return v(FAIL, f"lighting drifts {light['max_abs_drift_L']} L within one location", ev)
    if not scene:
        return v(INC, "scene model unavailable", ev)
    ev["scene"] = scene
    allowed = case["allowed_scene_sequence"]
    labels = [s["label"] for s in scene["segments"]]
    outside = [s for s in scene["segments"] if s["label"] not in allowed]
    ranks = [allowed.index(l) for l in labels if l in allowed]
    reversed_ = any(b < a for a, b in zip(ranks, ranks[1:]))
    if (outside or reversed_) and scene["embedding_jumps"]:
        j = scene["embedding_jumps"][0]
        return v(FAIL, f"scene changes unexpectedly ({labels}) with a CLIP embedding jump at {j['t_s']} s", ev, [j["t_s"]])
    if outside or reversed_:
        return v(INC, f"CLIP scene labels {labels} not fully consistent with allowed {allowed}, no abrupt change", ev)
    return v(PASS, f"stable lighting; scene sequence {labels or allowed} consistent with prompt", ev)


def _object_timeline(res: dict, sem: dict, yolo_key: str, clip_attr: str):
    frames = res["frames"]
    attr = sem.get("attributes", {}).get("attributes", {}).get(clip_attr, {})
    clip_pf = attr.get("per_frame", {})
    clip_reliable = bool(attr.get("reliable"))
    seq = []
    for f in frames:
        if "student_box" not in f:
            seq.append(None)
            continue
        i = f["i"]
        yolo = bool(f.get(yolo_key))
        clip = clip_pf.get(i)
        if clip is None:
            clip = clip_pf.get(i - 1)
        if yolo or clip:
            seq.append(True)
        elif clip is None or not clip_reliable:
            # not observable from this viewpoint, or CLIP failed its anchor self-calibration:
            # absence cannot be asserted
            seq.append(None)
        else:
            seq.append(False)
    return seq


def r7_objects(case: dict, res: dict, sem: dict) -> dict:
    from video_checks.video_oracle import object_events
    fps = res["fps"]
    req = case.get("required_objects", [])
    ev, problems, stamps, unresolved = {}, [], [], []
    mapping = {"backpack": ("backpack_yolo", "black_backpack"), "notebook": ("book_yolo", "notebook_in_hand")}
    for obj in req:
        ykey, ckey = mapping[obj]
        seq = _object_timeline(res, sem, ykey, ckey)
        known = [s for s in seq if s is not None]
        if not known:
            unresolved.append(f"{obj}: student never tracked"); continue
        frac = sum(known) / len(known)
        events = object_events(seq, fps, obj)
        ev[obj] = {"present_frac": round(frac, 4), "events": events}
        bad = [e for e in events if e["event"] in ("appears", "disappears", "reappears")]
        if bad:
            for e in bad:
                problems.append(f"{obj} {e['event']} at {e['t_s']} s after/for {e['absent_frames']} frames without it")
                stamps.append(e["t_s"])
        elif frac < 0.8:
            unresolved.append(f"{obj} recognised in only {frac:.0%} of tracked frames")
    if problems:
        return v(FAIL, "; ".join(problems), ev, stamps)
    if unresolved:
        return v(INC, "; ".join(unresolved), ev)
    return v(PASS, f"required objects persist: {', '.join(req)}", ev)


def r8_artifacts(res: dict, dense: list[dict]) -> dict:
    track = res["student_tracking"]
    ghosts = _ghost_events(res, dense)
    ev = {"crossfade_or_ghost": ghosts, "duplicate_student_runs": track["duplicate_student_runs"],
          "student_present_frac": track["present_frac"], "pose": res["pose"]}
    stamps = [g["start_s"] for g in ghosts] + [d["start_s"] for d in track["duplicate_student_runs"]]
    major = [g for g in ghosts if g["severity"] == "major"]
    parts = [f"{g['kind']} {g['start_s']}-{g['end_s']} s (area {g.get('max_area_frac')})" for g in ghosts]
    parts += [f"duplicated student {d['start_s']}-{d['end_s']} s" for d in track["duplicate_student_runs"]]
    if major or track["duplicate_student_runs"]:
        return v(FAIL, "severe double-image/ghosting: " + "; ".join(parts), ev, sorted(stamps))
    if ghosts:
        return v(MINOR, "only local (< 15% of frame) blend-like frames: " + "; ".join(parts), ev, sorted(stamps))
    if track["present_frac"] < 0.5:
        return v(INC, "student tracked in < 50% of frames; body artifacts cannot be screened", ev)
    return v(PASS, "no double-image, duplicated body or blend frames detected", ev)


def r9_duration(reqs: dict) -> dict:
    parts = {r: reqs[r]["verdict"] for r in ("M3-R3", "M3-R4", "M3-R8") if r in reqs}
    if any(x == FAIL for x in parts.values()):
        return v(FAIL, f"continuity breaks at this duration: {parts}", {"components": parts})
    if parts and all(x in (PASS, MINOR) for x in parts.values()):
        return v(PASS, f"action and continuity preserved at this duration: {parts}", {"components": parts})
    return v(INC, f"duration robustness not confirmed: {parts}", {"components": parts})


def decide(case: dict, res: dict, sem: dict, dense: list[dict]) -> dict:
    if not res.get("exists", False):
        return {r: v(BLOCKED, res.get("reason", "media missing")) for r in case["requirements"]}
    if "temporal" not in res:
        return {r: v(FAIL, res.get("reason", "video not decodable")) for r in case["requirements"]}
    reqs: dict[str, dict] = {}
    sem_err = sem.get("error")
    for r in case["requirements"]:
        if r == "M3-R9":
            continue
        try:
            if r == "M3-R1":
                reqs[r] = r1_identity(res)
            elif r == "M3-R2":
                reqs[r] = r2_appearance(res, sem) if not sem_err else v(BLOCKED, f"semantic models failed: {sem_err}")
            elif r == "M3-R3":
                reqs[r] = r3_action(case, res, sem)
            elif r == "M3-R4":
                reqs[r] = r4_continuity(res, dense)
            elif r == "M3-R5":
                reqs[r] = r5_natural(case, res, sem)
            elif r == "M3-R6":
                reqs[r] = r6_environment(case, res, sem)
            elif r == "M3-R7":
                # YOLO alone misses front-view backpacks/notebooks; without CLIP fusion R7 is not reliable
                reqs[r] = r7_objects(case, res, sem) if not sem_err else v(BLOCKED, f"semantic models failed: {sem_err}")
            elif r == "M3-R8":
                reqs[r] = r8_artifacts(res, dense)
        except Exception as exc:  # noqa: BLE001 - an evaluation error must never become PASS
            reqs[r] = v(BLOCKED, f"evaluation error: {type(exc).__name__}: {exc}")
    if "M3-R9" in case["requirements"]:
        reqs["M3-R9"] = r9_duration(reqs)
    for r in reqs:
        reqs[r]["rule"] = DECISION_RULES[r]
    return reqs


def scenario_verdict(metadata_status: str, reqs: dict) -> str:
    if metadata_status != "PASS":
        return FAIL
    return worst(x["verdict"] for x in reqs.values())
