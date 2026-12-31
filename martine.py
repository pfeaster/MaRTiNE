#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MaRTiNE: Magenta RealTime Numerical Explorer
============================================
Version 1.4 - 12/31/2026
Developed by Patrick Feaster (griffonage.com)

A single, version-toggleable tool for exploring embedding-space
"numerical prompting" with Google's Magenta RealTime, versions 1 (MRT1),
2 (MRT2) and 3 (MRT3), with a Tkinter GUI that lets you set up a sweep
("survey") over any of the generation parameters by specifying, per
parameter:

    (a) a fixed value
    (b) an arbitrary list of values ("5, 10, 17.5")
    (c) a range with a step increment ("0-768 step 1", "5-10 step 0.2")
        (not offered for Text prompt, since a numeric range doesn't apply)

IMPORTANT — virtual environments
---------------------------------
MRT1 and MRT2 have different, and partially incompatible, dependency
stacks (MRT1 needs t5x/partitioning; MRT2 does not, and uses a
different `magenta_rt.jax.system` module). This file supports both,
but you still need to *run* it from whichever virtualenv has the
dependencies for the version you select in the GUI. The other
backend's imports are deferred (only attempted when you actually pick
that version and click "Load Model"), so having only one venv's
packages installed is fine as long as you only ever select the
matching version in that venv. MRT2-Torch runs under Transformers
and needs its own suitable virtualenv as well.

Which magenta_rt to install, per backend
-----------------------------------------
Google's magenta_rt package has moved on since MRT1/MRT2, so each
backend needs a specific, pinned release:

    MRT1        the ``v1_legacy`` branch/tag of
                https://github.com/magenta/magenta-realtime (not on
                PyPI; follow that branch's README, incl. t5x/tf2jax).
    MRT2        magenta-rt 2.0.2 exactly:
                    pip install "magenta-rt[jax]==2.0.2"
                (or git tag ``v2.0.2``). 2.0.3 and later replaced the
                MagentaRT2System constructor/generate() interface this
                tool's MRT2 backend is written against, and 3.0.0
                removes MagentaRT2System altogether, so the MRT2
                backend checks for the 2.0.2 interface at load time
                and refuses to start (with this fix) if it's missing.
    MRT2-Torch  doesn't use magenta_rt at all:
                    pip install torch transformers sentencepiece
                                soundfile huggingface_hub
    MRT3        magenta-rt 3.0.0 or later, in its own virtualenv
                (Python 3.12+, Linux/WSL2 with an NVIDIA GPU):
                    pip install "magenta-rt[jax]==3.0.0"
                    pip install -U "jax[cuda12]"
                Model files (~10.5 GB) download automatically on the
                first Load Model. With "Half-precision weights" on (the
                default) it runs on a 12 GB GPU; tested on an RTX 4070
                at about 1.4x real time.

MRT3 (audio input)
-------------------
MRT3 is an accompaniment model: alongside the usual style embedding
(so every skew/scale/interpolation/style-source feature works as for
MRT1/MRT2), it can take an input track and play along with it in a
chosen role (bass, drums, other, or combinations), with separate
guidance for style, input audio and role. See the "MRT3" section of the
GUI. Without an input track it generates from style alone.

Resuming after a crash
-----------------------
Every survey run writes a small progress file, ``.survey_progress.json``,
into the chosen output directory, recording each job's parameters and
whether it finished successfully. If you click "Run Survey" again with
the exact same configuration and output directory, you'll be offered
the choice to resume (skipping jobs already marked done) rather than
starting over.

Skipping already-rendered files
--------------------------------
Independent of resume, if "Skip jobs whose output file already exists"
is checked, any job whose computed output filename is already present
in the output directory is skipped without re-running the model. This
matters when you widen an existing sweep and re-run it rather than
resuming an interrupted run.

CSV manifest
------------
At the end of every run, and on demand via the "Export CSV" button, a
flat, timestamped ``survey_manifest_YYYYMMDD_HHMMSS.csv`` is written
next to the audio files, one
row per job, so results can be sorted/filtered in a spreadsheet.

Global scale factor
--------------------
"Zero-out" is a simple, blunt intervention (multiply the whole style
embedding by 0). "Global scale" generalizes this into a full
Fixed/List/Range sweep over a multiplier applied to the *entire*
embedding before any per-dimension skew is added. A factor of 0 is
equivalent to zero-out; negative factors flip the embedding's
polarity; factors between 0 and 1 attenuate it; factors above 1
amplify it. Zero-out and global scale are independent controls, but
zero-out (if checked True for a given job) takes precedence. Output
filenames reflect this unification too: an _x{value} suffix (e.g.
_x0.5), with zero-out shown as _x0 and the default (1.0, no effect)
omitted entirely.

Prompt interpolation / extrapolation
--------------------------------------
Optionally embed a second "Prompt B" and blend it with the primary
Text Prompt using ``style = (1 - alpha) * emb_A + alpha * emb_B``.
Alpha is a full Fixed/List/Range sweep and is not restricted to
[0, 1]: values outside that range extrapolate past B (or away from
it), which can be used to "caricature" whatever distinguishes prompt A
from prompt B.

Usage
-----
    python magenta_survey.py
"""

import os
import re
import copy
import math
import contextlib
import csv
import sys
import time
import json
import queue
import hashlib
import threading
import traceback
import itertools
import dataclasses
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Callable, Any

import numpy as np

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox


# =====================================================================
# Shared helpers (version-independent)
# =====================================================================

def intervene(embedding: np.ndarray, additions, zero_out, chunk_idx: int,
              global_scale: float = 1.0) -> np.ndarray:
    """Apply a global scale and skew(s) to a style embedding.

    Order of operations: zero-out (if set) or global scale is applied
    to the whole embedding first; per-dimension skews are added after.
    zero_out takes precedence over global_scale when both are set,
    since zero_out is just the global_scale=0 special case.
    """
    emb = embedding.copy()
    if zero_out == 1:
        emb *= 0
    elif global_scale != 1.0:
        emb *= global_scale
    for entry in additions:
        emb[entry[0]] += entry[1]
    return emb


def resolve_style_source(model, source) -> np.ndarray:
    """Resolve a style source into a raw embedding. If source is already a
    numpy array (e.g. loaded from a CSV via load_style_csv_embedding()),
    it's used directly, bypassing model.embed_style() entirely — this is
    the "pass in a precomputed embedding directly" path from the user's
    own continuer.py. Otherwise (text, an audio.Waveform, or — for
    MRT2-Torch's _ProcessorStyleAdapter — a (samples, sample_rate) tuple
    from load_style_audio_slice_mrt2torch()), it's embedded via
    model.embed_style() as before.
    """
    if isinstance(source, np.ndarray):
        return source.astype(np.float32)
    return model.embed_style(source)


def compute_style_embedding(model, prompt_a, prompt_b,
                             alpha: float, interpolate: bool) -> np.ndarray:
    """Embed prompt_a, and optionally blend with prompt_b:
        style = (1 - alpha) * emb_a + alpha * emb_b
    alpha is not restricted to [0, 1]; values outside that range
    extrapolate past prompt_b or away from it. prompt_a/prompt_b may each
    be text, an audio.Waveform, a (samples, sample_rate) tuple (MRT2-Torch),
    or a raw embedding (numpy array) — see resolve_style_source(). Works
    for MRT1's, MRT2's (JAX), and MRT2-Torch's (via _ProcessorStyleAdapter)
    embed_style(), which all share the same (text_or_audio, ...) shape.
    """
    emb_a = resolve_style_source(model, prompt_a)
    if not interpolate:
        return emb_a
    emb_b = resolve_style_source(model, prompt_b if prompt_b else "")
    return (1.0 - alpha) * emb_a + alpha * emb_b


def generate_values(mode: str, val_type: type, fixed=None, list_str: str = "",
                     range_start=None, range_end=None, range_step=None,
                     allow_empty_fixed: bool = False) -> list:
    """Turn a (mode, params) spec into a concrete list of values.

    mode: 'fixed' | 'list' | 'range'
    val_type: int, float, or str
    allow_empty_fixed: if True, an empty Fixed value is allowed (yields
        a single empty-string value) instead of raising. Used for the
        Text prompt fields, where "" is a legitimate, meaningful value.
    """
    if mode == "fixed":
        if fixed is None:
            raise ValueError("Fixed value is empty.")
        if str(fixed).strip() == "" and not allow_empty_fixed:
            raise ValueError("Fixed value is empty.")
        return [val_type(fixed)]

    if mode == "list":
        items = [x.strip() for x in list_str.split(",") if x.strip() != ""]
        if not items:
            raise ValueError("List is empty.")
        return [val_type(x) for x in items]

    if mode == "range":
        if range_start is None or range_end is None or range_step is None:
            raise ValueError("Range requires start, end, and step.")
        start, end, step = float(range_start), float(range_end), float(range_step)
        if step == 0:
            raise ValueError("Range step cannot be 0.")
        if (end - start) * step < 0:
            raise ValueError("Step sign doesn't move from start toward end.")
        n = int(round(abs(end - start) / abs(step))) + 1
        values = []
        for i in range(n):
            v = start + i * step
            # avoid float drift past the requested end
            if (step > 0 and v > end + 1e-9) or (step < 0 and v < end - 1e-9):
                break
            values.append(int(round(v)) if val_type is int else round(v, 10))
        return [val_type(v) for v in values]

    raise ValueError(f"Unknown sweep mode: {mode}")


def build_output_path(skews, text_prompt, temperature, topk, guidance, seed,
                       num_chunks, crossfade, zero_out, variant, deterministic,
                       version_tag: str, cfg_notes: float = 1.0,
                       cfg_drums: float = 1.0, global_scale: float = 1.0,
                       interpolate: bool = False, prompt_b: Optional[str] = None,
                       alpha: float = 0.0, midi_name: Optional[str] = None,
                       midi_use_free_token: bool = False,
                       start_name: Optional[str] = None,
                       start_mode: Optional[str] = None,
                       start_time: float = 0.0,
                       start_duration: Optional[float] = None,
                       style_audio_name: Optional[str] = None,
                       style_audio_mode: Optional[str] = None,
                       style_audio_time: float = 0.0,
                       style_audio_duration: Optional[float] = None,
                       style_audio_source_type: str = "audio",
                       mrt3: Optional[dict] = None,
                       diverge=None,
                       tok: Optional[dict] = None) -> str:
    """Same naming convention as the original MRT1/MRT2 scripts. No leading
    version-tag prefix: MRT1's variant labels ('large'/'base') already
    differ textually from MRT2/MRT2-Torch's ('mrt2_base'/'mrt2_small'), so
    the trailing variant alone prevents MRT1-vs-MRT2 collisions. MRT2 and
    MRT2-Torch *do* share variant labels, so MRT2-Torch gets a lightweight
    '_torch' suffix instead of a full prefix, so files from both versions
    with otherwise-identical settings still sort together by skew/prompt.

    zero_out and global_scale are unified into a single _x{value} token:
    zero_out is equivalent to (and takes precedence over) a scale of 0, so
    it's shown as _x0; global_scale shows as _x{value} when not 1.0 (the
    default, shown as nothing). When zero_out is set, the text prompt (and
    any interpolation settings) have no effect on the audio, so they're
    left out of the filename entirely — same treatment as an empty prompt.
    style_audio_name (if set) substitutes for text_prompt in that same
    "prompt slot" — it's an alternate *source* for the same style channel,
    not an independent one, so it's suppressed under zero_out exactly like
    a text prompt would be. A CSV-imported embedding has no time-window
    concept, so it's shown as just styleaudio-{name} with no mode/time
    suffix; an audio-derived one shows styleaudio-{name}-{mode}. midi_name
    and start_name (if any) are included regardless of zero_out, since
    MIDI notes/drums conditioning and the starting-point audio context are
    both independent channels from the style embedding that
    zero_out/global_scale/interpolation affect. The free-token choice is
    recorded too (only when midi_name is set), so runs with and without it
    don't collide under Skip-existing.

    start_duration and style_audio_duration are only meaningful for
    MRT2-Torch (MRT1's window is a fixed 10s, so callers always pass None
    for it there — omitted from the filename, so existing MRT1 filenames
    are unaffected) and are shown as a -d{value} suffix whenever set,
    unconditionally rather than only when non-default: unlike cfg_notes/
    cfg_drums/global_scale (secondary tuning knobs, omitted at their
    default to keep the common case readable), duration directly
    determines how much of the source audio actually gets used, so two
    jobs differing only in duration need genuinely different filenames —
    otherwise the second run's real, distinct output would be silently
    treated as a duplicate of the first under Skip-existing.
    """
    out = ""
    for skew in skews:
        skewstring = str(skew[1]) if skew[1] < 0 else "+" + str(skew[1])
        if skew[1] != 0:
            out += f"{skew[0]}{skewstring}_"

    if style_audio_name:
        if style_audio_source_type == "csv":
            prompt_a_display = f"styleaudio-{style_audio_name}"
        else:
            mode_token = {"head": "head", "tail": "tail"}.get(
                style_audio_mode, f"t{style_audio_time}")
            if style_audio_duration is not None:
                mode_token += f"-d{style_audio_duration}"
            prompt_a_display = f"styleaudio-{style_audio_name}-{mode_token}"
    else:
        prompt_a_display = text_prompt

    if zero_out == 1:
        pass  # represented by the _x0 suffix below instead of a text marker
    elif interpolate:
        prompt_a_str = prompt_a_display if prompt_a_display else "empty"
        prompt_b_str = prompt_b if prompt_b else "empty"
        out += f"{prompt_a_str}_x_{prompt_b_str}_a{alpha}"
    else:
        out += prompt_a_display

    if midi_name:
        out += f"_midi-{midi_name}"
        if midi_use_free_token:
            out += "_free"

    if start_name:
        mode_token = {"head": "head", "tail": "tail"}.get(start_mode, f"t{start_time}")
        if start_duration is not None:
            mode_token += f"-d{start_duration}"
        out += f"_start-{start_name}-{mode_token}"

    if mrt3:
        # MRT3-only tokens (mrt3 is None for every other version, so their
        # filenames are unchanged). Defaults are omitted to keep names short:
        # role masked, audio guidance 0.6, role guidance 3.6, 6 style levels,
        # mapper on with seed 0, encoder delay 0.
        if mrt3.get("input_path"):
            in_name = os.path.splitext(os.path.basename(mrt3["input_path"]))[0]
            out += f"_in-{in_name}"
            if mrt3.get("input_start"):
                out += f"-s{mrt3['input_start']}"
            if mrt3.get("input_duration") is not None:
                out += f"-d{mrt3['input_duration']}"
            # Encoder delay is always 0 now; only older saved surveys can
            # carry another value, which is still marked.
            if mrt3.get("encoder_delay", 0):
                out += f"_ed{mrt3['encoder_delay']}"
            if mrt3.get("cfg_audio", 0.6) != 0.6:
                out += f"_ca{mrt3['cfg_audio']}"
        for d, mg in (mrt3.get("pre_skews") or []):
            if mg != 0:
                out += f"_pre{d}" + (str(mg) if mg < 0 else "+" + str(mg))
        if float(mrt3.get("noise_scale", 1.0)) != 1.0:
            out += f"_nz{mrt3['noise_scale']}"
        role = mrt3.get("role", "masked")
        if role and role != "masked":
            out += "_r" + role.replace("+", "-")
            if mrt3.get("cfg_role", 3.6) != 3.6:
                out += f"_cr{mrt3['cfg_role']}"
        if mrt3.get("style_rvq_levels", 6) != 6:
            out += f"_sl{mrt3['style_rvq_levels']}"
        if mrt3.get("text_style", True):
            if not mrt3.get("use_mapper", True):
                out += "_nomap"
            elif mrt3.get("mapper_seed", 0):
                out += f"_ms{mrt3['mapper_seed']}"

    if tok:
        # Negative prompt and style-token edits (MRT1/MRT2/MRT3); absent
        # from jobs that use neither, so their names are unchanged.
        if tok.get("neg_prompt") is not None:
            out += aux_style_name("neg", tok.get("neg_source", "text"), tok["neg_prompt"])
            out += skew_list_name("nsk", tok.get("neg_skews"))
            if tok.get("neg_scale") is not None:
                out += f"_ns{tok['neg_scale']}"
        if tok.get("donor_prompt") is not None:
            out += (aux_style_name("don", tok.get("donor_source", "text"), tok["donor_prompt"])
                    + f"-L{format_level_spec(tok.get('donor_levels') or [])}")
            out += skew_list_name("dsk", tok.get("donor_skews"))
        if any(v is not None for v in (tok.get("token_string") or [])):
            out += f"_ts{format_token_string(tok['token_string'])}"
        if tok.get("edit_level"):
            val = tok.get("edit_value")
            out += f"_L{tok['edit_level']}v" + ("M" if val is None or val < 0 else str(val))
        if tok.get("mask_levels"):
            out += f"_mask{format_level_spec(tok['mask_levels'])}"

    # Divergence points: one tag per point, with its time and replacement
    # seed (absent otherwise, so other names are unchanged).
    out += divergence_name(diverge)

    out += f"_t{temperature}_k{topk}_g{guidance}_s{seed}_n{num_chunks}"
    if crossfade is not None and crossfade != 4:
        out += f"_f{crossfade}"
    if cfg_notes != 1.0:
        out += f"_cn{cfg_notes}"
    if cfg_drums != 1.0:
        out += f"_cd{cfg_drums}"
    if zero_out == 1:
        out += "_x0"
    elif global_scale != 1.0:
        out += f"_x{global_scale}"
    out += f"_{variant}"
    if version_tag == "MRT2-Torch":
        out += "_torch"
    if not deterministic:
        out += "_ND"
    out += ".wav"
    return out


_SKEW_TOKEN_RE = re.compile(r'^\s*(\d+)\s*([+-]\d+(?:\.\d+)?)\s*$')


def parse_skew_list(text: str) -> List[list]:
    """Parse a comma-separated multi-skew spec like
    '256+7, 573-12, 610+0.5, 644-0.25' into a list of [dimension, magnitude]
    pairs. This is deliberately separate from the single Dimension/Magnitude
    sweep controls above, so the two can be used independently or together.
    """
    tokens = [t for t in text.split(",") if t.strip() != ""]
    if not tokens:
        raise ValueError("Multi-skew list is empty.")
    pairs = []
    for tok in tokens:
        m = _SKEW_TOKEN_RE.match(tok)
        if not m:
            raise ValueError(
                f"Couldn't parse skew entry {tok.strip()!r}. Expected a form like "
                f"'256+7' or '573-12' (dimension immediately followed by a "
                f"signed magnitude)."
            )
        dim = int(m.group(1))
        mag = float(m.group(2))
        pairs.append([dim, mag])
    return pairs


def build_multi_skew_groups(pairs: List[list], mode: str, n: Optional[int] = None) -> List[list]:
    """Build the list of skew-groups to sweep over from a parsed multi-skew
    list, given the chosen combination mode:

      'concurrent' - a single group containing every parsed skew, applied
                     together in every job.
      'groups'     - every combination of exactly n skews from the list,
                     skipping any combination that would apply more than
                     one skew to the same embedding dimension.
    """
    if mode == "concurrent":
        return [[list(p) for p in pairs]]

    if mode == "groups":
        if n is None or n < 1:
            raise ValueError("Group size (n) must be a positive integer.")
        if n > len(pairs):
            raise ValueError(
                f"Group size (n={n}) is larger than the number of skew entries ({len(pairs)})."
            )
        groups = []
        for combo in itertools.combinations(pairs, n):
            dims = [d for d, _ in combo]
            if len(dims) != len(set(dims)):
                continue  # skip combos that would skew the same dimension twice
            groups.append([list(p) for p in combo])
        if not groups:
            raise ValueError(
                "No valid combinations of that group size (every combination would "
                "apply more than one skew to the same dimension)."
            )
        return groups

    raise ValueError(f"Unknown multi-skew mode: {mode}")


# =====================================================================
# MIDI conditioning (MRT2 only)
# =====================================================================
# Adapted from the user-supplied midi_to_mrt2.py. MRT2's generate() only
# accepts a single frame of notes/drums conditioning at a time, so MIDI-
# conditioned jobs use a frame-by-frame loop (frames=1, state threaded
# through) rather than the N-frame-per-call loop used otherwise. The
# style embedding (text prompt, skew, global scale, zero-out,
# interpolation) is an independent conditioning channel and is computed
# once per job exactly as in the non-MIDI path; only the notes/drums
# conditioning is frame-by-frame.

MIDI_FRAME_RATE = 25  # Hz, 40ms per frame — matches SpectroStream

MIDI_NOTE_MASKED = -1
MIDI_NOTE_OFF = 0
MIDI_NOTE_CONTINUATION = 1
MIDI_NOTE_ONSET = 2
MIDI_NOTE_FREE = 3  # model decides onset vs. continuation; looser sync

MIDI_DRUM_MASKED = -1
MIDI_DRUM_OFF = 0
MIDI_DRUM_ON = 1


def midi_to_frames(midi_path: str, duration: Optional[float] = None,
                    start_time: float = 0.0, onset_window_frames: int = 1,
                    use_free_token: bool = False) -> Tuple[List[list], List[list]]:
    """Convert a MIDI file to per-frame notes/drums conditioning lists for
    MagentaRT2System.generate(). Returns (frames_notes, frames_drums), each
    a list of num_frames entries (128 ints per frame for notes, 1 int per
    frame for drums).
    """
    try:
        import pretty_midi
    except ImportError as e:
        raise ImportError(
            "MIDI conditioning requires the 'pretty_midi' package. Install it "
            "with 'pip install pretty_midi' in this backend's virtualenv."
        ) from e

    pm = pretty_midi.PrettyMIDI(midi_path)
    end_time = (start_time + duration) if duration is not None else pm.get_end_time()
    num_frames = int(np.ceil((end_time - start_time) * MIDI_FRAME_RATE))
    if num_frames <= 0:
        raise ValueError(
            f"Computed 0 frames for {midi_path!r} — check duration/start_time."
        )

    notes_array = np.zeros((num_frames, 128), dtype=np.int32)
    drums_array = np.zeros((num_frames, 1), dtype=np.int32)
    sustain_token = MIDI_NOTE_FREE if use_free_token else MIDI_NOTE_CONTINUATION

    for instrument in pm.instruments:
        for note in instrument.notes:
            note_start = note.start - start_time
            note_end = note.end - start_time
            if note_end <= 0 or note_start >= (end_time - start_time):
                continue
            start_frame = max(0, int(note_start * MIDI_FRAME_RATE))
            end_frame = min(num_frames, int(np.ceil(note_end * MIDI_FRAME_RATE)))
            if instrument.is_drum:
                drums_array[start_frame:end_frame, 0] = MIDI_DRUM_ON
            else:
                pitch = note.pitch
                if not (0 <= pitch < 128):
                    continue
                onset_end = min(end_frame, start_frame + onset_window_frames)
                notes_array[start_frame:onset_end, pitch] = MIDI_NOTE_ONSET
                if onset_end < end_frame:
                    notes_array[onset_end:end_frame, pitch] = sustain_token

    return notes_array.tolist(), drums_array.tolist()


def list_files_with_extensions(path: str, mode: str, extensions: Tuple[str, ...],
                                kind: str = "file") -> List[str]:
    """Resolve a configured file source (single file or folder) into a
    concrete, ordered list of paths matching the given extensions — one
    sweep value per file when mode == 'folder'. Shared by the MIDI, audio,
    and CSV file-listing helpers below.
    """
    path = (path or "").strip()
    if not path:
        raise ValueError(f"{kind.capitalize()} path is empty. Choose a {kind} or a folder.")

    if mode == "single":
        if not os.path.isfile(path):
            raise ValueError(f"{kind.capitalize()} not found: {path}")
        if not path.lower().endswith(extensions):
            raise ValueError(f"Not a recognized {kind}: {path}")
        return [path]

    if mode == "folder":
        if not os.path.isdir(path):
            raise ValueError(f"Folder not found: {path}")
        files = sorted(
            os.path.join(path, f) for f in os.listdir(path)
            if f.lower().endswith(extensions)
        )
        if not files:
            raise ValueError(f"No recognized {kind}s found in folder: {path}")
        return files

    raise ValueError(f"Unknown source mode: {mode!r}")


def list_midi_files(path: str, mode: str) -> List[str]:
    """Resolve a configured MIDI source (single file or folder) into a
    concrete, ordered list of .mid/.midi file paths — one sweep value per
    file when mode == 'folder'.
    """
    return list_files_with_extensions(path, mode, (".mid", ".midi"), kind="MIDI file")


def parse_duration_string(text: str) -> Optional[float]:
    """Parse the Duration field: '' or 'full' -> None (whole file),
    otherwise a number of seconds."""
    text = (text or "").strip()
    if text == "" or text.lower() == "full":
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"Duration must be a number of seconds or 'full', got {text!r}.")


# Versions that share the MRT2-style feature set (cfg_notes/cfg_drums, MIDI
# conditioning, no crossfade): the original JAX MRT2 and the PyTorch/
# transformers port. MRT1 is the only version that behaves differently.
MRT2_LIKE_VERSIONS = {"MRT2", "MRT2-Torch"}


# =====================================================================
# Starting point (MRT1 and MRT2-Torch)
# =====================================================================
# MRT1: seeds the rolling audio context (state.context_tokens) from a slice
# of an existing audio file, so generation continues from that point rather
# than from silence — the same technique demonstrated in the user's own
# continuer.py / magenta_start_encoder.py scripts. Confirmed against the
# real magenta_rt (v1) source: context_tokens is a fixed-size
# (context_length_frames, decoder_codec_rvq_depth) int32 array — 250
# frames (10s @ 25Hz) x 16 RVQ channels for both the 'large' and 'base'
# checkpoints — ordered oldest-to-newest, with -1 marking
# masked/no-context positions. MRT2-Torch: seeds the model's KV cache via
# prefill_f() (magenta_rt/torch/modeling_magenta_rt2.py, community PyTorch
# port), teacher-forcing real SpectroStream tokens through the temporal
# transformer before generation starts — confirmed working via a
# standalone research script (mrt2_torch_prefill_probe.py) before being
# built into this tool; see encode_start_point_tokens_mrt2torch() below.
# There is still no known equivalent on the original JAX MRT2 backend.

AUDIO_FILE_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif", ".m4a")

# Internal mode keys <-> GUI display labels for the Starting Point dropdown.
START_POINT_MODE_LABELS = {
    "head": "Start of source",
    "tail": "End of source",
    "attime": "At custom time",
}
START_POINT_MODE_VALUES = {v: k for k, v in START_POINT_MODE_LABELS.items()}


def list_audio_files(path: str, mode: str) -> List[str]:
    """Resolve a configured audio source (single file or folder) into a
    concrete, ordered list of audio file paths — one sweep value per file
    when mode == 'folder'."""
    return list_files_with_extensions(path, mode, AUDIO_FILE_EXTENSIONS, kind="audio file")


def list_csv_files(path: str, mode: str) -> List[str]:
    """Resolve a configured CSV embedding source (single file or folder)
    into a concrete, ordered list of .csv file paths — one sweep value
    per file when mode == 'folder'."""
    return list_files_with_extensions(path, mode, (".csv",), kind="CSV file")


def load_style_csv_embedding(path: str) -> np.ndarray:
    """Load an arbitrary 768-value CSV file as a raw style embedding, fed
    directly into generation in place of model.embed_style() entirely —
    for externally computed or hand-crafted embeddings, the same "pass in
    a precomputed embedding directly" technique as the user's own
    continuer.py (np.load('megalovania_embedding.npy')), just from CSV
    instead of .npy. Accepts values laid out as a single row, a single
    column, or a full grid; non-numeric cells (e.g. a header row) are
    skipped automatically. Raises if the total count of numeric values
    found isn't exactly 768 (MusicCoCa's embedding dimensionality).
    """
    values = []
    with open(path, "r", newline="") as f:
        for row in csv.reader(f):
            for cell in row:
                cell = cell.strip()
                if not cell:
                    continue
                try:
                    values.append(float(cell))
                except ValueError:
                    continue  # skip header/non-numeric cells
    arr = np.asarray(values, dtype=np.float32)
    if arr.size != 768:
        raise ValueError(
            f"Expected exactly 768 numeric values in {path!r} for a style "
            f"embedding, found {arr.size}."
        )
    return arr


def compute_time_window(mode: str, custom_time: float, total_seconds: float,
                         window_length_seconds: float) -> Tuple[float, float]:
    """Shared head/tail/attime windowing logic, used by both the
    starting-point context-token encoder and the style-from-audio embedder
    — so a style embedding tethered to the starting point can compute the
    exact same window. Returns (window_start_s, window_end_s), both
    clamped to [0, total_seconds].
    """
    if mode == "head":
        window_start_s = 0.0
        window_end_s = min(window_length_seconds, total_seconds)
    elif mode == "tail":
        window_end_s = total_seconds
        window_start_s = max(0.0, window_end_s - window_length_seconds)
    elif mode == "attime":
        window_end_s = custom_time
        if window_end_s <= 0:
            raise ValueError(
                f"Custom time ({custom_time}s) is at or before the start of the "
                f"source audio."
            )
        if window_end_s > total_seconds:
            raise ValueError(
                f"Custom time ({custom_time}s) is beyond the source audio's length "
                f"({total_seconds:.2f}s)."
            )
        window_start_s = max(0.0, window_end_s - window_length_seconds)
    else:
        raise ValueError(f"Unknown windowing mode: {mode!r}")
    return window_start_s, window_end_s


def encode_start_point_tokens(model, source_path: str, mode: str,
                               custom_time: float) -> np.ndarray:
    """Encode a window of a source audio file into MRT1's context_tokens
    format: a (context_length_frames, decoder_codec_rvq_depth) int32 array,
    -1 = masked/no-context, oldest-to-newest. Dimensions are read from the
    live model's own config rather than hardcoded, in case a future
    checkpoint changes them.

      mode='head':   the first context_length_frames of the source.
      mode='tail':   the last context_length_frames of the source.
      mode='attime': the context_length_frames immediately preceding
                     custom_time (seconds) within the source.

    Only a small, bounded slice of the source is ever encoded — the target
    window plus a short margin on each side (clamped to the source's own
    bounds) — regardless of how long the source file is. Encoding an
    entire multi-minute source file in one forward pass was observed to
    exhaust memory and crash the whole process outright; the margin keeps
    any codec edge/boundary artifacts out of the region actually kept,
    without paying that cost. If the requested window (plus margin) still
    extends before the start of the source audio (a short source, or a
    custom_time near the start), the missing leading frames are left
    masked (-1) rather than erroring — the model simply gets less context
    to work with, same as its own default (fully unprimed) state.
    """
    from magenta_rt import audio as mrt_audio

    context_length_frames = model.config.context_length_frames
    rvq_depth = model.config.decoder_codec_rvq_depth
    frame_rate = model.config.codec_frame_rate
    context_length_seconds = context_length_frames / frame_rate
    margin_seconds = 2.0

    wav = mrt_audio.Waveform.from_file(source_path).as_stereo()
    total_seconds = wav.seconds
    if total_seconds <= 0:
        raise ValueError(f"No audio found in {source_path!r}.")

    # Work out the desired context window in TIME first, before encoding
    # anything, so we know exactly how much audio we actually need.
    window_start_s, window_end_s = compute_time_window(
        mode, custom_time, total_seconds, context_length_seconds)

    # Encode only the target window plus a short margin on each side
    # (clamped to the source's actual bounds) — never the whole file.
    encode_start_s = max(0.0, window_start_s - margin_seconds)
    encode_end_s = min(total_seconds, window_end_s + margin_seconds)
    start_sample = int(round(encode_start_s * wav.sample_rate))
    end_sample = int(round(encode_end_s * wav.sample_rate))
    clip = mrt_audio.Waveform(wav.samples[start_sample:end_sample], wav.sample_rate)

    tokens = np.asarray(model.codec.encode(clip))[:, :rvq_depth].astype(np.int32)

    # Trim the margin's tokens off both sides, keeping only the frames
    # corresponding to the actual target window.
    lead_in_frames = int(round((window_start_s - encode_start_s) * frame_rate))
    window_frames = int(round((window_end_s - window_start_s) * frame_rate))
    window_frames = max(0, min(window_frames, tokens.shape[0] - lead_in_frames))
    window = tokens[lead_in_frames:lead_in_frames + window_frames]

    out = np.full((context_length_frames, rvq_depth), -1, dtype=np.int32)
    if window.shape[0] > 0:
        out[context_length_frames - window.shape[0]:] = window
    return out


# ---------------------------------------------------------------------
# Composite: the source running into its continuation, as one file
# ---------------------------------------------------------------------
# The source is cut where the continuation takes over (its end, or the
# custom time) and joined to the result. Butting the two files together
# would click or dip: the model's audio starts from a cold decoder, and the
# codec's rendering of the source differs slightly from the source itself.
# So a short "join" is decoded in one go from the last seed tokens plus the
# first generated tokens, which carries the sound across the seam. The
# source fades into the join while both are playing the same music, and the
# join hands over to the normal result once the two are the same audio.

COMPOSITE_SR = 48000
COMPOSITE_FRAME = 1920           # samples per codec frame (40 ms)
COMPOSITE_SEED_FRAMES = 40       # seed frames decoded ahead of the seam
COMPOSITE_NEW_FRAMES = 25        # generated frames decoded after it
COMPOSITE_WARM_FRAMES = 16       # start of the join left unused (decoder warm-up)
COMPOSITE_FADE_S = 0.5           # source -> join


def load_composite_source(path: str) -> np.ndarray:
    """The whole source file as [N, 2] float32 at 48 kHz. Resampled in
    one-minute blocks with a second of margin each side, so long files
    don't need one huge FFT."""
    import soundfile as sf
    wav, sr = sf.read(path, always_2d=True, dtype="float32")
    wav = np.repeat(wav, 2, axis=1) if wav.shape[1] == 1 else wav[:, :2]
    if sr == COMPOSITE_SR:
        return wav
    n_out = int(round(len(wav) * COMPOSITE_SR / sr))
    secs = int(np.ceil(len(wav) / sr))
    padded = np.zeros(((secs + 2) * sr, 2), np.float32)
    padded[sr:sr + len(wav)] = wav
    blocks = []
    for a in range(0, secs, 60):
        b = min(secs, a + 60)
        out = _resample_audio_fft(padded[a * sr:(b + 2) * sr], sr, COMPOSITE_SR)
        blocks.append(out[COMPOSITE_SR:COMPOSITE_SR * (1 + b - a)])
    return np.concatenate(blocks)[:n_out]


def start_point_seam_seconds(mode: str, custom_time: float, total_seconds: float,
                             window_length_seconds: float) -> float:
    """Where in the source the seed tokens end, allowing for the encoders
    rounding the window to whole 40 ms frames."""
    ws, we = compute_time_window(mode, custom_time, total_seconds, window_length_seconds)
    enc = max(0.0, ws - 2.0)
    return enc + (int(round((ws - enc) * 25)) + int(round((we - ws) * 25))) / 25.0


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    d = float(np.sqrt(np.sum(a * a, dtype=np.float64) * np.sum(b * b, dtype=np.float64)))
    return float(np.sum(a * b, dtype=np.float64)) / d if d > 1e-9 else 0.0


def _blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Crossfade a into b at constant loudness, whether they are the same
    sound (equal gain) or unrelated ones (equal power)."""
    x = (np.arange(len(a), dtype=np.float32)[:, None] + 0.5) / max(1, len(a)) * (np.pi / 2)
    ga, gb = np.cos(x), np.sin(x)
    return (a * ga + b * gb) / np.sqrt(1.0 + 2.0 * ga * gb * max(0.0, _corr(a, b)))


def _slice_padded(x: np.ndarray, a: int, b: int) -> np.ndarray:
    """x[a:b], with silence wherever that runs outside x."""
    out = np.zeros((b - a, x.shape[1]), np.float32)
    lo, hi = max(a, 0), min(b, len(x))
    if hi > lo:
        out[lo - a:hi - a] = x[lo:hi]
    return out


def _find_lag(ref: np.ndarray, src: np.ndarray, at: int, max_lag: int = 2880) -> int:
    """Shift (samples, within 60 ms) that best lines src[at:] up with ref;
    0 if they don't match clearly. Of near-equal matches, the smallest."""
    r = ref.mean(axis=1).astype(np.float64)
    w = _slice_padded(src, at - max_lag, at + len(ref) + max_lag).mean(axis=1).astype(np.float64)
    n = 1 << int(np.ceil(np.log2(len(w) + len(r))))
    xc = np.fft.irfft(np.fft.rfft(w, n) * np.conj(np.fft.rfft(r, n)), n)[:2 * max_lag + 1]
    cs = np.concatenate([[0.0], np.cumsum(w * w)])
    energy = cs[len(r):len(r) + 2 * max_lag + 1] - cs[:2 * max_lag + 1]
    c = xc / np.sqrt(np.maximum(energy * np.sum(r * r), 1e-12))
    if c.max() < 0.5:
        return 0
    near = np.flatnonzero(c >= c.max() - 0.01) - max_lag
    return int(near[np.argmin(np.abs(near))])


def build_composite(source: np.ndarray, seam_seconds: float, result: np.ndarray,
                    result_lead: int = 0, join: Optional[np.ndarray] = None,
                    join_seed: int = 0, gain: float = 1.0) -> Tuple[np.ndarray, str]:
    """Source up to seam_seconds, then the result. All audio is [N, 2] at
    48 kHz. result_lead: samples at the start of the result that come before
    the first generated frame. join: decoded audio across the seam, whose
    sample join_seed is the seam. gain: the level the model writes its
    output at, relative to the source; undone here so the levels match.
    Returns (audio, note for the log)."""
    F = COMPOSITE_FRAME
    source = np.asarray(source, np.float32)
    seam = int(round(seam_seconds * COMPOSITE_SR))
    cont = np.asarray(result, np.float32)[result_lead:]
    out = None
    if join is not None:
        join = np.asarray(join, np.float32)
        # Hand the join over to the result late enough for the result's cold
        # start to have passed, clear of the join's own end.
        sw = min(20 * F, len(join) - join_seed - F, len(cont))
        warm = min(COMPOSITE_WARM_FRAMES * F, join_seed // 2)
        fade = min(int(COMPOSITE_FADE_S * COMPOSITE_SR), join_seed - warm - F, seam - F)
        if sw >= 8 * F and fade >= F:
            a, b = join[join_seed + sw - 5 * F:join_seed + sw], cont[sw - 5 * F:sw]
            quiet = max(float(np.abs(a).max()), float(np.abs(b).max())) < 1e-3
            if quiet or _corr(a, b) > 0.9:
                if not quiet:
                    gain = float(np.sum(a * b, dtype=np.float64) / np.sum(a * a, dtype=np.float64))
                cont = cont / gain
                x = 2 * F
                body = np.concatenate([join[:join_seed + sw - x],
                                       _blend(join[join_seed + sw - x:join_seed + sw],
                                              cont[sw - x:sw]),
                                       cont[sw:]])
                q = join_seed - F - fade          # fade start, in the join
                lag = _find_lag(join[warm:join_seed], source, seam - (join_seed - warm))
                p = max(0, seam + lag - F - fade)  # the same moment in the source
                out = np.concatenate([source[:p],
                                      _blend(_slice_padded(source, p, p + fade), body[q:q + fade]),
                                      body[q + fade:]])
                note = (f"continuation starts at {(p + fade + F) / COMPOSITE_SR:.2f}s, "
                        f"with a {fade / COMPOSITE_SR:.2f}s fade leading up to it")
    if out is None:
        # No usable join: a plain short crossfade at the seam.
        cont = cont / gain
        more = len(source) - seam >= 2 * F
        f = min(F if more else F // 4, len(cont))
        at = seam if more else max(0, min(seam, len(source)) - f)
        out = np.concatenate([source[:at], _blend(_slice_padded(source, at, at + f), cont[:f]),
                              cont[f:]])
        note = f"plain {f / COMPOSITE_SR * 1000:.0f} ms crossfade at {at / COMPOSITE_SR:.2f}s"
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.999:
        out = out * (0.999 / peak)
        note += f"; scaled by {0.999 / peak:.2f} to avoid clipping"
    return out.astype(np.float32), note


def load_style_audio_slice(model, source_path: str, mode: str, custom_time: float,
                            duration_seconds: Optional[float]):
    """Load a bounded slice of a source audio file as an audio.Waveform, for
    use as an audio-derived style embedding source. model.embed_style()
    accepts a Waveform interchangeably with text and pools it into a
    single embedding in the same 768-dim space — confirmed against the
    real MRT1 source: MusicCoCa.embed() dispatches on input type and both
    text and audio land in "a common embedding space" (its own docstring).
    compute_style_embedding() therefore needs no changes at all to accept
    this in place of a text prompt.

    Only a bounded slice is ever loaded/embedded — never the whole file —
    since the underlying embed_batch_audio() batches every hop-window
    across its *entire* input into one forward pass, which hits the same
    unbounded-memory crash risk as encoding a whole file for the starting
    point did.

    duration_seconds=None resolves to MRT1's own context length (10s),
    matching the starting point's window length — used when tethering.
    """
    from magenta_rt import audio as mrt_audio

    if duration_seconds is None:
        duration_seconds = model.config.context_length_frames / model.config.codec_frame_rate

    wav = mrt_audio.Waveform.from_file(source_path).as_stereo()
    total_seconds = wav.seconds
    if total_seconds <= 0:
        raise ValueError(f"No audio found in {source_path!r}.")

    window_start_s, window_end_s = compute_time_window(
        mode, custom_time, total_seconds, duration_seconds)
    start_sample = int(round(window_start_s * wav.sample_rate))
    end_sample = int(round(window_end_s * wav.sample_rate))
    if end_sample <= start_sample:
        raise ValueError(
            "Computed an empty style-audio window; check the source audio and settings."
        )
    return mrt_audio.Waveform(wav.samples[start_sample:end_sample], wav.sample_rate)


def _to_numpy(x) -> np.ndarray:
    """Coerce a numpy array or torch tensor to a numpy array, via duck typing
    so this file never needs a hard `import torch` at module scope."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def _to_numpy_embedding(x) -> np.ndarray:
    """Coerce an embedding-like object to a flat float32 1D numpy array."""
    return _to_numpy(x).reshape(-1).astype(np.float32)


def _to_int_tokens(x) -> np.ndarray:
    """Coerce a style-token object to a flat int64 numpy array (the form
    MRT2-Torch's generate() expects for pre-tokenized style input)."""
    return _to_numpy(x).reshape(-1).astype(np.int64)


def _to_numpy_wav(x) -> np.ndarray:
    """Coerce a generated audio chunk to a float32 [samples, channels]
    numpy array, squeezing a leading batch dimension if present."""
    arr = _to_numpy(x).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


class _ProcessorStyleAdapter:
    """Wraps an MRT2-Torch model's `.processor` so the shared
    compute_style_embedding() helper (written against the JAX
    embed_style() interface) can be reused unchanged. Forwards whatever
    it's given straight to processor.embed(), which itself dispatches on
    type: str -> text tower; a (samples, sample_rate) tuple (see
    load_style_audio_slice_mrt2torch()) -> audio tower.
    """

    def __init__(self, processor):
        self._processor = processor

    def embed_style(self, prompt) -> np.ndarray:
        return _to_numpy_embedding(self._processor.embed(prompt))


# =====================================================================
# Style tokens: negative prompt and direct token editing (MRT1/MRT2/MRT3)
# =====================================================================

# How many style (MusicCoCa RVQ) tokens each version feeds its model. MRT1
# uses the first 6 of MusicCoCa's 12 levels; MRT2 and MRT3 take all 12
# (MRT3 then masks the levels above its Style RVQ levels setting).
STYLE_TOKEN_LEVELS = {"MRT1": 6, "MRT2": 12, "MRT3": 12}
STYLE_TOKEN_CODEBOOK = 1024  # values per level: 0-1023

# Constant names that turn on the depthformer's built-in (but otherwise
# unused) logit-space classifier-free guidance in MRT2 2.0.2 and MRT3 3.0.0:
# logits = cond + scale * (cond - negative), with the negative branch run
# as a second batch row. The suffix ("style") is just a label.
NEG_CFG_SCALE_KEY = "classifier_free_guidance_scale_style"
NEG_CFG_NEGATIVE_KEY = "classifier_free_guidance_negative_style"


def parse_level_spec(text, max_level: int) -> List[int]:
    """Parse a style-level spec into a sorted list of 1-based levels:
    '4-6' -> [4, 5, 6]; '1+3+5' -> [1, 3, 5]; '1-2+6' -> [1, 2, 6];
    '' or 'none' -> []."""
    s = str(text or "").strip().lower()
    if s in ("", "none"):
        return []
    levels = set()
    for part in s.split("+"):
        part = part.strip()
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        try:
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if a > b:
                    raise ValueError
                rng = range(a, b + 1)
            else:
                rng = [int(part)]
        except ValueError:
            raise ValueError(f"Can't read style levels {text!r}: use e.g. '4-6', '1+3' or "
                             f"'1-2+6'.")
        for lv in rng:
            if not 1 <= lv <= max_level:
                raise ValueError(f"Style level {lv} is out of range: this version has "
                                 f"levels 1-{max_level}.")
            levels.add(lv)
    return sorted(levels)


def format_level_spec(levels) -> str:
    """[1, 2, 3, 5] -> '1-3+5' (for filenames and the log)."""
    levels = sorted(set(int(x) for x in levels))
    runs, i = [], 0
    while i < len(levels):
        j = i
        while j + 1 < len(levels) and levels[j + 1] == levels[j] + 1:
            j += 1
        runs.append(str(levels[i]) if i == j else f"{levels[i]}-{levels[j]}")
        i = j + 1
    return "+".join(runs)


_NEIGHBOUR_RE = re.compile(r"n(\d+)$")


def _neighbour_entry(q: str):
    """'n3' -> 'n3' (the level's own token's 3rd-nearest token), else None."""
    m = _NEIGHBOUR_RE.match(q)
    if not m:
        return None
    k = int(m.group(1))
    if not 1 <= k < STYLE_TOKEN_CODEBOOK:
        raise ValueError(f"Neighbour n{k} is out of range n1-n{STYLE_TOKEN_CODEBOOK - 1}.")
    return f"n{k}"


def token_entry_text(v) -> str:
    """One token-string entry for display: *, M, a number or nK."""
    if v is None:
        return "*"
    if isinstance(v, str):
        return v
    return "M" if v < 0 else str(v)


def resolve_token_entry(v, level: int, current: int, resolve=None) -> int:
    """A token-string entry as a token: a number as is, or nK as the k-th
    nearest token to `current` (the level's own token) at that level."""
    if isinstance(v, str):
        if resolve is None:
            raise ValueError(f"'{v}' (a neighbour token) needs the style model's codebooks.")
        return int(resolve(level, int(current), int(v[1:])))
    return int(v)


def parse_token_string(text, n_levels: int, allow_keep: bool = True) -> List[Optional[int]]:
    """Parse a style-token string such as '119 3 928 666 1 15 M M M M M M'
    into a list of n_levels entries: an int 0-1023, -1 for masked ('M' or
    -1), or None for '*' (keep the existing value; only if allow_keep).
    Entries are separated by spaces (commas separate list items in a
    sweep). 'nK' stands for the K-th nearest token to the level's own token
    (kept as the string 'nK' until the tokens are known). A shorter string
    leaves the remaining levels as '*' (or masked when allow_keep is False)."""
    parts = str(text or "").replace(";", " ").split()
    if not parts:
        raise ValueError("The style-token string is empty.")
    if len(parts) > n_levels:
        raise ValueError(f"Style-token string {text!r} has {len(parts)} entries; this "
                         f"version has {n_levels} levels.")
    out = []
    for p in parts:
        q = p.strip().lower()
        if q == "*":
            if not allow_keep:
                raise ValueError(f"'*' (keep) isn't meaningful in {text!r}; give every "
                                 f"level a value or M.")
            out.append(None)
        elif q in ("m", "-1"):
            out.append(-1)
        elif _neighbour_entry(q):
            out.append(_neighbour_entry(q))
        else:
            try:
                v = int(q)
            except ValueError:
                raise ValueError(f"Can't read style token {p!r} in {text!r}: use 0-"
                                 f"{STYLE_TOKEN_CODEBOOK - 1}, M (mask), * (keep) or nK "
                                 "(K-th nearest token).")
            if not 0 <= v < STYLE_TOKEN_CODEBOOK:
                raise ValueError(f"Style token {v} in {text!r} is out of range 0-"
                                 f"{STYLE_TOKEN_CODEBOOK - 1}.")
            out.append(v)
    fill = None if allow_keep else -1
    return out + [fill] * (n_levels - len(out))


def level_sweep_values(spec: dict) -> List[Optional[int]]:
    """Values for one level of the per-level token sweep: '*' (keep, None),
    'M' or -1 (mask), 0-1023, 'nK' (the level's own token's K-th nearest
    token) or '~K' (the own token plus its K nearest: *, n1 ... nK), as a
    fixed value, a list ('0, 512, M') or a numeric range."""
    if spec.get("mode") == "range":
        vals = generate_values(**spec, val_type=int)
    else:
        vals = generate_values(**spec, val_type=str, allow_empty_fixed=True)
    out = []
    for v in vals:
        q = str(v).strip().lower()
        if q.startswith("~"):
            try:
                k = int(q[1:])
            except ValueError:
                raise ValueError(f"Can't read {v!r}: write ~2 for the own token and its 2 "
                                 "nearest tokens.")
            if not 1 <= k < STYLE_TOKEN_CODEBOOK:
                raise ValueError(f"{v!r}: the number of neighbours must be 1-1023.")
            for x in [None] + [f"n{j}" for j in range(1, k + 1)]:
                if x not in out:
                    out.append(x)
            continue
        if q in ("", "*"):
            x = None
        elif q in ("m", "-1"):
            x = -1
        elif _neighbour_entry(q):
            x = _neighbour_entry(q)
        else:
            try:
                x = int(q)
            except ValueError:
                raise ValueError(f"Can't read token value {v!r}: use 0-"
                                 f"{STYLE_TOKEN_CODEBOOK - 1}, M (mask), * (keep), nK "
                                 "(K-th nearest token) or ~K (own token + K nearest).")
            if not 0 <= x < STYLE_TOKEN_CODEBOOK:
                raise ValueError(f"Token value {x} is out of range 0-{STYLE_TOKEN_CODEBOOK - 1}.")
        if x not in out:
            out.append(x)
    return out


def level_sweep_token_strings(level_specs: List[dict], n_levels: int,
                              mode: str = "combinations",
                              include_unchanged: bool = True) -> List[List[Optional[int]]]:
    """Token strings for the per-level sweep. A level with a single value
    (* , M or one number) is fixed and applies to every job. 'combinations':
    every combination of the swept levels' values. 'one_at_a_time': each
    swept level's values in turn, with the other swept levels left as they
    are (*), which keeps a wide survey of single levels manageable (12
    levels x 1024 values = 12,288 jobs rather than 1024^12).
    include_unchanged=False leaves out the job in which every swept level
    keeps its own token (*), e.g. when sweeping ~2 and the unaltered clip
    already exists."""
    per_level = [level_sweep_values(sp) for sp in level_specs[:n_levels]]
    per_level += [[None]] * (n_levels - len(per_level))
    if not include_unchanged:
        swept = [i for i, vals in enumerate(per_level) if len(vals) > 1]
        if swept:
            grid = level_sweep_token_strings(level_specs, n_levels, mode, True)
            return [g for g in grid if any(g[i] is not None for i in swept)]
    if mode == "one_at_a_time":
        fixed = [vals[0] if len(vals) == 1 else None for vals in per_level]
        out = []
        for i, vals in enumerate(per_level):
            if len(vals) < 2:
                continue
            for v in vals:
                ts = list(fixed)
                ts[i] = v
                if ts not in out:
                    out.append(ts)
        return out or [fixed]
    return [list(c) for c in itertools.product(*per_level)]


def format_token_string(tokens) -> str:
    """For filenames: only the set levels, e.g. [None, None, 500, -1] ->
    '3v500+4vM'."""
    return "+".join(f"{i + 1}v" + token_entry_text(v)
                    for i, v in enumerate(tokens) if v is not None)


AUX_STYLE_SOURCES = ("text", "tokens", "file", "unskewed")
AUX_STYLE_SOURCE_LABELS = {"text": "text prompt", "tokens": "token string",
                           "file": "audio/CSV file", "unskewed": "unskewed positive"}


def aux_style_name(prefix: str, source: str, value) -> str:
    """Filename token for a negative ('neg') or donor ('don') style."""
    if source == "tokens":
        if not isinstance(value, list):
            value = parse_token_string(value, STYLE_TOKEN_LEVELS["MRT2"])
        return f"_{prefix}tok-{format_token_string(value)}"
    if source == "file":
        return f"_{prefix}file-{os.path.splitext(os.path.basename(str(value)))[0]}"
    if source == "unskewed":
        return f"_{prefix}unsk"
    return f"_{prefix}-{value or 'empty'}"


def describe_aux_style(tok: dict, which: str) -> str:
    """For the log: e.g. "text prompt 'noise' + skews 256+20"."""
    src = tok.get(f"{which}_source", "text")
    val = tok.get(f"{which}_prompt")
    out = AUX_STYLE_SOURCE_LABELS.get(src, src)
    if src == "tokens":
        out += f" '{val}'"
    elif src != "unskewed":
        out += f" {val!r}"
    sk = tok.get(f"{which}_skews") or []
    if sk:
        out += " + skews " + ", ".join(f"{d}{'+' if m >= 0 else ''}{m}" for d, m in sk)
    return out


def skew_list_name(prefix: str, skews) -> str:
    return "".join(f"_{prefix}{d}" + (str(m) if m < 0 else "+" + str(m))
                   for d, m in (skews or []) if m != 0)


def style_tokens_active(tok: Optional[dict]) -> bool:
    """True if a job's 'tok' settings change anything."""
    if not tok:
        return False
    return tok.get("neg_prompt") is not None or style_token_edits_active(tok)


def style_token_edits_active(tok: Optional[dict]) -> bool:
    """True if a job edits the (positive) style tokens themselves."""
    if not tok:
        return False
    return (bool(tok.get("edit_level")) or bool(tok.get("mask_levels"))
            or tok.get("donor_prompt") is not None
            or any(v is not None for v in (tok.get("token_string") or [])))


def apply_style_token_edits(tokens, tok: dict, donor_tokens=None, resolve=None) -> List[int]:
    """Apply a job's token edits to a list of style tokens (-1 = masked),
    in this order: copy the donor's levels, apply the token string (its '*'
    entries keep what's there), set the one edited level, then mask levels.
    Levels are 1-based."""
    t = [int(x) for x in tokens]
    if tok.get("donor_prompt") is not None:
        for lv in tok.get("donor_levels") or []:
            t[lv - 1] = int(donor_tokens[lv - 1])
    for i, v in enumerate(tok.get("token_string") or []):
        if v is not None and i < len(t):
            t[i] = resolve_token_entry(v, i + 1, t[i], resolve)
    if tok.get("edit_level"):
        t[int(tok["edit_level"]) - 1] = int(tok["edit_value"])
    for lv in tok.get("mask_levels") or []:
        t[lv - 1] = -1
    return t


def describe_style_tokens(tokens) -> str:
    return " ".join("M" if int(x) < 0 else str(int(x)) for x in tokens)


def neg_guided_generate(system, block, constants, neg_block, neg_scale: float, frames: int,
                        state, sl, audio_mod):
    """Run `frames` streaming steps of a MagentaRT2System/MagentaRTSystem
    with an explicit negative conditioning block, using the depthformer's
    logit-space guidance: logits = cond + neg_scale * (cond - neg). The
    negative branch doubles the batch, so it needs its own initial state
    (made here when state is None) and its own compiled step (compiled on
    first use, and again after each reseed). Returns (waveform, state),
    like the systems' own generate(). Verified on small random-weight
    MRT2 2.0.2 and MRT3 3.0.0 models: a negative identical to the positive,
    or a scale of 0, reproduces the ordinary output exactly."""
    import jax
    import jax.numpy as jnp
    consts = dict(constants)
    consts[NEG_CFG_SCALE_KEY] = jnp.array([float(neg_scale)], jnp.float32)
    consts[NEG_CFG_NEGATIVE_KEY] = neg_block
    if state is None:
        state = system._jit_init_state(
            system._params, {NEG_CFG_SCALE_KEY: jnp.array([1.0], jnp.float32)})
    if getattr(system, "_jit_streaming_step_neg", None) is None:
        system._jit_streaming_step_neg = system._raw_streaming_step.lower(
            system._params, block, consts, state).compile()
    results = []
    for _ in range(frames):
        out, state, _ = system._jit_streaming_step_neg(system._params, block, consts, state)
        results.append(out)
    samples = sl.Sequence.concatenate_sequences(results).values[0]
    samples = jax.device_get(samples).astype(np.int16)
    return audio_mod.Waveform(samples.astype(np.float32) / 32768.0,
                              sample_rate=system._sample_rate), state


# =====================================================================
# Divergence points: replace the sampling seed partway through a clip
# =====================================================================

DIVERGE_MAX_SEED = 2**31 - 1


def replace_sampler_rng(state, seed: int):
    """Return a copy of an MRT2 (JAX) / MRT3 streaming state whose sampling
    random key is replaced by one made from `seed`. Everything else in the
    state (the music generated so far, the step count) is kept, so the
    clip carries on from where it is but samples differently from here on.
    The key lives at state[0][2][0] (the depthformer sampler's decoder
    state: rng, sos frame, temporal state, step), shaped (batch, key) or,
    with a negative prompt, (batch, 2, key). Row 0 is the one an ordinary
    run uses, so a negative prompt identical to the positive still matches
    the ordinary output after a divergence."""
    import jax
    import jax.numpy as jnp
    try:
        sampler = state[0]
        enc, prev, dec, countdown = sampler
        rng = dec[0]
        shape, dtype = tuple(rng.shape), rng.dtype
    except Exception as e:
        raise RuntimeError(
            "Divergence points: this model's sampler state isn't laid out as expected "
            f"(couldn't find its random key: {e}). This MaRTiNE version was written "
            "against magenta-rt 2.0.2 and 3.0.0.") from e
    if dtype != jnp.uint32 or len(shape) not in (2, 3):
        raise RuntimeError(f"Divergence points: unexpected sampler key {shape} {dtype}.")
    base = jax.random.PRNGKey(int(seed))
    if base.shape[-1] != shape[-1]:
        raise RuntimeError(
            f"Divergence points: the sampler key has length {shape[-1]} but a new key has "
            f"length {base.shape[-1]} (a different JAX PRNG implementation?).")
    b = shape[0]
    if len(shape) == 2:
        new = jax.random.split(base, b)
    else:
        rows = [jax.random.split(base if m == 0 else jax.random.fold_in(base, m), b)
                for m in range(shape[1])]
        new = jnp.stack(rows, axis=1)
    new = jnp.asarray(new, dtype).reshape(shape)
    dec = (new,) + tuple(dec[1:])
    return ((enc, prev, dec, countdown),) + tuple(state[1:])


def copy_jax_state(state):
    """A copy of a JAX state that survives the original being donated to
    the next streaming step."""
    import jax
    import jax.numpy as jnp
    return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), state)


def divergence_chunk_seconds(version: str, extra: Optional[dict]) -> float:
    """Length of one chunk, which divergence times are rounded down to."""
    if version == "MRT1":
        return 2.0
    fpc = int((extra or {}).get("frames_per_chunk", 50))
    return fpc / 25.0


def divergence_points(cfg) -> List[Tuple[float, List[int]]]:
    """The survey's divergence points as (time rounded down to its chunk
    start, replacement seeds), in time order. Empty when turned off."""
    d = getattr(cfg, "divergence", None) or {}
    if not d:
        return []
    if cfg.version not in ("MRT1", "MRT2", "MRT3"):
        raise ValueError("Divergence points work on MRT1, MRT2 and MRT3, not MRT2-Torch — "
                         "turn them off or switch version.")
    chunk = divergence_chunk_seconds(cfg.version, cfg.extra)
    points, seen = [], {}
    for p in d.get("points") or []:
        text = str(p.get("time", "")).strip()
        if not text:
            continue
        try:
            t = float(text)
        except ValueError:
            raise ValueError(f"Divergence time '{text}' isn't a number of seconds.")
        if t < 0:
            raise ValueError(f"Divergence time {text} is negative.")
        t_round = round(math.floor(t / chunk + 1e-9) * chunk, 6)
        if t_round in seen:
            raise ValueError(f"Divergence times {seen[t_round]} and {text} both fall in the "
                             f"chunk starting at {t_round:g}s (chunks are {chunk:g}s long); "
                             "use one point per chunk.")
        seen[t_round] = text
        try:
            seeds = generate_values(**p["seed_spec"], val_type=int)
        except ValueError as e:
            raise ValueError(f"Divergence at {text}s, replacement seeds: {e}")
        uniq = []
        for s in seeds:
            if not 0 <= s <= DIVERGE_MAX_SEED:
                raise ValueError(f"Replacement seed {s} is out of range (0 to {DIVERGE_MAX_SEED}).")
            if s not in uniq:
                uniq.append(s)
        points.append((t_round, uniq))
    if not points:
        raise ValueError("Divergence points are turned on, but no point has a time.")
    return sorted(points)


def divergence_name(diverge) -> str:
    """Filename tag: _dv{time}r{seed} per point."""
    return "".join(f"_dv{float(t):g}r{int(s)}" for t, s in (diverge or []))


def describe_divergence(diverge) -> str:
    return "; ".join(f"{float(t):g}s->seed {int(s)}" for t, s in (diverge or []))


def run_divergent_units(n_units: int, gen_unit, unit_of_time, diverge, reseed_state,
                        copy_state, cache_owner=None, cache_key=None, cache_time=None,
                        log=None, tag="", state=None):
    """Run a clip's generation loop, unit by unit (a chunk, or one frame for
    MIDI/input-audio jobs), replacing the sampling seed at each divergence
    point. gen_unit(i, state) -> (audio, state); unit_of_time(t) -> unit
    index; reseed_state(state, seed) -> state. Returns the list of audio
    pieces.

    Every variant of a job shares the opening up to the survey's first
    divergence point (cache_time), so the state and audio there are kept on
    cache_owner and reused by the next job with the same settings (cache_key),
    which then only generates from that point on. `state` is the state to
    start from (None for the JAX models, which make their own)."""
    dv = {}
    for t, s in diverge or []:
        u = unit_of_time(float(t))
        if u >= n_units:
            if log:
                log(f"[{tag}] Divergence at {float(t):g}s is past the end of this clip; ignored.")
            continue
        dv[u] = int(s)
    cache_unit = None
    if cache_key is not None and cache_time is not None:
        cache_unit = unit_of_time(float(cache_time))
        if not 0 < cache_unit < n_units or any(u < cache_unit for u in dv):
            cache_unit = None  # (the opening differs if a point comes before it)
    pieces, start = [], 0
    if cache_unit is not None:
        c = getattr(cache_owner, "_dv_cache", None)
        if c is not None and c[0] == cache_key and c[1] == cache_unit:
            pieces = list(c[2])
            state = copy_state(c[3])
            start = cache_unit
            if log:
                log(f"[{tag}] Reusing the shared opening up to {float(cache_time):g}s.")
    for i in range(start, n_units):
        if cache_unit is not None and i == cache_unit and start != cache_unit:
            cache_owner._dv_cache = (cache_key, cache_unit, list(pieces), copy_state(state))
        if i in dv:
            state = reseed_state(state, dv[i])
        audio_piece, state = gen_unit(i, state)
        pieces.append(audio_piece)
    return pieces


# ---------------------------------------------------------------------
# Style-token neighbours: how close codewords are within a level
# ---------------------------------------------------------------------
# Each level of the style tokens has its own codebook of 1024 vectors in
# the style embedding's 768-dim space (residual vector quantization: level
# 1 picks the codeword nearest the embedding, level 2 the codeword nearest
# what's left over, and so on; the embedding is roughly the sum of the
# chosen codewords). Two tokens at the same level are "near" when their
# codewords are: distances here are Euclidean, the measure the quantizer
# itself uses to pick tokens.

_CODEBOOK_CACHE = {}


def style_codebooks(version: str, style_model) -> np.ndarray:
    """The style model's RVQ codebooks, (levels, 1024, 768). MRT1's MusicCoCa
    has them as an array; MRT2/MRT3's quantizer is a TFLite model whose
    distance step holds -2 x each codebook (tensors 'mul', 'mul_1' ...
    'mul_11'). Checked by re-tokenizing random embeddings with them, so a
    model laid out differently gives a clear error, not wrong neighbours."""
    key = (version, id(style_model))
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]
    if version == "MRT1":
        cb = np.asarray(style_model.rvq_codebooks, dtype=np.float32)
    elif version in ("MRT2", "MRT3"):
        q = style_model._quantizer
        tensors = {t["name"]: t for t in q.get_tensor_details()}
        names = ["mul"] + [f"mul_{k}" for k in range(1, 12)]
        missing = [n for n in names if n not in tensors]
        if missing:
            raise RuntimeError("Couldn't find the style codebooks in this version's quantizer "
                               f"(no tensors {', '.join(missing[:3])}...).")
        cb = np.stack([-0.5 * np.asarray(q.get_tensor(tensors[n]["index"]), np.float32)
                       for n in names])
    else:
        raise ValueError(f"Token neighbours aren't available for {version}.")
    if cb.ndim != 3 or cb.shape[1] != STYLE_TOKEN_CODEBOOK:
        raise RuntimeError(f"Unexpected style codebook shape {cb.shape}.")
    # Check: RVQ with these codebooks must give the model's own tokens.
    rng = np.random.default_rng(1234)
    n_check = min(cb.shape[0], STYLE_TOKEN_LEVELS.get(version, 12))
    for _ in range(12):
        e = rng.normal(size=cb.shape[2]).astype(np.float32)
        e /= np.linalg.norm(e)
        if version == "MRT1":
            e *= 28.0  # MRT1's MusicCoCa embeddings aren't normalized (norm ~28)
        want = [int(x) for x in np.asarray(style_model.tokenize(e)).reshape(-1)][:n_check]
        r, got = e.astype(np.float64), []
        for k in range(n_check):
            i = int(np.argmin(((r - cb[k]) ** 2).sum(axis=1)))
            got.append(i)
            r = r - cb[k][i]
        if got != want:
            raise RuntimeError("The style codebooks read from the model don't reproduce its "
                               "tokens, so neighbours can't be trusted for this version.")
    _CODEBOOK_CACHE[key] = cb
    return cb


class TokenNeighbours:
    """Distances between the codewords of each level."""

    def __init__(self, codebooks: np.ndarray):
        self.cb = np.asarray(codebooks, dtype=np.float64)
        self._dist = {}

    @property
    def levels(self) -> int:
        return self.cb.shape[0]

    def _check(self, level: int, token: int):
        if not 1 <= level <= self.levels:
            raise ValueError(f"Level must be 1-{self.levels}, got {level}.")
        if not 0 <= int(token) < self.cb.shape[1]:
            raise ValueError(f"Token must be 0-{self.cb.shape[1] - 1}, got {token} "
                             "(a masked level has no neighbours).")

    def distances(self, level: int, token: int) -> np.ndarray:
        """Distance from one codeword to every codeword at its level."""
        self._check(level, token)
        key = (level, int(token))
        if key not in self._dist:
            c = self.cb[level - 1]
            self._dist[key] = np.linalg.norm(c - c[int(token)], axis=1)
        return self._dist[key]

    def nearest(self, level: int, token: int, n: int) -> List[Tuple[int, float]]:
        """The n tokens nearest to `token` at `level` (itself excluded),
        nearest first, with their distances."""
        d = self.distances(level, token)
        order = [int(i) for i in np.argsort(d, kind="stable") if int(i) != int(token)]
        return [(i, float(d[i])) for i in order[:n]]

    def neighbour(self, level: int, token: int, k: int) -> int:
        """The k-th nearest token (k=1 is the nearest)."""
        return self.nearest(level, token, k)[k - 1][0]

    def compare(self, level: int, a: int, b: int) -> dict:
        """Distance, cosine similarity and mutual neighbour ranks of two tokens."""
        da, db = self.distances(level, a), self.distances(level, b)
        c = self.cb[level - 1]
        ca, cb_ = c[int(a)], c[int(b)]
        cos = float(ca @ cb_ / (np.linalg.norm(ca) * np.linalg.norm(cb_) + 1e-12))
        # How many other tokens are nearer to a than b is (and to b than a is).
        rank_ab = max(0, int((da < da[int(b)]).sum()) - 1)
        rank_ba = max(0, int((db < db[int(a)]).sum()) - 1)
        typical = float(np.median(np.sort(np.linalg.norm(c - ca, axis=1))[1:]))
        return dict(distance=float(da[int(b)]), cosine=cos, rank_of_b=rank_ab, rank_of_a=rank_ba,
                    typical=typical, nearest_distance=float(np.sort(da)[1]))


def neighbour_resolver(version: str, style_model_fn: Callable[[], Any]):
    """A function (level, token, k) -> k-th nearest token, for the 'nK'
    entries of a token string; the codebooks are only read on first use."""
    holder = {}

    def resolve(level: int, token: int, k: int) -> int:
        if "nb" not in holder:
            holder["nb"] = TokenNeighbours(style_codebooks(version, style_model_fn()))
        if int(token) < 0:
            raise ValueError(f"Level {level} is masked, so the neighbour token n{k} "
                             "has no meaning there.")
        return holder["nb"].neighbour(level, int(token), int(k))
    return resolve


def build_job_style_tokens(tok: dict, base_tokens, aux_embedding, tokenize, n_levels: int,
                           neg_levels_kept: Optional[int] = None, log=None, tag: str = "",
                           resolve=None):
    """Work out one job's edited style tokens and negative-prompt tokens.
    base_tokens: the job's own style tokens (n_levels long, -1 = masked).
    aux_embedding(source, value, skews): the backend's way to make the
    embedding for a negative or donor style from a text prompt ('text'),
    an audio/CSV file ('file') or the job's own prompt without its skews
    ('unskewed'), plus that style's own skews. A 'tokens' source is used
    as given, with '*' taking the job's own token at that level.
    neg_levels_kept: MRT3's Style RVQ levels, applied to the negative too.
    Returns (pos_tokens or None if unedited, neg_tokens or None)."""
    base_tokens = [int(x) for x in base_tokens]

    def tokens_of(source, value, skews):
        if source == "tokens":
            parsed = value if isinstance(value, list) else parse_token_string(value, n_levels)
            return [base_tokens[i] if v is None
                    else resolve_token_entry(v, i + 1, base_tokens[i], resolve)
                    for i, v in enumerate(parsed)]
        emb = aux_embedding(source, value, skews or [])
        t = [int(x) for x in np.asarray(tokenize(emb)).reshape(-1)]
        return (t + [-1] * n_levels)[:n_levels]

    pos = None
    if style_token_edits_active(tok):
        donor = None
        if tok.get("donor_prompt") is not None:
            donor = tokens_of(tok.get("donor_source", "text"), tok["donor_prompt"],
                              tok.get("donor_skews"))
        pos = apply_style_token_edits(base_tokens, tok, donor, resolve)
    neg = None
    if tok.get("neg_prompt") is not None:
        neg = tokens_of(tok.get("neg_source", "text"), tok["neg_prompt"], tok.get("neg_skews"))
        if neg_levels_kept is not None and tok.get("neg_source", "text") != "tokens":
            neg[neg_levels_kept:] = [-1] * (n_levels - neg_levels_kept)
        for lv in tok.get("mask_levels") or []:
            neg[lv - 1] = -1
    if log:
        msg = f"[{tag}] Style tokens: {describe_style_tokens(base_tokens)}"
        if pos is not None:
            msg += f"  ->  edited: {describe_style_tokens(pos)}"
        if neg is not None:
            msg += f"  |  negative: {describe_style_tokens(neg)}"
        log(msg)
    return pos, neg


def make_aux_embedding(embedder, unskewed_embedding: Callable[[], np.ndarray],
                       audio_slice: Callable[[str], Any]):
    """Build the aux_embedding() callback for build_job_style_tokens().
    embedder: an object with embed_style() (the model, or MRT3's adapter).
    unskewed_embedding(): the job's embedding without its skews.
    audio_slice(path): loads the style window of an audio file (the first
    10 seconds, as for style audio in 'head' mode)."""
    def aux(source, value, skews):
        if source == "unskewed":
            emb = unskewed_embedding()
        elif source == "file":
            path = str(value)
            if not os.path.isfile(path):
                raise ValueError(f"Style file not found: {path!r}")
            src = (load_style_csv_embedding(path) if path.lower().endswith(".csv")
                   else audio_slice(path))
            emb = resolve_style_source(embedder, src)
        else:
            emb = embedder.embed_style(str(value))
        emb = np.array(emb, dtype=np.float32).reshape(-1)
        for d, m in skews or []:
            emb[int(d)] += float(m)
        return emb
    return aux


@contextlib.contextmanager
def mrt1_style_token_override(model, pos_tokens=None, neg_tokens=None):
    """MRT1 runs guidance as a batch of two encoder inputs: row 0 carries the
    style tokens, row 1 the same input with the style masked (the
    'unconditional' side; Guidance sets how far generation is pushed from
    it). This temporarily wraps the model's LLM call so row 0's style tokens
    become pos_tokens (edited tokens) and/or row 1's become neg_tokens (a
    negative prompt, which then replaces the masked style). Tokens are the
    first 6 raw MusicCoCa levels, -1 = masked. Restored on exit."""
    if pos_tokens is None and neg_tokens is None:
        yield
        return
    cfg = model.config
    depth = cfg.encoder_style_rvq_depth

    def to_lm(tokens):
        if tokens is None:
            return None
        t = list(tokens)[:depth]
        return np.array([cfg.vocab_mask_token if x < 0 else
                         cfg.vocab_style_offset + i * cfg.style_rvq_codebook_size + int(x)
                         for i, x in enumerate(t)], dtype=np.int32)

    pos_lm, neg_lm = to_lm(pos_tokens), to_lm(neg_tokens)
    model._llm  # make sure the cached LLM function exists
    orig = model.__dict__["_llm"]

    def wrapped(batch, *args, **kwargs):
        enc = np.array(batch["encoder_input_tokens"]).copy()
        if pos_lm is not None:
            enc[0, -depth:] = pos_lm
        if neg_lm is not None:
            enc[1, -depth:] = neg_lm
        return orig(dict(batch, encoder_input_tokens=enc), *args, **kwargs)

    model.__dict__["_llm"] = wrapped
    try:
        yield
    finally:
        model.__dict__["_llm"] = orig


# =====================================================================
# Backend abstraction
# =====================================================================

class Backend:
    """Common interface implemented by MRT1Backend and MRT2Backend."""

    name = "base"

    def __init__(self, log: Callable[[str], None]):
        self.log = log
        self.model = None
        self.variant = None
        self.deterministic = True

    def load(self, variant: str, deterministic: bool):
        raise NotImplementedError

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra) -> Tuple[Any, float, int]:
        """Runs one job end-to-end and returns (audio_obj, seconds, sample_rate)."""
        raise NotImplementedError

    def write(self, audio_obj, path: str):
        audio_obj.write(path)

    # Composite of source + continuation (MRT1 and MRT2-Torch starting
    # points): switched on from the GUI before each run.
    write_composite = False
    _composite = None       # (audio, note), made by run_job()
    _composite_src = None   # (key, audio): the last source loaded

    def _make_composite(self, path, mode, custom_time, window_seconds, result, get_join,
                        result_lead=0, gain=1.0):
        """Build the composite for the job just generated. A problem here is
        logged and never costs the job its normal result."""
        try:
            key = (path, os.path.getmtime(path))
            if self._composite_src is None or self._composite_src[0] != key:
                self._composite_src = (key, load_composite_source(path))
            source = self._composite_src[1]
            seam = start_point_seam_seconds(mode, custom_time, len(source) / COMPOSITE_SR,
                                            window_seconds)
            join, join_seed = None, 0
            try:
                join, join_seed = get_join()
            except Exception as e:
                self.log(f"[{self.name}] Couldn't decode across the join "
                         f"({type(e).__name__}: {e}); using a plain crossfade.")
            self._composite = build_composite(source, seam, result, result_lead, join,
                                              join_seed, gain)
        except Exception:
            self.log(f"[{self.name}] Composite not made:\n{traceback.format_exc()}")

    def write_extras(self, path: str):
        """Files that go alongside the result just written."""
        made, self._composite = self._composite, None
        if made is None:
            return
        out = os.path.splitext(path)[0] + "_composite.wav"
        try:
            import soundfile as sf
            sf.write(out, made[0], COMPOSITE_SR)
            self.log(f"[{self.name}] Composite: {made[1]} -> {out}")
        except Exception:
            self.log(f"[{self.name}] Composite not written:\n{traceback.format_exc()}")

    # The last job's style tokens: (unedited, edited or None, negative or
    # None), read by SurveyRunner for the log and the manifest.
    _job_tokens = None

    def _note_tokens(self, tag: str, base, pos=None, neg=None, logged: bool = False):
        base = [int(x) for x in np.asarray(base).reshape(-1)]
        self._job_tokens = (base, None if pos is None else [int(x) for x in pos],
                            None if neg is None else [int(x) for x in neg])
        if not logged:
            self.log(f"[{tag}] Style tokens: {describe_style_tokens(base)}")


class MRT1Backend(Backend):
    name = "MRT1"
    SIZES = ["large", "base"]
    DEFAULT_TEMPERATURE = 1.1
    DEFAULT_GUIDANCE = 5.0

    def load(self, variant: str, deterministic: bool):
        self.variant = variant
        self.deterministic = deterministic
        self._dv_cache = None  # shared divergence opening (see run_divergent_units())

        os.environ["JAX_PLATFORM_NAME"] = "gpu"
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.85"
        os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
        os.environ["JAX_DISABLE_JIT"] = "0"
        if deterministic:
            os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.9"
            os.environ["JAX_COMPILATION_CACHE_DIR"] = os.path.expanduser("~/.jax_cache")

        try:
            import jax
            import t5x.partitioning as partitioning
            from magenta_rt import system, audio
            from jax.sharding import Mesh
        except ImportError as e:
            raise ImportError(
                "Failed to import MRT1 dependencies (magenta_rt / t5x). "
                "Make sure you're running this in the MRT1 virtualenv."
            ) from e

        self._jax = jax
        self._audio = audio

        devices = np.array(jax.devices())
        mesh = Mesh(devices.reshape((1, 1)), ("data", "model"))
        partitioning.default_mesh = lambda *args, **kwargs: mesh
        jax.config.update("jax_default_prng_impl", "rbg")

        self.log(f"[MRT1] Loading model (variant={variant})...")
        self.model = system.MagentaRT(tag=variant)
        self.model.warm_start()
        dummy_emb = self.model.embed_style("warmup")
        dummy_state = self.model.init_state()
        _, _ = self.model.generate_chunk(state=dummy_state, style=dummy_emb, seed=0)
        self.log("[MRT1] Model ready.")

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra):
        # cfg_notes / cfg_drums / MIDI conditioning are MRT2-only concepts
        # (no equivalent conditioning API exists in MRT1); accepted here for
        # a uniform interface. MIDI conditioning should never reach this
        # backend in practice (build_job_list refuses to combine it with
        # MRT1), but guard clearly in case run_job is ever called directly.
        if midi_path:
            raise ValueError(
                "MIDI conditioning is only supported by MRT2/MRT2-Torch, but this "
                "job was routed to the MRT1 backend."
            )
        model = self.model
        crossfade_length = crossfade * 0.04
        model._config = dataclasses.replace(model.config, crossfade_length=crossfade_length)
        model.init_state()

        # model.embed_style() accepts a Waveform interchangeably with text
        # (confirmed against the real MRT1 source — both land in the same
        # 768-dim joint space), and compute_style_embedding() also accepts
        # a raw embedding array directly (bypassing embed_style() entirely,
        # for an imported CSV embedding) — so no changes are needed there
        # to accept either kind of source in place of the text prompt here.
        prompt_a_source = text_prompt
        if style_audio_path:
            if style_audio_source_type == "csv":
                prompt_a_source = load_style_csv_embedding(style_audio_path)
            else:
                prompt_a_source = load_style_audio_slice(
                    model, style_audio_path, style_audio_mode, style_audio_time,
                    style_audio_duration,
                )

        rng = np.random.default_rng(seed)
        style_emb = compute_style_embedding(model, prompt_a_source, prompt_b, alpha, interpolate)
        state = model.init_state()

        if start_point_path:
            # Seed the rolling audio context from a slice of the source file,
            # so generation continues from that point instead of silence.
            # This only touches the initial state, before the chunk loop —
            # style/skew/scale/zero-out/interpolation all still apply
            # per-chunk exactly as they do without a starting point, since
            # context audio and style conditioning are independent channels.
            state.context_tokens = encode_start_point_tokens(
                model, start_point_path, start_point_mode, start_point_time
            )
            seed_tokens = np.array(state.context_tokens)

        # Negative prompt / token edits (see mrt1_style_token_override()).
        # The skews are the same for every chunk, so the edited tokens are
        # worked out once from the chunk-0 embedding.
        tok = extra.get("tok") or {}
        pos_tokens = neg_tokens = None
        depth = model.config.encoder_style_rvq_depth
        base = np.asarray(model.style_model.tokenize(
            intervene(style_emb, skews, zero_out, 0, global_scale=global_scale)))[:depth]
        if style_tokens_active(tok):
            aux = make_aux_embedding(
                model,
                lambda: intervene(style_emb, [], zero_out, 0, global_scale=global_scale),
                lambda path: load_style_audio_slice(model, path, "head", 0.0, None))
            pos_tokens, neg_tokens = build_job_style_tokens(
                tok, base, aux, model.style_model.tokenize, depth, log=self.log, tag="MRT1",
                resolve=neighbour_resolver("MRT1", lambda: model.style_model))
        self._note_tokens("MRT1", base, pos_tokens, neg_tokens, logged=style_tokens_active(tok))

        # Each chunk's sampling seed comes from the job's seed, in order.
        # A divergence point swaps one chunk's seed for its replacement
        # seed; every other chunk keeps its own.
        chunk_seeds = [int(rng.integers(0, 2**31)) for _ in range(num_chunks)]
        diverge = extra.get("diverge") or []
        for t, s in diverge:
            idx = int(round(float(t) / 2.0))
            if idx < num_chunks:
                self.log(f"[MRT1] Divergence at {float(t):g}s: chunk {idx + 1} seed "
                         f"{chunk_seeds[idx]} -> {int(s)}")
                chunk_seeds[idx] = int(s)

        def _gen(i, state):
            modified_emb = intervene(style_emb, skews, zero_out, i, global_scale=global_scale)
            waveform, state = model.generate_chunk(
                state=state,
                style=modified_emb,
                seed=chunk_seeds[i],
                temperature=temperature,
                topk=topk,
                guidance_weight=guidance,
            )
            if i == 0 and start_point_path:
                # The first chunk's own tokens, for the composite. Kept on
                # the chunk so they follow it into the shared-opening cache.
                waveform.first_tokens = np.array(
                    state.context_tokens[-model.config.chunk_length_frames:])
            return waveform, state

        cache = extra.get("diverge_cache")
        with mrt1_style_token_override(model, pos_tokens, neg_tokens):
            if cache is None:
                chunks = []
                for i in range(num_chunks):
                    waveform, state = _gen(i, state)
                    chunks.append(waveform)
            else:
                # The seeds are already swapped above, so the loop itself
                # needs no reseeding, only the shared-opening reuse.
                chunks = run_divergent_units(
                    num_chunks, _gen, lambda t: int(round(t / 2.0)), [],
                    reseed_state=lambda st, sd: st, copy_state=copy.deepcopy,
                    cache_owner=self, cache_key=cache["key"], cache_time=cache["time"],
                    log=self.log, tag="MRT1", state=state)

        full_audio = self._audio.concatenate(chunks)
        if start_point_path and self.write_composite:
            def get_join():
                valid = int(np.sum(np.all(seed_tokens >= 0, axis=1)))
                k = min(valid, COMPOSITE_SEED_FRAMES)
                toks = np.concatenate([seed_tokens[len(seed_tokens) - k:],
                                       chunks[0].first_tokens]).astype(np.int32)
                return model.codec.decode(toks).samples, k * COMPOSITE_FRAME

            # MRT1's audio opens with one crossfade length of filler before
            # the first generated frame, so the composite skips that.
            self._make_composite(
                start_point_path, start_point_mode, start_point_time,
                model.config.context_length_frames / model.config.codec_frame_rate,
                full_audio.samples, get_join,
                result_lead=model.config.crossfade_length_samples)
        return full_audio, full_audio.seconds, full_audio.sample_rate


class MRT2Backend(Backend):
    name = "MRT2"
    SIZES = ["mrt2_base", "mrt2_small"]
    FRAMES_PER_CHUNK_DEFAULT = 50  # 25 frames = 1s at 48kHz -> 50 frames = 2s
    DEFAULT_TEMPERATURE = 1.3
    DEFAULT_GUIDANCE = 3.0

    def load(self, variant: str, deterministic: bool):
        self.variant = variant
        self.deterministic = deterministic
        self._dv_cache = None  # shared divergence opening (see run_divergent_units())

        os.environ["JAX_PLATFORM_NAME"] = "gpu"
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.85"
        os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
        os.environ["JAX_DISABLE_JIT"] = "0"
        if deterministic:
            os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.9"
            os.environ["JAX_COMPILATION_CACHE_DIR"] = os.path.expanduser("~/.jax_cache")

        try:
            import jax
            import magenta_rt
            from magenta_rt.jax import system
            from magenta_rt import audio, paths
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise ImportError(
                "Failed to import MRT2 dependencies (magenta_rt.jax / huggingface_hub). "
                "Make sure you're running this in the MRT2 virtualenv."
            ) from e

        # This backend subclasses MagentaRT2System and overrides its
        # _compile(), relying on magenta_rt 2.0.2's interface exactly
        # (cfg_musiccoca/cfg_notes/cfg_drums constructor kwargs,
        # _build_conditioning(style, notes, drums, cfgs), and
        # generate(style=, notes=, drums=, ...)). 2.0.3 replaced all of
        # these with conditioning={...}/cfg_scales={...}, and 3.0.0 drops
        # MagentaRT2System entirely, so fail early with a clear fix rather
        # than a confusing TypeError/AttributeError mid-load.
        # Checked by interface rather than version string, so a git
        # checkout of the 2.0.2-era code (whatever it reports) still works.
        import inspect
        mrt_version = getattr(magenta_rt, "__version__", "unknown")
        legacy_cls = getattr(system, "MagentaRT2System", None)
        if legacy_cls is None or "cfg_musiccoca" not in inspect.signature(
                legacy_cls.__init__).parameters:
            raise ImportError(
                f"The MRT2 backend requires magenta-rt 2.0.2, but this "
                f"virtualenv has magenta-rt {mrt_version}. Later releases "
                f"(2.0.3+, 3.x) changed the MagentaRT2System interface this "
                f"backend depends on. Fix with: "
                f'pip install "magenta-rt[jax]==2.0.2" '
                f"(or use MRT2-Torch, which doesn't depend on magenta-rt)."
            )
        self.log(f"[MRT2] magenta-rt {mrt_version} detected.")

        self._jax = jax
        self._audio = audio

        checkpoint = paths.checkpoints_dir() / f"{variant}.safetensors"
        musiccoca = paths.musiccoca_dir() / "spm.model"
        if not checkpoint.exists() or not musiccoca.exists():
            missing = [str(f) for f in (checkpoint, musiccoca) if not f.exists()]
            self.log(f"[MRT2] Model files not found ({', '.join(missing)}) — downloading "
                     f"from Hugging Face into {paths.magenta_home()} (set MAGENTA_HOME to "
                     f"use another folder)...")
            snapshot_download(
                repo_id="google/magenta-realtime-2",
                local_dir=str(paths.magenta_home()),
            )
            self.log("[MRT2] Download complete.")
        else:
            self.log(f"[MRT2] Model files found under {paths.magenta_home()}.")

        jax.config.update("jax_default_prng_impl", "rbg")

        class SeededMagentaRT2System(system.MagentaRT2System):
            """MagentaRT2System with an explicit seed for reproducible variation."""

            def __init__(self, size='mrt2_base', seed=0, temperature=1.3, top_k=40,
                         cfg_musiccoca=3.0, cfg_notes=1.0, cfg_drums=1.0,
                         style_model=None, checkpoint=None):
                self._rng_seed = seed
                super().__init__(
                    size=size, style_model=style_model, checkpoint=checkpoint,
                    temperature=temperature, top_k=top_k,
                    cfg_musiccoca=cfg_musiccoca, cfg_notes=cfg_notes,
                    cfg_drums=cfg_drums,
                )

            def _compile(self):
                if self._jit_streaming_step is not None:
                    return
                import functools
                import jax.numpy as jnp

                batch_size = 1
                input_channel_spec = jax.ShapeDtypeStruct([self._num_channels], jnp.int32)
                rngs = {
                    'params': jax.random.PRNGKey(42),
                    'random': jax.random.PRNGKey(self._rng_seed),
                }

                @jax.jit
                def _init_state(params, constants):
                    return self._sampler.apply(
                        params, batch_size, input_channel_spec,
                        constants=constants, training=False, rngs=rngs,
                        method=self._sampler.get_initial_state,
                    )

                @functools.partial(jax.jit, donate_argnums=(3,))
                def _streaming_step(params, x, constants, state):
                    return self._sampler.apply(
                        params, x=x, state=state, constants=constants,
                        training=False, rngs=rngs,
                        method=self._sampler.step_with_emits,
                    )

                self._jit_init_state = _init_state
                # Kept for the negative-prompt step, compiled on first use
                # (see neg_guided_generate()).
                self._raw_streaming_step = _streaming_step
                self._jit_streaming_step_neg = None

                t0 = time.time()
                dummy_style = [1] * self._num_musiccoca_tokens
                dummy_notes = [-1] * self._num_notes
                dummy_drums = [-1] * self._drum_tokens
                dummy_cfg = [-1] * self._cfg_tokens
                block, constants = self._build_conditioning(
                    dummy_style, dummy_notes, dummy_drums, dummy_cfg
                )
                init_constants = {}
                state = self._jit_init_state(self._params, init_constants)
                self._jit_streaming_step = _streaming_step.lower(
                    self._params, block, constants, state
                ).compile()
                self._compile_time = time.time() - t0

            def reseed(self, seed):
                self._rng_seed = seed
                self._jit_streaming_step = None
                self._jit_init_state = None
                self._compile()

            def generate_tokens(self, style_tokens, notes=None, drums=None,
                                cfg_musiccoca=3.0, cfg_notes=1.0, cfg_drums=1.0,
                                temperature=1.3, top_k=40, frames=25, state=None,
                                neg_tokens=None, neg_scale=1.0):
                """generate() from explicit style tokens (12, -1 = masked)
                instead of an embedding, optionally with a negative style
                (neg_tokens, steered away from with strength neg_scale).
                Otherwise the same steps as 2.0.2's own generate()."""
                cfgs = [system.discretize_cfg(cfg_musiccoca, 0.2, 40),
                        system.discretize_cfg(cfg_notes, 0.2, 40),
                        system.discretize_cfg(cfg_drums, 1.0, 8)]
                block, constants = self._build_conditioning(
                    list(style_tokens), notes, drums, cfgs, temperature, top_k)
                if neg_tokens is not None:
                    neg_block, _ = self._build_conditioning(
                        list(neg_tokens), notes, drums, cfgs, temperature, top_k)
                    return neg_guided_generate(self, block, constants, neg_block, neg_scale,
                                               frames, state, system.sl, audio)
                if state is None:
                    state = self._jit_init_state(self._params, {})
                results = []
                for _ in range(frames):
                    out, state, _ = self._jit_streaming_step(self._params, block, constants, state)
                    results.append(out)
                samples = system.sl.Sequence.concatenate_sequences(results).values[0]
                samples = jax.device_get(samples).astype(np.int16)
                return audio.Waveform(samples.astype(np.float32) / 32768.0,
                                      sample_rate=self._sample_rate), state

        self._SeededMagentaRT2System = SeededMagentaRT2System

        self.log(f"[MRT2] Loading model (variant={variant}) — compiling on first run...")
        self.model = SeededMagentaRT2System(
            size=variant, seed=0, temperature=1.3, top_k=40,
            cfg_musiccoca=3.0, cfg_notes=1.0, cfg_drums=1.0,
        )
        self.current_seed = 0
        self.log("[MRT2] Model ready.")

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra):
        # crossfade is unused in MRT2; retained in the job spec for filename parity.
        # cfg_notes / cfg_drums are CFG guidance weights on the notes/drums
        # conditioning below; they have no audible effect unless midi_path
        # is set, since there's otherwise no notes/drums input to guide.
        # Starting point works on MRT1 and MRT2-Torch (via prefill_f()) but
        # not this JAX backend — no public context-audio API exists here as
        # of this writing (the equivalent JAX-side mechanism, if any, is
        # unverified; see MaRTiNE's project notes). Style-from-audio DOES
        # work here though: MagentaRT2System.embed_style(text_or_audio:
        # str | Waveform) is a real, type-hinted, documented public method
        # sharing MRT1's own signature, backed by the same shared
        # MusicCoCa.embed() code — see load_style_audio_slice(). Neither
        # combination (start point / style-audio on this backend) should
        # ever reach here in practice (build_job_list already gates both),
        # but guard clearly in case run_job is ever called directly.
        if start_point_path:
            raise ValueError(
                "Starting point is supported by MRT1 and MRT2-Torch, but not "
                "this JAX-based MRT2 backend — switch version, or use "
                "MRT2-Torch instead."
            )
        model = self.model
        frames_per_chunk = int(extra.get("frames_per_chunk", self.FRAMES_PER_CHUNK_DEFAULT))

        if seed != 0 and seed != self.current_seed:
            self.log(f"[MRT2] Reseeding to {seed} (recompiling, ~30-60s)...")
            model.reseed(seed)
            self.current_seed = seed
        elif seed == 0 and self.current_seed != 0:
            self.log("[MRT2] Reseeding to 0 (recompiling, ~30-60s)...")
            model.reseed(0)
            self.current_seed = 0

        # style_audio_path may now be a CSV embedding (raw array, bypassing
        # embed_style() entirely) or a real audio-file source, embedded via
        # model.embed_style() the same way text is — see comments above.
        prompt_a_source = text_prompt
        if style_audio_path:
            if style_audio_source_type == "csv":
                prompt_a_source = load_style_csv_embedding(style_audio_path)
            else:
                prompt_a_source = load_style_audio_slice(
                    model, style_audio_path, style_audio_mode, style_audio_time,
                    style_audio_duration,
                )
        style_emb = compute_style_embedding(model, prompt_a_source, prompt_b, alpha, interpolate)
        # Skew/scale/zero-out are static per job (not chunk-varying), so the
        # modified embedding only needs to be computed once and reused for
        # every generate() call in the job, whichever path is taken below.
        modified_emb = intervene(style_emb, skews, zero_out, 0, global_scale=global_scale)

        # Negative prompt / token edits: generate from explicit style tokens
        # via generate_tokens() instead of generate(), which tokenizes the
        # embedding itself. Jobs without either take the original path.
        tok = extra.get("tok") or {}
        use_tokens = style_tokens_active(tok)
        n = model._num_musiccoca_tokens
        base = [int(t) for t in np.asarray(model.tokenize_style(modified_emb)).reshape(-1)]
        base = (base + [-1] * n)[:n]
        if not use_tokens:
            self._note_tokens("MRT2", base)
        if use_tokens:
            aux = make_aux_embedding(
                model,
                lambda: intervene(style_emb, [], zero_out, 0, global_scale=global_scale),
                lambda path: load_style_audio_slice(model, path, "head", 0.0, 10.0))
            pos_tokens, neg_tokens = build_job_style_tokens(
                tok, base, aux, model.tokenize_style, n, log=self.log, tag="MRT2",
                resolve=neighbour_resolver("MRT2", lambda: model._style_model))
            self._note_tokens("MRT2", base, pos_tokens, neg_tokens, logged=True)
            style_tokens = pos_tokens if pos_tokens is not None else base
            neg_scale = float(tok.get("neg_scale") or 0.0)
            if neg_tokens is not None:
                self.log(f"[MRT2] Negative style ({describe_aux_style(tok, 'neg')}), strength {neg_scale} "
                         f"(runs the model twice per step"
                         + ("; compiling the guided step first, ~30-60s)."
                            if getattr(model, "_jit_streaming_step_neg", None) is None
                            else ")."))

        def _gen(frames, state, notes=None, drums=None):
            common = dict(state=state, temperature=float(temperature), top_k=topk,
                          cfg_musiccoca=float(guidance), cfg_notes=float(cfg_notes),
                          cfg_drums=float(cfg_drums), frames=frames)
            if use_tokens:
                return model.generate_tokens(style_tokens, notes=notes, drums=drums,
                                             neg_tokens=neg_tokens, neg_scale=neg_scale,
                                             **common)
            if notes is None and drums is None:
                return model.generate(style=modified_emb, **common)
            return model.generate(style=modified_emb, notes=notes, drums=drums, **common)

        if midi_path:
            # MIDI-conditioned path: generate() only accepts a single frame
            # of notes/drums at a time, so we must call it once per frame
            # (frames=1) with state threaded through, rather than in
            # num_chunks/frames_per_chunk batches. Clip length is dictated
            # by the MIDI data (or midi_duration) instead of num_chunks.
            frames_notes, frames_drums = midi_to_frames(
                midi_path, duration=midi_duration, start_time=midi_start_time,
                onset_window_frames=midi_onset_window, use_free_token=midi_use_free_token,
            )
            num_frames = len(frames_notes)
            self.log(f"[MRT2] MIDI: {os.path.basename(midi_path)} -> "
                     f"{num_frames} frames ({num_frames / MIDI_FRAME_RATE:.2f}s)")

            checkpoint_every = max(1, num_frames // 10)

            def _gen_frame(i, state):
                out = _gen(1, state, notes=frames_notes[i], drums=frames_drums[i])
                if (i + 1) % checkpoint_every == 0 or (i + 1) == num_frames:
                    self.log(f"[MRT2]   ...{i + 1}/{num_frames} frames generated")
                return out

            chunks = self._run_units(num_frames, _gen_frame, lambda t: int(round(t * 25)),
                                     extra, use_tokens and neg_tokens is not None)
            full_audio = self._audio.concatenate(chunks)
            return full_audio, full_audio.seconds, full_audio.sample_rate

        # Non-MIDI path: batches of frames_per_chunk frames per call, as before.
        chunks = self._run_units(num_chunks, lambda i, st: _gen(frames_per_chunk, st),
                                 lambda t: int(round(t * 25 / frames_per_chunk)),
                                 extra, use_tokens and neg_tokens is not None)

        full_audio = self._audio.concatenate(chunks)
        return full_audio, full_audio.seconds, full_audio.sample_rate

    def _run_units(self, n_units, gen_unit, unit_of_time, extra, neg_active):
        return jax_run_units(self.model, n_units, gen_unit, unit_of_time, extra, neg_active,
                             self, self.log, "MRT2")


def jax_run_units(model, n_units, gen_unit, unit_of_time, extra, neg_active, owner, log, tag):
    """The MRT2/MRT3 generation loop: gen_unit(i, state) for each unit (a
    chunk, or a frame), with any divergence points applied by replacing the
    sampler's random key at that unit (see replace_sampler_rng()).
    neg_active: the job uses a negative prompt, whose state is laid out
    differently, so a state made here (a divergence at 0s) must match it."""
    cache = extra.get("diverge_cache")
    if cache is None:
        pieces, state = [], None
        for i in range(n_units):
            piece, state = gen_unit(i, state)
            pieces.append(piece)
        return pieces

    def _reseed(state, seed):
        if state is None:
            import jax.numpy as jnp
            state = model._jit_init_state(
                model._params,
                {NEG_CFG_SCALE_KEY: jnp.array([1.0], jnp.float32)} if neg_active else {})
        return replace_sampler_rng(state, seed)

    for t, s in extra.get("diverge") or []:
        log(f"[{tag}] Divergence at {float(t):g}s: sampling seed -> {int(s)}")
    return run_divergent_units(
        n_units, gen_unit, unit_of_time, extra.get("diverge") or [],
        reseed_state=_reseed, copy_state=copy_jax_state,
        cache_owner=owner, cache_key=cache["key"], cache_time=cache["time"], log=log, tag=tag)


def _resolve_cached_spectrostream_module(model):
    """Return the exact `spectrostream` submodule `transformers` already
    downloaded/cached for this model via trust_remote_code — modeling_
    magenta_rt2.py imports it directly, so it's guaranteed present with no
    separate install, and guaranteed to match the loaded model's own code
    version. Only used for a handful of helper functions/constants the
    vendored SpectroStreamEncoder below depends on."""
    import sys
    import importlib

    modeling_module = sys.modules[type(model).__module__]
    package = modeling_module.__package__
    return importlib.import_module(package + ".spectrostream")


def _build_spectrostream_encoder_tools(ss):
    """Vendored from magenta_rt/torch/spectrostream_encoder.py (Apache 2.0,
    github.com/multimodalart/magenta-realtime-torch) — not part of the
    trust_remote_code payload (only training code upstream imports it), so
    it's reproduced here rather than requiring a separate package install.
    `ss` is the cached `spectrostream` module from
    _resolve_cached_spectrostream_module(), supplying the handful of
    helpers/constants this needs (STFT padding, activation, RATIOS, etc.).
    Returns (SpectroStreamEncoder class, rvq_encode, load_spectrostream_encoder).

    This is the same encoding path exercised (and confirmed working — a
    prefilled continuation is audibly influenced by the seed audio, unlike
    an unprefilled control) by the standalone research script
    mrt2_torch_prefill_probe.py that preceded this feature; see that
    script's docstring for the fuller provenance/caveats trail.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open

    _semicausal_pad = ss._semicausal_pad
    _sym_freq_pad = ss._sym_freq_pad
    _hann_window = ss._hann_window
    elu = ss.elu
    RATIOS = ss.RATIOS
    CHANNEL_SPLITS = ss.CHANNEL_SPLITS
    FRAME_LENGTH = ss.FRAME_LENGTH
    FRAME_STEP = ss.FRAME_STEP
    FFT_LENGTH = ss.FFT_LENGTH

    def stft_forward(wav, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP, fft_length=FFT_LENGTH):
        """wav [b,S,2] -> spectrogram NCHW [b,4,T,480] (reverse-causal STFT, keep_dc)."""
        b, S, C = wav.shape
        wavp = F.pad(wav, (0, 0, 0, frame_length - 1))  # reverse_causal: pad time right
        nf = (wavp.shape[1] - frame_length) // frame_step + 1
        idx = (torch.arange(frame_length, device=wav.device)[None, :]
               + torch.arange(nf, device=wav.device)[:, None] * frame_step)
        frames = wavp[:, idx, :]                          # [b,nf,frame_length,2]
        win = torch.from_numpy(_hann_window(frame_length)).to(wav.device, wav.dtype)
        frames = frames * win[None, None, :, None]
        spec = torch.fft.rfft(frames.float(), n=fft_length, dim=2)  # [b,nf,481,2] complex
        sf_ = torch.view_as_real(spec).reshape(b, nf, fft_length // 2 + 1, C * 2)  # bitcast
        sf_ = sf_[:, :, :-1, :]                           # keep_dc: drop Nyquist -> [b,nf,480,4]
        return sf_.permute(0, 3, 1, 2).contiguous()        # [b,4,T,480]

    class SpectroStreamEncoder(nn.Module):
        def __init__(self, weights: dict):
            super().__init__()
            self.w = nn.ParameterDict({k.replace("/", "__"): nn.Parameter(v, requires_grad=False)
                                       for k, v in weights.items()})

        def _g(self, name):
            return self.w[name.replace("/", "__")]

        def _conv(self, x, prefix, kh, kw, strides=(1, 1)):
            w = self._g(prefix + "/conv/kernel")
            bdat = self._g(prefix + "/conv/bias")
            pt = _semicausal_pad(kh, strides[0])
            pf = _sym_freq_pad(kw, strides[1])
            x = F.pad(x, (pf[0], pf[1], pt[0], pt[1]))
            return F.conv2d(x, w.permute(3, 2, 0, 1).to(x.dtype), bias=bdat.to(x.dtype), stride=strides)

        def _avgpool(self, x, strides):
            pt = _semicausal_pad(strides[0], strides[0])
            x = F.pad(x, (0, 0, pt[0], pt[1]))
            return F.avg_pool2d(x, kernel_size=strides, stride=strides)

        def _block(self, x, prefix, strides, kt):
            inp = x
            y = elu(x)
            y = self._conv(y, prefix + "/conv2d_3x3", 3, 3)
            y = elu(y)
            kh, kw = kt
            y = self._conv(y, prefix + "/conv2d_%dx%d_a" % (kh, kw), kh, kw, strides)
            sc = inp
            has_sc = (prefix + "/shortcut_layer/conv1x1/conv/kernel").replace("/", "__") in self.w
            if strides != (1, 1):
                sc = self._avgpool(sc, strides)
            if has_sc:
                w = self._g(prefix + "/shortcut_layer/conv1x1/conv/kernel")
                bdat = self._g(prefix + "/shortcut_layer/conv1x1/conv/bias")
                sc = F.conv2d(sc, w.permute(3, 2, 0, 1).to(sc.dtype), bias=bdat.to(sc.dtype))
            return y + sc

        def _bottleneck(self, x, prefix):
            inp = x
            y = elu(x)
            y = self._conv(y, prefix + "/conv2d_3x3", 3, 3)
            y = elu(y)
            y = self._conv(y, prefix + "/conv2d_3x3_a", 3, 3)
            return y + inp

        def _group_stack(self, x):
            x = self._conv(x, "base_conv_first", 7, 7)
            fwd = RATIOS
            for i in range(6):
                s = fwd[i]
                kt = (max(3, 2 * s[0]), max(3, 2 * s[1]))
                x = self._block(x, f"encoder_{i}", s, kt)
            return x

        def forward_features(self, wav):
            """wav [b,S,2] -> embeddings [b,T,256]."""
            x = stft_forward(wav)                         # [b,4,T,480]
            groups = torch.chunk(x, CHANNEL_SPLITS, dim=1)  # 2 x [b,2,T,480]
            outs = [self._group_stack(g) for g in groups]
            x = torch.cat(outs, dim=1)                    # concat -> [b,512,T,5]
            s = RATIOS[6]
            kt = (max(3, 2 * s[0]), max(3, 2 * s[1]))
            x = self._block(x, "encoder_6", s, kt)        # [b,256,T,5]
            x = self._bottleneck(x, "bottleneck")
            b, c, t, fbin = x.shape
            flat = x.permute(0, 2, 3, 1).reshape(b, t, fbin * c)  # jax flatten order (freq,channel)
            h = flat.permute(0, 2, 1).unsqueeze(-1)        # [b,1280,T,1]
            main = self._conv1x1(h, "output_convs/conv1x1_last")
            sc = self._conv1x1(elu(h), "output_convs/shortcut_layer/conv1x1_b1")
            sc = self._conv1x1(elu(sc), "output_convs/shortcut_layer/conv1x1_b2")
            out = main + sc                                # [b,256,T,1]
            return out.squeeze(-1).permute(0, 2, 1)        # [b,T,256]

        def _conv1x1(self, x, prefix):
            w = self._g(prefix + "/conv/kernel")
            bdat = self._g(prefix + "/conv/bias")
            return F.conv2d(x, w.permute(3, 2, 0, 1).to(x.dtype), bias=bdat.to(x.dtype))

    def rvq_encode(embeddings, quantizer_embedding, num_levels=12):
        """embeddings [b,T,256] -> codes [b,T,num_levels] via residual nearest-neighbor."""
        residual = embeddings
        codes = []
        for i in range(num_levels):
            cb = quantizer_embedding[i]
            d = (residual.pow(2).sum(-1, keepdim=True)
                 - 2 * residual @ cb.t()
                 + cb.pow(2).sum(-1)[None, None, :])
            idx = d.argmin(-1)
            codes.append(idx)
            residual = residual - cb[idx]
        return torch.stack(codes, dim=-1)

    def load_spectrostream_encoder(encoder_path, dtype=torch.float32):
        # Encoder weights ship in the standalone resources/spectrostream/encoder.safetensors
        # under params/encoder/ (NOT in the mrt2_*.safetensors checkpoint).
        w = {}
        with safe_open(str(encoder_path), "numpy") as f:
            for k in f.keys():
                if k.startswith("params/encoder/"):
                    w[k[len("params/encoder/"):]] = torch.from_numpy(np.asarray(f.get_tensor(k))).to(dtype)
        if not w:
            raise ValueError(f"No params/encoder/ weights in {encoder_path}")
        return SpectroStreamEncoder(w)

    return SpectroStreamEncoder, rvq_encode, load_spectrostream_encoder


def _resample_audio_fft(clip: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample clip [N, C] float32 from orig_sr to target_sr via FFT
    (Fourier-domain zero-padding/truncation — the same technique
    scipy.signal.resample uses), so MRT2-Torch's starting point works with
    any source sample rate without adding a new dependency (no scipy/
    torchaudio/librosa required — everything here is plain numpy, which
    this file already depends on).

    This assumes near-periodicity across the clip, which can ring slightly
    at the very edges of whatever's passed in — encode_start_point_tokens_mrt2torch()
    already resamples a window padded with a margin on each side and trims
    the margin back off afterward, so that ringing lands outside the
    region that's actually used. Good enough for seeding a continuation;
    not a mastering-grade resampler, so pre-resampling externally (e.g.
    `ffmpeg -ar 48000`) is still the better choice for critical work.
    """
    if orig_sr == target_sr:
        return clip
    n_in = clip.shape[0]
    n_out = int(round(n_in * target_sr / orig_sr))
    if n_out <= 0:
        return clip[:0]
    spec = np.fft.rfft(clip, axis=0)          # [n_in//2+1, C]
    n_out_freq = n_out // 2 + 1
    if n_out_freq <= spec.shape[0]:
        spec_new = spec[:n_out_freq]
    else:
        spec_new = np.pad(spec, ((0, n_out_freq - spec.shape[0]), (0, 0)))
    out = np.fft.irfft(spec_new, n=n_out, axis=0) * (n_out / n_in)
    return out.astype(np.float32)


def load_style_audio_slice_mrt2torch(source_path: str, mode: str, custom_time: float,
                                      duration_seconds: float):
    """Load a bounded slice of a source audio file as a (samples,
    sample_rate) tuple at MusicCoCa's own 16kHz, for use as an
    audio-derived style embedding source on MRT2-Torch.
    model.processor.embed() dispatches on input type, and a (samples, sr)
    tuple routes straight to the audio tower (MusicCoCa.embed_audio()) —
    confirmed working via a standalone probe script
    (mrt2_torch_style_audio_probe.py) before being wired in here: the
    resulting embedding both ranks plausible genre-word descriptors
    highest by cosine similarity, and produces continuations audibly
    influenced by the source clip versus a text-styled control. (The
    audio tower's own module docstring claims "not yet ported" — that
    appears to be stale, left over from an earlier stage of the port; see
    MaRTiNE's project notes for the full verification trail.)

    Only a bounded slice is ever loaded/embedded — never the whole file —
    mirroring load_style_audio_slice()'s (MRT1/MRT2-JAX) same reasoning:
    the audio tower processes in fixed-length clips and mean-pools, so
    there's no benefit to (and real memory risk in) handing it more than
    the requested window.

    Source audio at any sample rate is accepted; only the small slice
    actually needed is resampled to 16kHz, via the same dependency-free
    FFT resampler used for the starting-point feature — this avoids
    needing the optional `resampy` package MusicCoCa.embed_audio() would
    otherwise reach for internally.
    """
    import soundfile as sf

    wav, native_sr = sf.read(source_path, always_2d=True, dtype="float32")
    total_seconds = wav.shape[0] / float(native_sr)
    if total_seconds <= 0:
        raise ValueError(f"No audio found in {source_path!r}.")

    window_start_s, window_end_s = compute_time_window(
        mode, custom_time, total_seconds, duration_seconds)
    start_sample = int(round(window_start_s * native_sr))
    end_sample = int(round(window_end_s * native_sr))
    clip = wav[start_sample:end_sample]
    if clip.shape[0] == 0:
        raise ValueError(
            "Computed an empty style-audio window; check the source audio and settings."
        )

    MUSICCOCA_SR = 16000
    if native_sr != MUSICCOCA_SR:
        clip = _resample_audio_fft(clip, native_sr, MUSICCOCA_SR)
    return (clip, MUSICCOCA_SR)


def encode_start_point_tokens_mrt2torch(model, encoder, rvq_encode, source_path: str,
                                         mode: str, custom_time: float,
                                         duration_seconds: float):
    """Encode a window of a source audio file into MRT2-Torch's
    prefill_f() seed_codes format: a [1, N, Q] int64 torch tensor of raw
    SpectroStream RVQ codes (0..codebook_size-1), on the model's device.

      mode='head':   the first duration_seconds of the source.
      mode='tail':   the last duration_seconds of the source.
      mode='attime': the duration_seconds immediately preceding custom_time.

    Unlike MRT1's fixed 10s context_length_frames window, duration_seconds
    here is a genuinely free parameter — MRT2-Torch's prefill has no fixed
    buffer size (it populates a KV cache instead of filling a named
    buffer), though the model's own receptive field is ~19.7s and good
    continuation quality reportedly tolerates seed audio up to ~60s (per
    the official MLX export script's own tuning notes).

    Only a bounded slice around the target window is ever loaded/encoded
    (plus a short margin, clamped to the source's own bounds), regardless
    of how long the source file is — same reasoning as MRT1's
    encode_start_point_tokens(): encoding an entire multi-minute file in
    one forward pass risks exhausting memory.

    Source audio at any sample rate is accepted: the window is computed
    and sliced at the file's native rate (window timing in seconds is
    rate-independent), and only that small slice — not the whole file —
    is resampled to 48kHz (MRT2-Torch's own SR constant) if needed, via
    _resample_audio_fft(). Resampling only the slice keeps this cheap even
    for long source files.
    """
    import torch
    import soundfile as sf

    wav, native_sr = sf.read(source_path, always_2d=True, dtype="float32")
    if wav.shape[1] == 1:
        wav = np.repeat(wav, 2, axis=1)
    elif wav.shape[1] > 2:
        wav = wav[:, :2]

    total_seconds = wav.shape[0] / float(native_sr)
    if total_seconds <= 0:
        raise ValueError(f"No audio found in {source_path!r}.")

    window_start_s, window_end_s = compute_time_window(
        mode, custom_time, total_seconds, duration_seconds)

    margin_seconds = 2.0
    encode_start_s = max(0.0, window_start_s - margin_seconds)
    encode_end_s = min(total_seconds, window_end_s + margin_seconds)
    start_sample = int(round(encode_start_s * native_sr))
    end_sample = int(round(encode_end_s * native_sr))
    clip = wav[start_sample:end_sample]
    if clip.shape[0] == 0:
        raise ValueError(
            "Computed an empty starting-point window; check the source audio and settings."
        )

    if native_sr != 48000:
        clip = _resample_audio_fft(clip, native_sr, 48000)

    device = model._dev
    Q = model.config.num_codebooks
    with torch.no_grad():
        wav_t = torch.from_numpy(clip).unsqueeze(0).to(device).float()  # [1,S,2]
        feats = encoder.forward_features(wav_t)                         # [1,T,256]
        codes = rvq_encode(feats, model.quant.float(), Q)               # [1,T,Q] raw ints @ 25Hz

    frame_rate = 25.0  # SpectroStream token rate (confirmed via magenta_rt/torch/finetune.py)
    lead_in_frames = int(round((window_start_s - encode_start_s) * frame_rate))
    window_frames = int(round((window_end_s - window_start_s) * frame_rate))
    window_frames = max(0, min(window_frames, codes.shape[1] - lead_in_frames))
    seed_codes = codes[:, lead_in_frames:lead_in_frames + window_frames]
    if seed_codes.shape[1] == 0:
        raise ValueError(
            "Computed an empty starting-point token window; check the source audio and settings."
        )
    return seed_codes.long()


class MRT2TorchBackend(Backend):
    """Uses the community PyTorch/transformers port of MRT2
    (magenta-community/magenta-realtime-2[-small]) instead of the original
    JAX implementation. Architecturally a sibling of MRT2Backend — same
    768-dim MusicCoCa embedding space, same per-frame notes/drums encoding
    for MIDI conditioning — so all the skew/scale/interpolation/MIDI helper
    functions above are reused completely unchanged. The differences are
    mechanical: style embeddings must be explicitly tokenized to 12 RVQ
    ints before generate() (rather than passed as raw floats), seeding is
    a plain per-job argument (no JAX-style recompile-on-reseed), and
    generate() returns a raw numpy waveform instead of a Waveform object
    (so audio is concatenated with numpy and written with soundfile).
    """

    name = "MRT2-Torch"
    SIZES = ["mrt2_base", "mrt2_small"]
    DEFAULT_TEMPERATURE = 1.3
    DEFAULT_GUIDANCE = 3.0
    SAMPLE_RATE = 48000
    REPO_IDS = {
        "mrt2_base": "magenta-community/magenta-realtime-2",
        "mrt2_small": "magenta-community/magenta-realtime-2-small",
    }

    def load(self, variant: str, deterministic: bool):
        self.variant = variant
        self.deterministic = deterministic
        self._dv_cache = None  # shared divergence opening (see run_divergent_units())

        if deterministic:
            # Must be set before torch/cuBLAS ever touches the GPU — cuBLAS
            # reads this at handle-creation time (the first CUDA matmul-type
            # op), not when use_deterministic_algorithms() is called. Since
            # this is the only place in the whole tool that imports torch,
            # setting it here, before `import torch`, is as early as it can
            # be within a single run. (It can't retroactively fix things if
            # this backend was already loaded non-deterministically earlier
            # in the same process — that would need a fresh restart.)
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

        try:
            import torch
            from transformers import AutoModel
            from huggingface_hub import snapshot_download
            import soundfile as sf
        except ImportError as e:
            raise ImportError(
                "Failed to import MRT2-Torch dependencies (torch / transformers / "
                "huggingface_hub / soundfile). Make sure you're running this in "
                "the MRT2-Torch virtualenv: pip install torch transformers "
                "sentencepiece soundfile huggingface_hub."
            ) from e

        self._torch = torch
        self._sf = sf

        repo_id = self.REPO_IDS.get(variant)
        if repo_id is None:
            raise ValueError(f"Unknown MRT2-Torch variant: {variant!r}")

        device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = torch.float32
        if device == "cuda":
            try:
                gpu_name = torch.cuda.get_device_name(0)
                cap = torch.cuda.get_device_capability(0)
                self.log(f"[MRT2-Torch] GPU: {gpu_name} (compute capability {cap[0]}.{cap[1]})")
            except Exception:
                pass
            try:
                bf16_ok = torch.cuda.is_bf16_supported()
            except Exception:
                bf16_ok = True  # can't check; don't second-guess a value we can't verify
            if bf16_ok:
                dtype = torch.bfloat16
            else:
                self.log(
                    "[MRT2-Torch] This GPU doesn't support bfloat16 natively — using "
                    "float32 instead. (bfloat16 on unsupported hardware runs emulated "
                    "rather than accelerated, which can be dramatically slower — this "
                    "was ruled out as the cause of any slowness on GPUs that do "
                    "support it natively, e.g. RTX 30xx/40xx, A100/H100.)"
                )

        if device == "cpu":
            self.log(
                "[MRT2-Torch] WARNING: torch.cuda.is_available() is False — "
                "running on CPU, which will be dramatically slower than GPU "
                "(expect minutes per job rather than seconds). If you have an "
                "NVIDIA GPU, this usually means the installed torch wheel is "
                "CPU-only. Check with: python -c \"import torch; "
                "print(torch.cuda.is_available())\" — if that prints False, "
                "reinstall with: pip install torch --index-url "
                "https://download.pytorch.org/whl/cu121 (matching your CUDA "
                "version; check with nvidia-smi)."
            )

        if deterministic:
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                pass
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Explicitly download (and hash-verify) the repo's files before ever
        # touching AutoModel/load_processor. sentencepiece's native Load()
        # has been observed to crash the whole process (a Windows access
        # violation, not a catchable Python exception) when given a
        # truncated/corrupted spm.model, so we'd rather have huggingface_hub
        # catch and re-fetch an incomplete file here — with a normal,
        # catchable exception on failure — than find out inside sentepiece.
        self.log(f"[MRT2-Torch] Verifying/downloading {repo_id} files...")
        try:
            snapshot_download(repo_id=repo_id)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download/verify {repo_id} from Hugging Face: {e}. "
                "If this keeps happening even right after a fresh download, "
                "it's more likely a local sentencepiece/protobuf install "
                "conflict than a bad download — see the module docstring "
                "for troubleshooting steps."
            ) from e
        self.log("[MRT2-Torch] Files verified.")

        self.log(f"[MRT2-Torch] Loading {repo_id} (device={device}, dtype={dtype})...")
        # Deliberately NOT passing dtype/torch_dtype into from_pretrained: on
        # some transformers versions that kwarg isn't consumed by
        # AutoModel/AutoConfig and instead gets stored as a raw attribute on
        # the config object, which then fails to JSON-serialize (a torch
        # dtype isn't JSON-serializable) as soon as transformers tries to
        # log the config's repr. Loading without it and casting afterward
        # via .to() sidesteps that version-dependent kwarg-name issue
        # entirely (the checkpoint's saved dtype gets converted regardless).
        model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
        model = model.to(device=device, dtype=dtype).eval()
        model.load_processor()
        t_compile = time.time()
        try:
            model.compile_steps()
            self.log(f"[MRT2-Torch] compile_steps() completed in {time.time() - t_compile:.1f}s.")
        except Exception as e:
            self.log(f"[MRT2-Torch] compile_steps() skipped ({e}).")

        self.model = model
        self.style_adapter = _ProcessorStyleAdapter(model.processor)
        self._start_point_encoder = None
        self._start_point_rvq_encode = None
        self.log("[MRT2-Torch] Model ready.")

    def _ensure_start_point_encoder(self):
        """Lazily load+cache the SpectroStream encoder used to turn a
        starting-point audio file into prefill_f() seed tokens — fetched
        once per backend instance (not once per job), the same
        huggingface_hub mechanism as the main checkpoint. See
        encode_start_point_tokens_mrt2torch() / _build_spectrostream_encoder_tools()
        docstrings for what's being loaded and why, and MaRTiNE's project
        notes on the standalone mrt2_torch_prefill_probe.py research script
        that first confirmed this mechanism actually works."""
        if self._start_point_encoder is not None:
            return
        torch = self._torch
        model = self.model
        self.log("[MRT2-Torch] Loading SpectroStream encoder for starting point "
                  "(one-time; cached for the rest of this run)...")
        from huggingface_hub import hf_hub_download
        encoder_weights_path = hf_hub_download(
            repo_id="google/magenta-realtime-2",
            filename="resources/spectrostream/encoder.safetensors",
        )
        ss_module = _resolve_cached_spectrostream_module(model)
        _, rvq_encode, load_spectrostream_encoder = _build_spectrostream_encoder_tools(ss_module)
        encoder = load_spectrostream_encoder(encoder_weights_path, dtype=torch.float32)
        self._start_point_encoder = encoder.to(model._dev).eval()
        self._start_point_rvq_encode = rvq_encode
        self.log("[MRT2-Torch] SpectroStream encoder ready.")

    @contextlib.contextmanager
    def _capture_codes(self, wanted: bool):
        """Keep the first generated token frames, which generate() doesn't
        return, by listening in on its call to the audio decoder. The audio
        itself is untouched."""
        self._join_new = []
        if not wanted or not hasattr(self.model, "decode_stream"):
            yield
            return
        model, original = self.model, self.model.decode_stream

        def listening(new_codes, *args, **kwargs):
            if sum(c.shape[1] for c in self._join_new) < COMPOSITE_NEW_FRAMES:
                self._join_new.append(new_codes.detach().clone())
            return original(new_codes, *args, **kwargs)

        model.decode_stream = listening
        try:
            yield
        finally:
            del model.decode_stream

    def _decode_join(self):
        """Decode the seed's last frames and the first generated ones in one
        go: (audio, sample where the generated part starts)."""
        if self._join_seed is None or not self._join_new:
            raise RuntimeError("the tokens around the join weren't available")
        new = self._torch.cat(self._join_new, dim=1)[:, :COMPOSITE_NEW_FRAMES]
        codes = self._torch.cat([self._join_seed.to(new.device, new.dtype), new], dim=1)
        wav = self.model.decode_stream(codes, self.model.init_decode_state())
        return _to_numpy_wav(wav.float()), self._join_seed.shape[1] * COMPOSITE_FRAME

    def _torch_composite(self, path, mode, custom_time, duration, full_wav):
        if path and self.write_composite:
            # generate() writes its audio at half level (_float_to_int16()).
            self._make_composite(path, mode, custom_time, float(duration) if duration else 8.0,
                                 full_wav, self._decode_join, gain=0.5)

    def _build_start_point_state(self, style_tokens, start_point_path, start_point_mode,
                                  start_point_time, start_point_duration,
                                  guidance, cfg_notes, cfg_drums, seed):
        """Build a generate()-ready state dict prefilled from a starting-
        point audio file, via prefill_f() — see encode_start_point_tokens_mrt2torch()
        for how the seed tokens are produced. The prefill step's own
        conditioning always uses notes=None/drums=None: it represents the
        seed audio, which predates anything a MIDI file might drive
        afterward, so it has no notes/drums of its own to encode."""
        model = self.model
        torch = self._torch
        self._ensure_start_point_encoder()
        duration = float(start_point_duration) if start_point_duration else 8.0
        seed_codes = encode_start_point_tokens_mrt2torch(
            model, self._start_point_encoder, self._start_point_rvq_encode,
            start_point_path, start_point_mode, start_point_time, duration,
        )
        cond = model._resolve_conditioning(
            style_tokens, None, None, float(guidance), float(cfg_notes), float(cfg_drums))
        source_frame = model.depthformer.encode(cond).to(model._dt)
        dstate = model.depthformer.decoder.init_streaming_f(1, model._dev, model._dt)
        seed_frames = model.prefill_f(dstate, source_frame, seed_codes.to(model._dev))
        self._join_seed = (seed_frames[:, -COMPOSITE_SEED_FRAMES:]
                           if self.write_composite and seed_frames is not None else None)
        gen = torch.Generator(device=model._dev).manual_seed(seed)
        return {"dstate": dstate, "gen": gen, "decode_state": model.init_decode_state()}

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra):
        # crossfade is MRT1-only; retained in the job spec for filename parity.
        # Style-from-audio now works on this backend too — see
        # load_style_audio_slice_mrt2torch() for the mechanism and
        # MaRTiNE's project notes for how it was verified (a standalone
        # probe script, mrt2_torch_style_audio_probe.py, before being wired
        # in here). Starting point is likewise confirmed-working (via
        # prefill_f()); see encode_start_point_tokens_mrt2torch().
        # inference_mode() disables autograd graph-building for everything
        # in this block (embedding, tokenizing, and every generate() call).
        # Without it, PyTorch tracks gradients for a backward pass that
        # will never happen — extra memory and compute overhead on every
        # single call, and a common cause of PyTorch inference being
        # unexpectedly slow. Harmless to nest even if generate() already
        # does this internally.
        with self._torch.inference_mode(), self._capture_codes(
                bool(start_point_path) and self.write_composite):
            model = self.model
            frames_per_chunk = int(extra.get("frames_per_chunk", MRT2Backend.FRAMES_PER_CHUNK_DEFAULT))

            # style_audio_path may be a CSV embedding (raw array, bypassing
            # self.style_adapter entirely) or a real audio-file source,
            # embedded via self.style_adapter -> model.processor.embed()
            # (which dispatches to the audio tower for a (samples, sr)
            # tuple) the same way text is.
            prompt_a_source = text_prompt
            if style_audio_path:
                if style_audio_source_type == "csv":
                    prompt_a_source = load_style_csv_embedding(style_audio_path)
                else:
                    prompt_a_source = load_style_audio_slice_mrt2torch(
                        style_audio_path, style_audio_mode, style_audio_time,
                        style_audio_duration,
                    )
            style_emb = compute_style_embedding(self.style_adapter, prompt_a_source, prompt_b, alpha, interpolate)
            modified_emb = intervene(style_emb, skews, zero_out, 0, global_scale=global_scale)
            # generate() only accepts a text string or pre-tokenized 12 RVQ ints
            # for style — not a raw embedding — so tokenize explicitly here.
            style_tokens = _to_int_tokens(model.processor.tokenize(modified_emb))
            self._note_tokens("MRT2-Torch", style_tokens)

            if midi_path:
                # Same frame-by-frame requirement as MRT2Backend: one frame of
                # notes/drums conditioning per generate() call, state threaded
                # through. Unlike the JAX backend, seed doesn't require a
                # recompile — it's just consumed once, on the first (state=None)
                # call, and carried forward inside state afterward.
                frames_notes, frames_drums = midi_to_frames(
                    midi_path, duration=midi_duration, start_time=midi_start_time,
                    onset_window_frames=midi_onset_window, use_free_token=midi_use_free_token,
                )
                num_frames = len(frames_notes)
                self.log(f"[MRT2-Torch] MIDI: {os.path.basename(midi_path)} -> "
                         f"{num_frames} frames ({num_frames / MIDI_FRAME_RATE:.2f}s)")

                state = None
                if start_point_path:
                    state = self._build_start_point_state(
                        style_tokens, start_point_path, start_point_mode,
                        start_point_time, start_point_duration,
                        guidance, cfg_notes, cfg_drums, seed,
                    )
                chunks = []
                checkpoint_every = max(1, num_frames // 10)
                for i, (notes, drums) in enumerate(zip(frames_notes, frames_drums)):
                    wav, state = model.generate(
                        style=style_tokens,
                        notes=notes,
                        drums=drums,
                        state=state,
                        temperature=float(temperature),
                        top_k=topk,
                        cfg_musiccoca=float(guidance),
                        cfg_notes=float(cfg_notes),
                        cfg_drums=float(cfg_drums),
                        frames=1,
                        seed=seed,
                    )
                    chunks.append(_to_numpy_wav(wav))
                    if (i + 1) % checkpoint_every == 0 or (i + 1) == num_frames:
                        self.log(f"[MRT2-Torch]   ...{i + 1}/{num_frames} frames generated")

                full_wav = np.concatenate(chunks, axis=0)
                self._torch_composite(start_point_path, start_point_mode, start_point_time,
                                      start_point_duration, full_wav)
                seconds = full_wav.shape[0] / self.SAMPLE_RATE
                return full_wav, seconds, self.SAMPLE_RATE

            # Non-MIDI path: batches of frames_per_chunk frames per call, as with MRT2Backend.
            state = None
            if start_point_path:
                state = self._build_start_point_state(
                    style_tokens, start_point_path, start_point_mode,
                    start_point_time, start_point_duration,
                    guidance, cfg_notes, cfg_drums, seed,
                )
            chunks = []
            for i in range(num_chunks):
                wav, state = model.generate(
                    style=style_tokens,
                    state=state,
                    temperature=float(temperature),
                    top_k=topk,
                    cfg_musiccoca=float(guidance),
                    cfg_notes=float(cfg_notes),
                    cfg_drums=float(cfg_drums),
                    frames=frames_per_chunk,
                    seed=seed,
                )
                chunks.append(_to_numpy_wav(wav))

            full_wav = np.concatenate(chunks, axis=0)
            self._torch_composite(start_point_path, start_point_mode, start_point_time,
                                  start_point_duration, full_wav)
            seconds = full_wav.shape[0] / self.SAMPLE_RATE
            return full_wav, seconds, self.SAMPLE_RATE

    def write(self, audio_obj, path: str):
        self._sf.write(path, audio_obj, self.SAMPLE_RATE)


# =====================================================================
# MRT3 (Magenta RealTime 3, via magenta-rt 3.0.x's JAX MagentaRTSystem)
# =====================================================================
# MRT3 is an audio-to-audio accompaniment model: per 40 ms frame it takes
# 12 MusicCoCa style tokens (the same 768-dim embedding space as MRT1/MRT2,
# so every style experiment above carries over), 8 SpectroStream tokens of
# an *input* track, a target role, and three guidance values (style,
# input audio, role) that are fed in as tokens rather than run as a
# second pass. With no input track, the input is masked and MRT3 behaves
# like a plain style-prompted generator.
#
# Google's own MRT3 examples use the Apple-only MLX export; this backend
# instead uses the JAX reference model, with three additions verified by
# the standalone mrt3_probe.py on an RTX 4070 (12 GB) before being built
# in here:
#   * an optional half-precision loader (transformer weights cast to
#     bfloat16 one tensor at a time; the model computes in bfloat16
#     anyway), which is what makes it fit a 12 GB card;
#   * an explicit sampling seed (3.0.0 hardcodes PRNGKey(0)), using the
#     same recompile-on-reseed trick as MRT2Backend;
#   * input-audio encoding in JAX (Google ships only an MLX encoder),
#     built from magenta_rt's own SpectroStream module definition and
#     checked against Google's published silence tokens.

MRT3_SAMPLE_RATE = 48000
MRT3_FRAME_RATE = 25
MRT3_FRAME_SAMPLES = MRT3_SAMPLE_RATE // MRT3_FRAME_RATE  # 1920
MRT3_MIX_BASE_OFFSET = 7  # frames (~280 ms); MRT3 plays roughly this far ahead of its input
MRT3_ROLE_CHOICES = ("bass", "drums", "other", "bass+drums", "bass+other",
                     "drums+other", "bass+drums+other", "masked")

# Guidance values are fed to MRT3 as discrete tokens, so anything between
# steps is rounded (exactly as magenta_rt's discretize_cfg() does). These
# are used to snap swept values in build_job_list(), so jobs that would be
# identical aren't rendered twice under different names.
MRT3_CFG_STYLE_GRID = (0.2, -1.0, 4.0)   # step, min, max
MRT3_CFG_AUDIO_GRID = (0.1, 0.0, 2.0)
MRT3_CFG_ROLE_GRID = (0.2, -1.0, 4.0)


def mrt3_snap_cfg(value: float, grid: Tuple[float, float, float]) -> float:
    step, lo, hi = grid
    v = min(hi, max(lo, float(value)))
    return round(lo + round((v - lo) / step) * step, 4)


def _mrt3_allow_stereo_stft(ssmod, sl):
    """magenta-rt 3.0.0's JAX STFT front end declares mono input and tiles
    mono to both channels; its own post-processing handles a stereo STFT
    correctly, only the input check is too strict (the declared spec is
    also used for internal shape inference, so it's left as is). Switch
    off just that check so true stereo can be encoded. Stereo bins end up
    as re/im per channel, the same layout as the MRT2-Torch encoder used
    for starting points above. Verified in mrt3_probe.py: stereo silence
    encodes to Google's published SILENT_SPECTROSTREAM_TOKENS."""
    orig = ssmod.spectrostream_stft_config
    if getattr(orig, "_martine_stereo", False):
        return

    def patched(*a, **kw):
        cfg = orig(*a, **kw)
        layers = list(cfg.layers)
        layers[1] = dataclasses.replace(layers[1], validate_input_spec=False)
        return dataclasses.replace(cfg, layers=layers)

    patched._martine_stereo = True
    ssmod.spectrostream_stft_config = patched


class MRT3InputEncoder:
    """JAX SpectroStream (waveform -> RVQ codes) built from magenta_rt's own
    module definition, with weights from resources/spectrostream/*.safetensors
    and, for the quantizer codebooks if needed, the mrt3_base checkpoint's
    own 'soundstream' subtree."""

    def __init__(self, model_params, log: Callable[[str], None], rvq_levels: int = 8,
                 mono: bool = False):
        import jax
        import flax.linen as nn
        import flax.traverse_util as flaxtu
        import safetensors.flax as safetensors_flax
        import sequence_layers.jax as sl
        from magenta_rt import paths
        from magenta_rt.jax import spectrostream as ssmod

        self.mono = mono
        self.rvq_levels = rvq_levels
        if not mono:
            _mrt3_allow_stereo_stft(ssmod, sl)
        cfg = ssmod.stft_spectrostream_40ms_generic_48khz_stereo_config(
            encoded_truncation_level=rvq_levels, use_unique_codes=False)
        self.module = cfg.make()

        dummy_shape = (1, MRT3_FRAME_SAMPLES * 4) if mono else (1, MRT3_FRAME_SAMPLES * 4, 2)
        dummy = sl.Sequence.from_values(np.zeros(dummy_shape, np.float32))
        shapes = nn.meta.unbox(jax.eval_shape(
            lambda: self.module.init(jax.random.PRNGKey(0), dummy, training=False,
                                     method="waveform_to_codes")))
        expected = {k: v for k, v in flaxtu.flatten_dict(shapes).items()
                    if len(k) > 1 and k[1] in ("encoder", "quantizer")}

        cands = {}
        for fname in ("encoder.safetensors", "quantizer.safetensors"):
            p = paths.spectrostream_dir() / fname
            if p.exists():
                for k, v in safetensors_flax.load_file(str(p)).items():
                    parts = tuple(k.split("/"))
                    cands.setdefault(parts[1:] if parts[0] == "params" else parts, v)
        for k, v in flaxtu.flatten_dict(model_params).items():
            if "soundstream" in k:
                cands.setdefault(k[k.index("soundstream") + 1:], v)

        params, problems = {}, []
        for k, sd in expected.items():
            v = cands.get(k[1:])
            if (v is not None and k[-2:] == ("quantizer", "embedding") and v.ndim == 3
                    and tuple(v.shape[1:]) == tuple(sd.shape[1:])
                    and rvq_levels <= v.shape[0] < sd.shape[0]):
                # RVQ is sequential, so only the first rvq_levels codebooks matter.
                v = np.concatenate([np.asarray(v), np.zeros(
                    (sd.shape[0] - v.shape[0],) + tuple(v.shape[1:]), np.asarray(v).dtype)])
            if v is None:
                problems.append("missing " + "/".join(k))
            elif tuple(v.shape) != tuple(sd.shape):
                problems.append(f"{'/'.join(k)}: have {tuple(v.shape)}, need {tuple(sd.shape)}")
            else:
                params[k] = v
        if problems:
            raise RuntimeError("Could not map SpectroStream encoder weights onto the JAX "
                               "module: " + "; ".join(problems[:5]))
        self.params = flaxtu.unflatten_dict(params)

        def _encode(params, values):
            seq = sl.Sequence.from_values(values)
            return self.module.apply(params, seq, training=False,
                                     method="waveform_to_codes").values
        self._encode = jax.jit(_encode)

    def encode(self, samples: np.ndarray, delay: int = 0, block_frames: int = 500,
               overlap_frames: int = 50) -> np.ndarray:
        """samples [N, 2] float32 at 48 kHz -> int64 codes [frames, rvq_levels],
        aligned so row i describes input frame i + delay. Encoding the whole
        clip in one pass has no step latency (Google's frame-by-frame MLX
        encoder does, hence its dropped first output), so delay=0 matches
        Google's alignment; delay > 0 feeds the model input that many
        frames early, i.e. a lookahead. Long inputs are encoded in blocks (20 s by default) with a
        2 s lead-in that is discarded, so memory stays bounded; the encoder
        is causal with a short receptive field, so the result matches a
        single pass."""
        fs = MRT3_FRAME_SAMPLES
        n_frames = samples.shape[0] // fs
        out = []
        s = 0
        while s < n_frames:
            e = min(n_frames, s + block_frames)
            a = max(0, s - overlap_frames)
            seg_end = min(n_frames, e + delay)
            seg = samples[a * fs: seg_end * fs]
            x = seg.mean(axis=1) if self.mono else seg
            codes = np.asarray(self._encode(self.params, x[None].astype(np.float32)))[0]
            codes = codes[:, : self.rvq_levels].astype(np.int64)[delay:]
            out.append(codes[s - a: e - a])
            s = e
        if not out:
            return np.zeros((0, self.rvq_levels), np.int64)
        return np.concatenate(out, axis=0)


class _TFLiteTap:
    """Stands in for one of MusicCoCa's TFLite interpreters, passing every
    call through but letting us alter one input or output on the way.
    Used by mrt3_text_hooks() so Google's own text-embedding code runs
    unchanged, with only the values we mean to change being changed."""

    def __init__(self, interp, on_get=None, on_set=None):
        self._interp = interp
        self._on_get = on_get
        self._on_set = on_set

    def get_tensor(self, index):
        value = self._interp.get_tensor(index)
        return self._on_get(index, value) if self._on_get else value

    def set_tensor(self, index, value):
        if self._on_set:
            value = self._on_set(index, value)
        return self._interp.set_tensor(index, value)

    def __getattr__(self, name):
        return getattr(self._interp, name)


@contextlib.contextmanager
def mrt3_text_hooks(style_model, pre_skews, noise_scale: float, log=None):
    """While active, MusicCoCa text embeddings get:
      - pre_skews ([dim, magnitude] pairs) added to the raw text-encoder
        output, i.e. before the text->audio mapper (or, with the mapper
        off, before the final L2 normalization);
      - the mapper's random noise input multiplied by noise_scale
        (1 = Google's behavior, 0 = no noise).
    Audio embeddings are untouched. Implemented by temporarily wrapping
    the (cached) text-encoder and mapper interpreters."""
    pre_skews = [list(p) for p in (pre_skews or []) if p[1] != 0]
    noise_scale = float(noise_scale)
    saved = {}
    stats = {"raw_norms": []}
    try:
        if pre_skews:
            enc = style_model._text_encoder
            out_index = enc.get_output_details()[0]["index"]

            def add_skews(index, value):
                if index != out_index:
                    return value
                v = np.array(value, dtype=np.float32, copy=True)
                flat = v.reshape(-1)
                stats["raw_norms"].append(float(np.linalg.norm(flat)))
                for dim, mag in pre_skews:
                    flat[int(dim)] += float(mag)
                return v

            saved["_text_encoder"] = enc
            style_model.__dict__["_text_encoder"] = _TFLiteTap(enc, on_get=add_skews)
        if noise_scale != 1.0:
            mapper = style_model._mapper
            noise_index = mapper.get_input_details()[1]["index"]

            def scale_noise(index, value):
                if index != noise_index:
                    return value
                return (np.asarray(value, dtype=np.float32) * noise_scale).astype(np.float32)

            saved["_mapper"] = mapper
            style_model.__dict__["_mapper"] = _TFLiteTap(mapper, on_set=scale_noise)
        yield stats
    finally:
        for name, interp in saved.items():
            style_model.__dict__[name] = interp
        if log and stats["raw_norms"]:
            log("[MRT3] Raw text-embedding norm before pre-mapper skew: "
                + ", ".join(f"{n:.3f}" for n in stats["raw_norms"]))


class _MRT3StyleAdapter:
    """Lets the shared compute_style_embedding() pass MRT3's text->audio
    "mapper" options, pre-mapper skews and mapper noise scale for text
    prompts (audio/CSV sources are unaffected)."""

    def __init__(self, model, use_mapper: bool, mapper_seed: int,
                 pre_skews=None, noise_scale: float = 1.0, log=None):
        self._model = model
        self._use_mapper = use_mapper
        self._mapper_seed = mapper_seed
        self._pre_skews = [list(p) for p in (pre_skews or []) if p[1] != 0]
        self._noise_scale = float(noise_scale) if use_mapper else 1.0
        self._log = log

    def embed_style(self, source):
        if isinstance(source, str):
            if self._pre_skews or self._noise_scale != 1.0:
                with mrt3_text_hooks(self._model._style_model, self._pre_skews,
                                     self._noise_scale, log=self._log):
                    emb = self._model.embed_style(source, use_mapper=self._use_mapper,
                                                  seed=self._mapper_seed)
            else:
                emb = self._model.embed_style(source, use_mapper=self._use_mapper,
                                              seed=self._mapper_seed)
        else:
            emb = self._model.embed_style(source)
        return np.asarray(emb, dtype=np.float32).reshape(-1)


class MRT3Backend(Backend):
    name = "MRT3"
    SIZES = ["mrt3_base"]
    FRAMES_PER_CHUNK_DEFAULT = 50
    DEFAULT_TEMPERATURE = 1.0
    DEFAULT_GUIDANCE = 1.4   # style guidance
    DEFAULT_TOPK = 30
    HF_REPO = "google/magenta-realtime-3"
    HF_REVISION = "mrt3-3.0.0"

    def __init__(self, log: Callable[[str], None]):
        super().__init__(log)
        self.bf16 = True   # set from the GUI before load()
        self._encoder = None
        self._input_cache = {}
        self._last_mix = None
        self._last_sum = None
        self.write_sum_mix = False  # set from the GUI before each run

    def load(self, variant: str, deterministic: bool):
        self.variant = variant
        self.deterministic = deterministic
        self._dv_cache = None  # shared divergence opening (see run_divergent_units())

        # Allocate GPU memory on demand: preallocating most of the card (JAX's
        # default, and MRT2Backend's deterministic setting) was what failed on
        # a 12 GB RTX 4070 under WSL2 in testing.
        os.environ["JAX_PLATFORM_NAME"] = "gpu"
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
        os.environ["JAX_DISABLE_JIT"] = "0"
        if deterministic:
            os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"

        try:
            import functools
            import jax
            import jax.numpy as jnp
            import magenta_rt
            from magenta_rt.jax import system
            from magenta_rt.jax import model as model_configs
            from magenta_rt import audio, paths
        except ImportError as e:
            raise ImportError(
                "Failed to import MRT3 dependencies (magenta_rt 3.x with JAX). Make "
                "sure you're running this in the MRT3 virtualenv: "
                'pip install "magenta-rt[jax]==3.0.0" && pip install -U "jax[cuda12]".'
            ) from e
        if (not hasattr(system, "MagentaRTSystem")
                or variant not in getattr(model_configs, "MODEL_REGISTRY", {})):
            raise ImportError(
                f"This virtualenv's magenta-rt ({getattr(magenta_rt, '__version__', '?')}) "
                f"has no {variant!r} model. MRT3 needs magenta-rt 3.0.0 or later, in its "
                f"own virtualenv (not the MRT2 one, which must stay on 2.0.2).")
        self.log(f"[MRT3] magenta-rt {getattr(magenta_rt, '__version__', '?')}; "
                 f"JAX devices: {jax.devices()}")

        self._jax = jax
        self._audio = audio
        self._ensure_files(paths)
        jax.config.update("jax_default_prng_impl", "rbg")

        if self.bf16:
            self._install_bf16_loader(system)

        class SeededMagentaRTSystem(system.MagentaRTSystem):
            """MagentaRTSystem with an explicit sampling seed. Mirrors
            3.0.0's own _compile() except for the 'random' PRNG key."""

            def __init__(self, *args, seed=0, **kwargs):
                self._rng_seed = seed
                super().__init__(*args, **kwargs)

            def _compile(self):
                if self._jit_streaming_step is not None:
                    return
                input_channel_spec = jax.ShapeDtypeStruct([self._num_channels], jnp.int32)
                rngs = {
                    "params": jax.random.PRNGKey(42),
                    "random": jax.random.PRNGKey(self._rng_seed),
                }

                @jax.jit
                def _init_state(params, constants):
                    return self._sampler.apply(
                        params, 1, input_channel_spec,
                        constants=constants, training=False, rngs=rngs,
                        method=self._sampler.get_initial_state,
                    )

                @functools.partial(jax.jit, donate_argnums=(3,))
                def _streaming_step(params, x, constants, state):
                    return self._sampler.apply(
                        params, x=x, state=state, constants=constants,
                        training=False, rngs=rngs,
                        method=self._sampler.step_with_emits,
                    )

                self._jit_init_state = _init_state
                # Kept for the negative-prompt step, compiled on first use
                # (see neg_guided_generate()).
                self._raw_streaming_step = _streaming_step
                self._jit_streaming_step_neg = None
                conditioning = {c.key: [-1] * c.rvq_truncation_level
                                for c in self._model.input_configs}
                block, constants = self._build_conditioning(conditioning)
                state = self._jit_init_state(self._params, {})
                self._jit_streaming_step = _streaming_step.lower(
                    self._params, block, constants, state).compile()

            def reseed(self, seed):
                self._rng_seed = seed
                self._jit_streaming_step = None
                self._jit_init_state = None
                self._compile()

            def generate_neg(self, conditioning, neg_conditioning, neg_scale, frames=25,
                             state=None, cfg_scales=None, temperature=None, top_k=None):
                """generate() (token conditioning only) with a negative
                conditioning steered away from with strength neg_scale."""
                block, constants = self._build_conditioning(
                    conditioning, cfg_scales, temperature, top_k)
                neg_block, _ = self._build_conditioning(
                    neg_conditioning, cfg_scales, temperature, top_k)
                return neg_guided_generate(self, block, constants, neg_block, neg_scale,
                                           frames, state, system.sl, audio)

        self.log(f"[MRT3] Loading {variant} ({'bfloat16' if self.bf16 else 'float32'} "
                 f"transformer weights) and compiling...")
        t0 = time.time()
        self.model = SeededMagentaRTSystem(
            size=variant, seed=0,
            temperature=self.DEFAULT_TEMPERATURE, top_k=self.DEFAULT_TOPK,
            cfg_scales={"musiccoca": self.DEFAULT_GUIDANCE, "audio": 0.6, "role": 3.6},
        )
        self.current_seed = 0
        self._encoder = None
        self._input_cache = {}
        self.log(f"[MRT3] Model ready ({time.time() - t0:.1f}s).")

    def _ensure_files(self, paths):
        needed = [paths.checkpoints_dir() / f"{self.variant}.safetensors",
                  paths.musiccoca_dir(),
                  paths.spectrostream_dir() / "encoder.safetensors"]
        if all(p.exists() for p in needed):
            self.log(f"[MRT3] Model files found under {paths.magenta_home()}.")
            return
        from huggingface_hub import snapshot_download
        self.log(f"[MRT3] Model files not found — downloading {self.HF_REPO}@"
                 f"{self.HF_REVISION} (~10.5 GB) into {paths.magenta_home()}...")
        snapshot_download(
            repo_id=self.HF_REPO, revision=self.HF_REVISION,
            local_dir=str(paths.magenta_home()),
            allow_patterns=[f"checkpoints/{self.variant}.safetensors",
                            "resources/musiccoca/*", "resources/spectrostream/*"],
        )
        self.log("[MRT3] Download complete.")

    def _install_bf16_loader(self, system):
        """Read the checkpoint one tensor at a time, casting the transformer
        ('depthformer') weights to bfloat16 and moving each to the GPU before
        reading the next: ~5 GB of GPU memory instead of ~9.5 GB, and only
        one tensor's worth of system RAM at a time (WSL2's default memory
        limit can't hold the whole 9.5 GB checkpoint at once)."""
        jax = self._jax
        import jax.numpy as jnp
        import flax.traverse_util as flaxtu
        from safetensors import safe_open
        log = self.log

        def _load_bf16(path):
            flat = {}
            n16 = n32 = 0
            with safe_open(str(path), framework="numpy") as f:
                for k in f.keys():
                    v = f.get_tensor(k)
                    if "depthformer" in k and np.issubdtype(v.dtype, np.floating):
                        n16 += v.nbytes // 2
                        v = v.astype(jnp.bfloat16)
                    else:
                        n32 += v.nbytes
                    flat[tuple(k.split("/"))] = jax.device_put(v)
                    del v
            log(f"[MRT3] {n16 / 2**30:.2f} GiB of transformer weights loaded as bfloat16; "
                f"{n32 / 2**30:.2f} GiB as stored.")
            return flaxtu.unflatten_dict(flat)

        system._load_jax_weights = _load_bf16

    def _get_input(self, path: str, start: float, duration: Optional[float], delay: int):
        """Load, slice, resample and encode an input track (cached per
        file/window, so a sweep re-encodes each input only once). The clip is
        encoded with no delay and the delay is applied by slicing: encoding
        is causal, so this is identical to encoding with the delay, and an
        encoder delay sweep doesn't re-encode."""
        key = (path, start, duration)
        if key in self._input_cache:
            tokens, wav = self._input_cache[key]
            return tokens[delay:], wav
        import soundfile as sf
        wav, sr = sf.read(path, always_2d=True, dtype="float32")
        wav = np.repeat(wav, 2, axis=1) if wav.shape[1] == 1 else wav[:, :2]
        a = int(round(start * sr))
        if a >= wav.shape[0]:
            raise ValueError(f"Input start time {start}s is beyond the end of {path!r}.")
        b = wav.shape[0] if duration is None else min(wav.shape[0], a + int(round(duration * sr)))
        wav = wav[a:b]
        if sr != MRT3_SAMPLE_RATE:
            wav = _resample_audio_fft(wav, sr, MRT3_SAMPLE_RATE)
        if self._encoder is None:
            try:
                self._encoder = MRT3InputEncoder(self.model._params, self.log)
                self.log("[MRT3] Input encoder ready (stereo).")
            except Exception as e:
                self.log(f"[MRT3] Stereo input encoder failed ({type(e).__name__}: {e}); "
                         f"using mono.")
                self._encoder = MRT3InputEncoder(self.model._params, self.log, mono=True)
        t0 = time.time()
        tokens = self._encoder.encode(wav, delay=0)
        self.log(f"[MRT3] Encoded {os.path.basename(path)} ({wav.shape[0] / MRT3_SAMPLE_RATE:.1f}s) "
                 f"-> {tokens.shape[0]} frames in {time.time() - t0:.1f}s.")
        self._input_cache = {key: (tokens, wav)}  # keep only the latest, to bound memory
        return tokens[delay:], wav

    def run_job(self, skews, text_prompt, temperature, topk, guidance, seed,
                num_chunks, crossfade, zero_out, cfg_notes, cfg_drums,
                global_scale, prompt_b, alpha, interpolate,
                midi_path, midi_duration, midi_start_time, midi_onset_window,
                midi_use_free_token, start_point_path, start_point_mode,
                start_point_time, start_point_duration, style_audio_path, style_audio_mode,
                style_audio_time, style_audio_duration, style_audio_source_type,
                extra):
        # MIDI and starting point have no MRT3 equivalent (build_job_list
        # already refuses both for MRT3; guarded here in case run_job is
        # ever called directly). crossfade/cfg_notes/cfg_drums are unused.
        if midi_path or start_point_path:
            raise ValueError("MIDI conditioning and starting point aren't supported on MRT3.")
        from magenta_rt.config import MUSICCOCA, ROLE, INPUT_SPECTROSTREAM
        model = self.model
        m3 = dict(extra.get("mrt3") or {})
        self._last_mix = None
        self._last_sum = None

        if seed != self.current_seed:
            self.log(f"[MRT3] Reseeding to {seed} (recompiling, ~30s)...")
            model.reseed(seed)
            self.current_seed = seed

        prompt_a_source = text_prompt
        if style_audio_path:
            if style_audio_source_type == "csv":
                prompt_a_source = load_style_csv_embedding(style_audio_path)
            else:
                prompt_a_source = load_style_audio_slice(
                    model, style_audio_path, style_audio_mode, style_audio_time,
                    style_audio_duration if style_audio_duration is not None else 10.0,
                )
        adapter = _MRT3StyleAdapter(model, bool(m3.get("use_mapper", True)),
                                    int(m3.get("mapper_seed", 0)),
                                    pre_skews=m3.get("pre_skews") or [],
                                    noise_scale=float(m3.get("noise_scale", 1.0)),
                                    log=self.log)
        style_emb = compute_style_embedding(adapter, prompt_a_source, prompt_b, alpha, interpolate)
        modified_emb = intervene(style_emb, skews, zero_out, 0, global_scale=global_scale)

        tokens = [int(t) for t in np.asarray(model.tokenize_style(
            np.asarray(modified_emb, np.float32))).reshape(-1)]
        tokens = (tokens + [-1] * 12)[:12]
        levels = int(m3.get("style_rvq_levels", 6))
        tokens[levels:] = [-1] * (12 - levels)
        unedited = list(tokens)

        # Negative prompt / token edits. Edits are applied after the Style
        # RVQ levels cut, so an edited or donor level above it still counts.
        # Negative and donor prompts are embedded like the positive one
        # (same mapper settings, but none of its skews or pre-mapper skews,
        # only their own skews); the negative is cut to the same levels. The
        # 'unskewed positive' is the job's own prompt without the skews and
        # pre-mapper skews.
        tok = extra.get("tok") or {}
        neg_tokens = None
        if style_tokens_active(tok):
            neg_adapter = _MRT3StyleAdapter(model, bool(m3.get("use_mapper", True)),
                                            int(m3.get("mapper_seed", 0)), pre_skews=[],
                                            noise_scale=float(m3.get("noise_scale", 1.0)))

            def _unskewed():
                emb = (compute_style_embedding(neg_adapter, prompt_a_source, prompt_b, alpha,
                                               interpolate)
                       if adapter._pre_skews else style_emb)
                return intervene(emb, [], zero_out, 0, global_scale=global_scale)

            aux = make_aux_embedding(
                neg_adapter, _unskewed,
                lambda path: load_style_audio_slice(model, path, "head", 0.0, 10.0))
            pos_tokens, neg_tokens = build_job_style_tokens(
                tok, tokens, aux, model.tokenize_style, 12,
                neg_levels_kept=levels, log=self.log, tag="MRT3",
                resolve=neighbour_resolver("MRT3", lambda: model._style_model))
            if pos_tokens is not None:
                tokens = pos_tokens
            self._note_tokens("MRT3", unedited, pos_tokens, neg_tokens, logged=True)
        else:
            self._note_tokens("MRT3", unedited)
        neg_scale = float(tok.get("neg_scale") or 0.0)
        if neg_tokens is not None:
            self.log(f"[MRT3] Negative style ({describe_aux_style(tok, 'neg')}), strength {neg_scale} "
                     f"(runs the model twice per step"
                     + ("; compiling the guided step first, ~30s)."
                        if getattr(model, "_jit_streaming_step_neg", None) is None else ")."))

        role = m3.get("role", "masked")
        role_tok = [-1] if role in (None, "", "masked") else [MRT3_ROLE_CHOICES.index(role)]
        cfg_scales = {"musiccoca": float(guidance), "audio": float(m3.get("cfg_audio", 0.6)),
                      "role": float(m3.get("cfg_role", 3.6))}
        cond = {MUSICCOCA.key: tokens, ROLE.key: role_tok}
        gen_kw = dict(cfg_scales=cfg_scales, temperature=float(temperature), top_k=int(topk))

        def _gen(frames, state):
            if neg_tokens is None:
                return model.generate(conditioning=cond, frames=frames, state=state, **gen_kw)
            neg_cond = dict(cond)
            neg_cond[MUSICCOCA.key] = neg_tokens
            return model.generate_neg(cond, neg_cond, neg_scale, frames=frames, state=state,
                                      **gen_kw)

        chunks = []
        input_path = m3.get("input_path")
        if input_path:
            in_tokens, in_wav = self._get_input(
                input_path, float(m3.get("input_start", 0.0)), m3.get("input_duration"),
                int(m3.get("encoder_delay", 0)))
            n = len(in_tokens)
            self.log(f"[MRT3] Accompanying {os.path.basename(input_path)}: {n} frames "
                     f"({n / MRT3_FRAME_RATE:.1f}s), role={role}")
            every = max(1, n // 10)

            def _gen_frame(i, state):
                cond[INPUT_SPECTROSTREAM.key] = [int(t) for t in in_tokens[i]]
                out = _gen(1, state)
                if (i + 1) % every == 0 or (i + 1) == n:
                    self.log(f"[MRT3]   ...{i + 1}/{n} frames generated")
                return out

            chunks = jax_run_units(model, n, _gen_frame, lambda t: int(round(t * 25)), extra,
                                   neg_tokens is not None, self, self.log, "MRT3")
        else:
            frames_per_chunk = int(extra.get("frames_per_chunk", self.FRAMES_PER_CHUNK_DEFAULT))
            chunks = jax_run_units(model, num_chunks, lambda i, st: _gen(frames_per_chunk, st),
                                   lambda t: int(round(t * 25 / frames_per_chunk)), extra,
                                   neg_tokens is not None, self, self.log, "MRT3")

        full_audio = self._audio.concatenate(chunks)

        if input_path and (m3.get("write_mix") or self.write_sum_mix):
            # The output is delayed by MRT3_MIX_BASE_OFFSET frames (MRT3 plays
            # ahead of its input; 7 fits by ear), plus any manual extra
            # offset. encoder_delay is always 0 now; it's kept here only so
            # older saved surveys still line up.
            offset = (MRT3_MIX_BASE_OFFSET + int(m3.get("encoder_delay", 0))
                      + int(m3.get("mix_extra_offset", 0))) * MRT3_FRAME_SAMPLES
            out_st = full_audio.as_stereo().samples.astype(np.float32)
            if offset >= 0:
                out_st = np.concatenate([np.zeros((offset, 2), np.float32), out_st])
            else:  # a large negative extra offset: trim the output's start instead
                out_st = out_st[-offset:]
            in_st = in_wav.astype(np.float32)
            n = min(len(in_st), len(out_st))
            if m3.get("write_mix"):
                # Input (mono) on the left, accompaniment (mono) on the right.
                self._last_mix = np.stack([in_st[:n].mean(axis=1), out_st[:n].mean(axis=1)],
                                          axis=1)
            if self.write_sum_mix:
                # Input and accompaniment summed, left with left and right with right.
                summed = in_st[:n] + out_st[:n]
                peak = float(np.max(np.abs(summed))) if n else 0.0
                if peak > 0.999:
                    summed *= 0.999 / peak
                    self.log(f"[MRT3] Summed mix scaled by {0.999 / peak:.2f} to avoid clipping.")
                self._last_sum = summed

        return full_audio, full_audio.seconds, full_audio.sample_rate

    def write(self, audio_obj, path: str):
        audio_obj.write(path)
        if self._last_mix is not None:
            mix_path = os.path.splitext(path)[0] + "_LRmix.wav"
            self._audio.Waveform(self._last_mix, MRT3_SAMPLE_RATE).write(mix_path)
            self._last_mix = None
        if self._last_sum is not None:
            sum_path = os.path.splitext(path)[0] + "_sum.wav"
            self._audio.Waveform(self._last_sum, MRT3_SAMPLE_RATE).write(sum_path)
            self._last_sum = None


BACKENDS = {"MRT1": MRT1Backend, "MRT2": MRT2Backend, "MRT2-Torch": MRT2TorchBackend,
            "MRT3": MRT3Backend}


# =====================================================================
# Survey / job-list construction
# =====================================================================

@dataclass
class SurveyConfig:
    version: str                      # 'MRT1' or 'MRT2'
    variant: str                      # size/tag
    deterministic: bool
    output_dir: str
    include_skew: bool
    dimension_spec: dict
    magnitude_spec: dict
    prompt_spec: dict
    temperature_spec: dict
    topk_spec: dict
    guidance_spec: dict
    seed_spec: dict
    num_chunks_spec: dict
    crossfade_spec: dict               # MRT1 only, ignored for MRT2
    cfg_notes_spec: dict                # MRT2 only, ignored for MRT1
    cfg_drums_spec: dict                # MRT2 only, ignored for MRT1
    global_scale_spec: dict
    zero_out_values: list              # [0], [1], or [0, 1]
    include_multi_skew: bool = False
    multi_skew_list_str: str = ""
    multi_skew_mode: str = "concurrent"  # 'concurrent' or 'groups'
    multi_skew_n: Optional[int] = None
    include_interp: bool = False
    prompt_b_spec: dict = field(default_factory=dict)
    alpha_spec: dict = field(default_factory=dict)
    skip_existing: bool = True
    include_midi: bool = False
    midi_source_mode: str = "single"    # 'single' or 'folder'
    midi_path: str = ""
    midi_duration: str = "full"          # '' or 'full' -> whole file; else seconds
    midi_start_time: str = "0.0"
    midi_onset_window: str = "1"
    midi_use_free_token: bool = False
    include_start_point: bool = False
    start_point_source_mode: str = "single"  # 'single' or 'folder'
    start_point_path: str = ""
    start_point_mode: str = "head"           # 'head', 'tail', or 'attime'
    start_point_time: str = "0.0"            # only used when mode == 'attime'
    start_point_duration: str = "8.0"        # MRT2-Torch only; MRT1's window is fixed-length
    include_style_audio: bool = False
    style_audio_tether: bool = False         # use the starting-point's own file/window instead
    style_audio_source_type: str = "audio"   # 'audio' or 'csv'
    style_audio_source_mode: str = "single"  # 'single' or 'folder'
    style_audio_path: str = ""
    style_audio_mode: str = "head"           # 'head', 'tail', or 'attime'
    style_audio_time: str = "0.0"            # only used when mode == 'attime'
    style_audio_duration: str = "10.0"       # seconds of audio to pool over
    extra: dict = field(default_factory=dict)  # e.g. frames_per_chunk
    # MRT3-only settings (input audio, role, extra guidance, style levels,
    # mapper). Left empty for every other version, and dropped from the
    # config fingerprint when empty, so MRT1/MRT2 surveys saved before MRT3
    # support existed still resume.
    mrt3: dict = field(default_factory=dict)
    # Negative prompt and style-token editing (MRT1/MRT2/MRT3). Empty unless
    # one of them is turned on, and then dropped from the fingerprint, so
    # surveys saved before these existed still resume.
    style_tokens: dict = field(default_factory=dict)
    # Divergence points (MRT1/MRT2/MRT3): {"points": [{"time": "8",
    # "seed_spec": {...}}, ...], "include_original": bool}. Empty unless
    # turned on, and then dropped from the fingerprint like the above.
    divergence: dict = field(default_factory=dict)
    # Job list from CSV: {"path": ..., "md5": ...} (the file's hash, so an
    # edited file counts as a different survey). Empty unless turned on,
    # and then dropped from the fingerprint like the above.
    job_csv: dict = field(default_factory=dict)


def build_job_list(cfg: SurveyConfig) -> List[dict]:
    """Cartesian product across every swept axis, mirroring the nested
    hard-coded loops from the original scripts but generalized to any
    combination of Fixed/List/Range choices.
    """
    dims = generate_values(**cfg.dimension_spec, val_type=int) if cfg.include_skew else [None]
    for d in dims:
        if d is not None and not 0 <= d < 768:
            raise ValueError(f"Skew dimension must be 0-767 (the style embedding has 768 "
                             f"dimensions, numbered from 0), got {d}.")
    mags = generate_values(**cfg.magnitude_spec, val_type=float) if cfg.include_skew else [None]
    prompts = generate_values(**cfg.prompt_spec, val_type=str, allow_empty_fixed=True)
    temps = generate_values(**cfg.temperature_spec, val_type=float)
    topks = generate_values(**cfg.topk_spec, val_type=int)
    guides = generate_values(**cfg.guidance_spec, val_type=float)
    seeds = generate_values(**cfg.seed_spec, val_type=int)
    chunks_ = generate_values(**cfg.num_chunks_spec, val_type=int)
    crossfades = generate_values(**cfg.crossfade_spec, val_type=int) if cfg.version == "MRT1" else [4]
    global_scales = generate_values(**cfg.global_scale_spec, val_type=float)
    if cfg.version in MRT2_LIKE_VERSIONS:
        cfg_notes_list = generate_values(**cfg.cfg_notes_spec, val_type=float)
        cfg_drums_list = generate_values(**cfg.cfg_drums_spec, val_type=float)
    else:
        cfg_notes_list = [1.0]
        cfg_drums_list = [1.0]
    zero_outs = cfg.zero_out_values

    # Multi-skew: independent of the single Dimension/Magnitude sweep above.
    # Each "group" is a list of [dimension, magnitude] pairs applied together
    # in one job; when both this and the single skew are enabled, the two
    # are concatenated per job (both axes are still swept independently).
    if cfg.include_multi_skew:
        multi_pairs = parse_skew_list(cfg.multi_skew_list_str)
        for d, _ in multi_pairs:
            if not 0 <= d < 768:
                raise ValueError(f"Multi-skew dimension must be 0-767, got {d}.")
        multi_groups = build_multi_skew_groups(multi_pairs, cfg.multi_skew_mode, cfg.multi_skew_n)
    else:
        multi_groups = [[]]

    # Prompt interpolation/extrapolation: only sweep prompt_b/alpha when
    # enabled, so the default behavior (single prompt, no blend) is
    # completely unaffected.
    if cfg.include_interp:
        prompt_b_list = generate_values(**cfg.prompt_b_spec, val_type=str, allow_empty_fixed=True)
        alpha_list = generate_values(**cfg.alpha_spec, val_type=float)
    else:
        prompt_b_list = [None]
        alpha_list = [0.0]

    # MIDI conditioning: MRT2 / MRT2-Torch only. A single file contributes
    # one value; a folder contributes one value per .mid/.midi file found,
    # so the whole folder is naturally surveyed as its own sweep axis
    # alongside everything else. Duration/start-time/onset-window/free-token
    # are fixed per-run settings rather than swept, to keep this contained.
    if cfg.include_midi:
        if cfg.version not in MRT2_LIKE_VERSIONS:
            raise ValueError(
                "MIDI conditioning is only supported for MRT2 and MRT2-Torch — "
                "switch version or disable MIDI conditioning."
            )
        midi_files = list_midi_files(cfg.midi_path, cfg.midi_source_mode)
        midi_duration_val = parse_duration_string(cfg.midi_duration)
        start_str = (cfg.midi_start_time or "").strip()
        try:
            midi_start_time_val = float(start_str) if start_str else 0.0
        except ValueError:
            raise ValueError(f"MIDI start time must be a number, got {cfg.midi_start_time!r}.")
        window_str = (cfg.midi_onset_window or "").strip()
        try:
            midi_onset_window_val = int(window_str) if window_str else 1
        except ValueError:
            raise ValueError(
                f"MIDI onset window (frames) must be an integer, got {cfg.midi_onset_window!r}."
            )
    else:
        midi_files = [None]
        midi_duration_val = None
        midi_start_time_val = 0.0
        midi_onset_window_val = 1

    # Starting point: MRT1 (via context_tokens) and MRT2-Torch (via
    # prefill_f() — confirmed working; see encode_start_point_tokens_mrt2torch()
    # and MaRTiNE's project notes) — not the JAX MRT2 backend, which has no
    # known equivalent. A single file contributes one value; a folder
    # contributes one value per recognized audio file found, surveyed as
    # its own axis alongside everything else. Mode/custom-time are fixed
    # per-run settings rather than swept, same treatment as MIDI's
    # duration/start-time/onset-window.
    if cfg.include_start_point:
        if cfg.version not in ("MRT1", "MRT2-Torch"):
            raise ValueError(
                "Starting point is only supported for MRT1 and MRT2-Torch — "
                "switch version or disable the starting point."
            )
        start_point_files = list_audio_files(cfg.start_point_path, cfg.start_point_source_mode)
        if cfg.start_point_mode == "attime":
            time_str = (cfg.start_point_time or "").strip()
            if not time_str:
                raise ValueError("Custom time is required when using 'At custom time' mode.")
            try:
                start_point_time_val = float(time_str)
            except ValueError:
                raise ValueError(
                    f"Custom time must be a number of seconds, got {cfg.start_point_time!r}."
                )
            if start_point_time_val <= 0:
                raise ValueError("Custom time must be greater than 0.")
        else:
            start_point_time_val = 0.0
        # Duration is a genuinely free parameter only for MRT2-Torch's
        # prefill (no fixed buffer size, unlike MRT1's context_length_frames
        # window, which this has no effect on).
        if cfg.version == "MRT2-Torch":
            duration_str = (cfg.start_point_duration or "").strip()
            try:
                start_point_duration_val = float(duration_str) if duration_str else 8.0
            except ValueError:
                raise ValueError(
                    f"Starting-point duration must be a number of seconds, "
                    f"got {cfg.start_point_duration!r}."
                )
            if start_point_duration_val <= 0:
                raise ValueError("Starting-point duration must be greater than 0.")
        else:
            start_point_duration_val = None
    else:
        start_point_files = [None]
        start_point_time_val = 0.0
        start_point_duration_val = None

    # Style from audio or CSV — works on any version now (confirmed via
    # standalone probes for MRT2's JAX embed_style() and MRT2-Torch's audio
    # tower before being wired in here; see project notes). Either an
    # independently swept source (single file or folder, like Starting
    # Point) — an audio file (sliced and embedded) or a CSV file (a raw
    # 768-value embedding, used directly) — or, for the audio case only,
    # tethered to the starting point's own file + window, so the exact
    # same slice of audio informs both what the model continues from and
    # what style it aims for (tethering therefore needs a version that
    # supports a starting point too: MRT1 or MRT2-Torch, not JAX MRT2).
    # When not tethered, mode/custom-time/duration are fixed per-run
    # settings rather than swept, mirroring MIDI's treatment; none of
    # those apply to a CSV embedding, which has no time-window concept.
    if cfg.include_style_audio:
        if cfg.style_audio_tether and cfg.style_audio_source_type == "csv":
            raise ValueError(
                "Tethering only applies to an audio source (it reuses the "
                "starting point's time window) — a CSV embedding has no such "
                "window to share."
            )
        if cfg.style_audio_tether and cfg.version not in ("MRT1", "MRT2-Torch"):
            raise ValueError(
                "Tethering reuses the starting point's own window, so it "
                "needs a version with starting-point support (MRT1 or "
                "MRT2-Torch) — switch version, or use independent "
                "style-audio settings instead."
            )
        if cfg.style_audio_tether:
            if not cfg.include_start_point:
                raise ValueError(
                    "Tethering style-from-audio to the starting point requires "
                    "'Use starting point' to be enabled too."
                )
            style_audio_files = [None]  # resolved per-job below, mirroring start_point
            style_audio_time_val = 0.0
            style_audio_duration_val = None
        elif cfg.style_audio_source_type == "csv":
            style_audio_files = list_csv_files(cfg.style_audio_path, cfg.style_audio_source_mode)
            style_audio_time_val = 0.0
            style_audio_duration_val = None
        else:
            style_audio_files = list_audio_files(cfg.style_audio_path, cfg.style_audio_source_mode)
            if cfg.style_audio_mode == "attime":
                time_str = (cfg.style_audio_time or "").strip()
                if not time_str:
                    raise ValueError(
                        "Custom time is required when using 'At custom time' mode "
                        "for style-from-audio."
                    )
                try:
                    style_audio_time_val = float(time_str)
                except ValueError:
                    raise ValueError(
                        f"Style-from-audio custom time must be a number of seconds, "
                        f"got {cfg.style_audio_time!r}."
                    )
                if style_audio_time_val <= 0:
                    raise ValueError("Style-from-audio custom time must be greater than 0.")
            else:
                style_audio_time_val = 0.0
            duration_str = (cfg.style_audio_duration or "").strip()
            try:
                style_audio_duration_val = float(duration_str) if duration_str else 10.0
            except ValueError:
                raise ValueError(
                    f"Style-from-audio duration must be a number of seconds, "
                    f"got {cfg.style_audio_duration!r}."
                )
            if style_audio_duration_val <= 0:
                raise ValueError("Style-from-audio duration must be greater than 0.")
    else:
        style_audio_files = [None]
        style_audio_time_val = 0.0
        style_audio_duration_val = None

    jobs = []
    for (dim, mag, prompt, temp, topk, guidance, seed, nchunks, crossfade,
         cfg_notes, cfg_drums, global_scale, multi_group, prompt_b, alpha,
         midi_file, start_point_file, style_audio_file, zo) in itertools.product(
        dims, mags, prompts, temps, topks, guides, seeds, chunks_, crossfades,
        cfg_notes_list, cfg_drums_list, global_scales, multi_groups,
        prompt_b_list, alpha_list, midi_files, start_point_files,
        style_audio_files, zero_outs
    ):
        single_skew = [[dim, mag]] if (cfg.include_skew and dim is not None) else []
        skews = single_skew + [list(p) for p in multi_group]

        if cfg.include_style_audio and cfg.style_audio_tether:
            # Mirror whatever this job's starting point resolved to, so the
            # style read and the continuation come from the same slice.
            # Tethering only ever applies to an audio source (validated
            # above), never CSV. MRT1's window length is a fixed 10s
            # (context_length_frames) regardless of setting, hence None
            # here for MRT1 (load_style_audio_slice() resolves that same
            # default); MRT2-Torch has no such fixed length, so its own
            # start_point_duration_val (whatever the job's actual prefill
            # window used) is passed through directly instead.
            job_style_audio_path = start_point_file
            job_style_audio_mode = cfg.start_point_mode
            job_style_audio_time = start_point_time_val
            job_style_audio_duration = (
                start_point_duration_val if cfg.version == "MRT2-Torch" else None
            )
            job_style_audio_source_type = "audio"
        elif cfg.include_style_audio:
            job_style_audio_path = style_audio_file
            job_style_audio_mode = cfg.style_audio_mode if cfg.style_audio_source_type == "audio" else None
            job_style_audio_time = style_audio_time_val
            job_style_audio_duration = style_audio_duration_val
            job_style_audio_source_type = cfg.style_audio_source_type
        else:
            job_style_audio_path = None
            job_style_audio_mode = None
            job_style_audio_time = 0.0
            job_style_audio_duration = None
            job_style_audio_source_type = "audio"

        jobs.append(dict(
            skews=skews, text_prompt=prompt, temperature=temp, topk=topk,
            guidance=guidance, seed=seed, num_chunks=nchunks, crossfade=crossfade,
            cfg_notes=cfg_notes, cfg_drums=cfg_drums, global_scale=global_scale,
            prompt_b=prompt_b, alpha=alpha, interpolate=cfg.include_interp,
            midi_path=midi_file, midi_duration=midi_duration_val,
            midi_start_time=midi_start_time_val, midi_onset_window=midi_onset_window_val,
            midi_use_free_token=cfg.midi_use_free_token,
            start_point_path=start_point_file, start_point_mode=cfg.start_point_mode,
            start_point_time=start_point_time_val, start_point_duration=start_point_duration_val,
            style_audio_path=job_style_audio_path, style_audio_mode=job_style_audio_mode,
            style_audio_time=job_style_audio_time, style_audio_duration=job_style_audio_duration,
            style_audio_source_type=job_style_audio_source_type,
            zero_out=zo,
            status="pending", output_path=None,
        ))

    if cfg.version == "MRT3":
        jobs = expand_mrt3_jobs(cfg, jobs)
    elif cfg.mrt3:
        raise ValueError("MRT3 settings were supplied for a non-MRT3 version.")
    if cfg.style_tokens:
        jobs = expand_style_token_jobs(cfg, jobs)
    if cfg.divergence:
        jobs = expand_divergence_jobs(cfg, jobs)
    if cfg.job_csv:
        jobs = expand_job_csv(cfg, jobs)
    return jobs


def expand_divergence_jobs(cfg: SurveyConfig, base_jobs: List[dict]) -> List[dict]:
    """Cross every job with the divergence points' replacement seeds (every
    combination, when there are several points). Each variant gets a
    "diverge" list of [time, seed] pairs, with times rounded down to the
    start of their chunk. The variants of a job come straight after it (and
    after the undiverged original, if kept), so they can share its opening.
    A point at or past the end of a clip is left out of that clip's
    variants; clips whose length isn't known yet (MIDI, MRT3 input audio)
    keep every point, and the backend skips any it never reaches."""
    points = divergence_points(cfg)
    if not points:
        return base_jobs
    include_original = bool(cfg.divergence.get("include_original", True))
    chunk = divergence_chunk_seconds(cfg.version, cfg.extra)
    jobs, seen = [], set()
    for base in base_jobs:
        length = None
        if not base.get("midi_path") and not (base.get("mrt3") or {}).get("input_path"):
            length = int(base["num_chunks"]) * chunk
        pts = [(t, seeds) for t, seeds in points if length is None or t < length - 1e-9]
        variants = [None] if (include_original or not pts) else []
        if pts:
            for combo in itertools.product(*[seeds for _, seeds in pts]):
                variants.append([[t, int(sd)] for (t, _), sd in zip(pts, combo)])
        for dv in variants:
            job = dict(base)
            job.pop("diverge", None)
            if dv:
                job["diverge"] = dv
            key = json.dumps({k: v for k, v in job.items() if k not in ("status", "output_path")},
                             sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            jobs.append(job)
    return jobs


def expand_mrt3_jobs(cfg: SurveyConfig, base_jobs: List[dict]) -> List[dict]:
    """Cross every base job with MRT3's own axes (input files, role, audio
    and role guidance, style RVQ levels, mapper on/off and seed). Each job
    gets an "mrt3" sub-dict, which the runner passes to MRT3Backend via
    extra and records in filenames and the manifest. Guidance values are
    snapped to the steps the model actually distinguishes, and axes that
    can't affect a given job are collapsed so no two jobs render the same
    thing under different names:
      * audio guidance only matters with an input track;
      * role guidance only matters when a role is given (not 'masked');
      * the mapper (and its seed) only affects text prompts, so it's
        dropped for zero-out jobs and audio/CSV style sources;
      * the mapper seed only matters when the mapper is on.
    """
    m = dict(cfg.mrt3 or {})
    if cfg.include_midi:
        raise ValueError("MIDI conditioning isn't available on MRT3 (it takes audio "
                         "input instead) — disable MIDI conditioning.")
    if cfg.include_start_point:
        raise ValueError("Starting point isn't available on MRT3 — use the MRT3 input "
                         "audio instead, or disable the starting point.")

    def _dedupe(vals):
        out = []
        for v in vals:
            if v not in out:
                out.append(v)
        return out

    if m.get("include_input"):
        input_files = list_audio_files(m.get("input_path", ""), m.get("input_source_mode", "single"))
        start_str = str(m.get("input_start", "") or "").strip()
        try:
            input_start = float(start_str) if start_str else 0.0
        except ValueError:
            raise ValueError(f"Input audio start must be a number of seconds, got {start_str!r}.")
        if input_start < 0:
            raise ValueError("Input audio start can't be negative.")
        input_duration = parse_duration_string(str(m.get("input_duration", "full")))
        if input_duration is not None and input_duration <= 0:
            raise ValueError("Input audio duration must be greater than 0.")
        if m.get("encoder_delay_spec"):
            encoder_delays = _dedupe(generate_values(**m["encoder_delay_spec"], val_type=int))
        else:  # older saved configs carried a single value
            delay_str = str(m.get("encoder_delay", "0") or "0").strip()
            try:
                encoder_delays = [int(delay_str)]
            except ValueError:
                raise ValueError(f"Encoder delay must be a whole number of frames, "
                                 f"got {delay_str!r}.")
        if not encoder_delays:
            raise ValueError("Give at least one encoder delay value.")
        for d in encoder_delays:
            if d < 0:
                raise ValueError(f"Encoder delay can't be negative, got {d}.")
        mix_str = str(m.get("mix_extra_offset", "0") or "0").strip()
        try:
            mix_extra_offset = int(mix_str)
        except ValueError:
            raise ValueError(f"Mix extra offset must be a whole number of frames, got {mix_str!r}.")
    else:
        input_files = [None]
        input_start, input_duration, encoder_delays, mix_extra_offset = 0.0, None, [0], 0

    roles = [r.strip().lower() for r in generate_values(**m["role_spec"], val_type=str)]
    for r in roles:
        if r not in MRT3_ROLE_CHOICES:
            raise ValueError(f"Unknown MRT3 role {r!r}; choose from: {', '.join(MRT3_ROLE_CHOICES)}.")
    roles = _dedupe(roles)
    cfg_audios = _dedupe([mrt3_snap_cfg(v, MRT3_CFG_AUDIO_GRID)
                          for v in generate_values(**m["cfg_audio_spec"], val_type=float)])
    cfg_roles = _dedupe([mrt3_snap_cfg(v, MRT3_CFG_ROLE_GRID)
                         for v in generate_values(**m["cfg_role_spec"], val_type=float)])
    levels_list = _dedupe(generate_values(**m["style_rvq_levels_spec"], val_type=int))
    for lv in levels_list:
        if not 1 <= lv <= 12:
            raise ValueError(f"Style RVQ levels must be between 1 and 12, got {lv}.")
    mapper_values = _dedupe(list(m.get("mapper_values") or [True]))
    if not mapper_values:
        raise ValueError("Select at least one Mapper option (On and/or Off).")
    mapper_seeds = _dedupe(generate_values(**m["mapper_seed_spec"], val_type=int))

    # Pre-mapper skew: a Dimension x Magnitude sweep, plus an optional list
    # of extra pre-mapper skews applied together in every job. Independent
    # of (and combinable with) the ordinary, post-mapper skews.
    if m.get("include_pre_skew"):
        pre_dims = generate_values(**m["pre_dimension_spec"], val_type=int)
        pre_mags = generate_values(**m["pre_magnitude_spec"], val_type=float)
        extra_str = str(m.get("pre_skew_list_str", "") or "").strip()
        pre_extra = parse_skew_list(extra_str) if extra_str else []
        pre_skew_sets = _dedupe([[[d, mg]] + [list(p) for p in pre_extra]
                                 for d in pre_dims for mg in pre_mags])
        for ps in pre_skew_sets:
            for d, _ in ps:
                if not 0 <= d < 768:
                    raise ValueError(f"Pre-mapper skew dimension must be 0-767, got {d}.")
    else:
        pre_skew_sets = [[]]
    if m.get("noise_scale_spec"):
        noise_scales = _dedupe(generate_values(**m["noise_scale_spec"], val_type=float))
    else:
        noise_scales = [1.0]
    for ns in noise_scales:
        if ns < 0:
            raise ValueError(f"Mapper noise scale can't be negative, got {ns}.")

    jobs, seen = [], set()
    for base in base_jobs:
        text_style = not base.get("style_audio_path") and base.get("zero_out") != 1
        for (in_file, encoder_delay, role, ca, cr, lv, use_map, mseed, pre_sk,
             nscale) in itertools.product(
                input_files, encoder_delays, roles, cfg_audios, cfg_roles, levels_list,
                mapper_values, mapper_seeds, pre_skew_sets, noise_scales):
            if not in_file:
                ca, encoder_delay = cfg_audios[0], 0
            if role == "masked":
                cr = cfg_roles[0]
            if not text_style:
                # None of the text-embedding options apply.
                use_map, mseed = mapper_values[0], mapper_seeds[0]
                pre_sk, nscale = [], 1.0
            elif not use_map:
                mseed, nscale = mapper_seeds[0], 1.0  # no mapper -> no mapper noise
            job = dict(base)
            job["guidance"] = mrt3_snap_cfg(base["guidance"], MRT3_CFG_STYLE_GRID)
            job["mrt3"] = dict(
                input_path=in_file, input_start=input_start, input_duration=input_duration,
                encoder_delay=encoder_delay, role=role, cfg_audio=ca, cfg_role=cr,
                style_rvq_levels=lv, use_mapper=use_map, mapper_seed=mseed,
                text_style=text_style, write_mix=bool(m.get("write_mix", True)),
                mix_extra_offset=mix_extra_offset,
                pre_skews=[list(p) for p in pre_sk], noise_scale=nscale,
            )
            key = json.dumps({k: v for k, v in job.items() if k not in ("status", "output_path")},
                             sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            jobs.append(job)
    return jobs


def expand_style_token_jobs(cfg: SurveyConfig, base_jobs: List[dict]) -> List[dict]:
    """Cross every job with the negative-prompt and style-token-editing axes
    (MRT1, MRT2 and MRT3). Each job that uses any of them gets a "tok"
    sub-dict, passed to the backend via extra and recorded in filenames and
    the manifest; a job that uses none is left exactly as it was. Levels
    are 1-based (MRT1 1-6, MRT2/MRT3 1-12); token values are 0-1023, and -1
    masks the level. A negative strength of 0 is the same as no negative
    prompt (checked on test models), so those jobs are collapsed into the
    plain job."""
    t = dict(cfg.style_tokens or {})
    if not t:
        return base_jobs
    if cfg.version not in STYLE_TOKEN_LEVELS:
        raise ValueError("Negative prompts and style-token editing work on MRT1, MRT2 and "
                         "MRT3, not MRT2-Torch — turn them off or switch version.")
    n = STYLE_TOKEN_LEVELS[cfg.version]

    def _dedupe(vals):
        out = []
        for v in vals:
            if v not in out:
                out.append(v)
        return out

    def _aux_values(which: str, label: str):
        """Values, source and own skews for the negative or donor style."""
        source = t.get(f"{which}_source", "text")
        if source not in AUX_STYLE_SOURCES:
            raise ValueError(f"Unknown {label} source {source!r}.")
        if source == "unskewed":
            values = [""]
        else:
            values = _dedupe([v.strip() if source != "text" else v for v in generate_values(
                **t[f"{which}_prompt_spec"], val_type=str, allow_empty_fixed=True)])
        for v in values:
            if source == "tokens":
                parse_token_string(v, n)  # validate now rather than mid-survey
            elif source == "file" and not os.path.isfile(v):
                raise ValueError(f"{label.capitalize()} file not found: {v!r}")
        skew_str = str(t.get(f"{which}_skews_str", "") or "").strip()
        own_skews = parse_skew_list(skew_str) if skew_str else []
        for d, _ in own_skews:
            if not 0 <= d < 768:
                raise ValueError(f"{label.capitalize()} skew dimension must be 0-767, got {d}.")
        return values, source, [list(x) for x in own_skews]

    neg_prompts, neg_scales, neg_source, neg_skews = [None], [None], "text", []
    if t.get("include_neg"):
        neg_prompts, neg_source, neg_skews = _aux_values("neg", "negative")
        if cfg.version != "MRT1":  # MRT1's strength is its ordinary Guidance
            neg_scales = _dedupe(generate_values(**t["neg_scale_spec"], val_type=float))

    token_strings = [None]
    if t.get("token_string_spec"):
        token_strings = _dedupe([
            None if not v.strip() or v.strip().lower() == "none"
            else parse_token_string(v, n)
            for v in generate_values(**t["token_string_spec"], val_type=str,
                                     allow_empty_fixed=True)])
        token_strings = _dedupe([None if ts is None or all(x is None for x in ts) else ts
                                 for ts in token_strings])
    if t.get("level_specs"):
        # Per-level sweep: each of its token strings is laid over each Style
        # tokens string (its own '*' levels keep the Style tokens values).
        grid = level_sweep_token_strings(t["level_specs"], n, t.get("level_mode", "combinations"),
                                         t.get("level_include_unchanged", True))
        if not grid:
            raise ValueError("The token level sweep has nothing left to run without the "
                             "unchanged tokens.")
        merged = []
        for ts in token_strings:
            for g in grid:
                m = [gv if gv is not None else (ts[i] if ts else None) for i, gv in enumerate(g)]
                merged.append(None if all(x is None for x in m) else m)
        token_strings = _dedupe(merged)

    edits = [(None, None)]
    if t.get("include_edit"):
        levels = _dedupe(generate_values(**t["edit_level_spec"], val_type=int))
        values = _dedupe(generate_values(**t["edit_value_spec"], val_type=int))
        for lv in levels:
            if not 1 <= lv <= n:
                raise ValueError(f"Token level must be 1-{n} on {cfg.version}, got {lv}.")
        for v in values:
            if not -1 <= v < STYLE_TOKEN_CODEBOOK:
                raise ValueError(f"Token value must be 0-{STYLE_TOKEN_CODEBOOK - 1} "
                                 f"(or -1 to mask), got {v}.")
        edits = [(lv, v) for lv in levels for v in values]

    masks = [[]]
    if t.get("mask_spec"):
        masks = _dedupe([parse_level_spec(x, n) for x in
                         generate_values(**t["mask_spec"], val_type=str, allow_empty_fixed=True)])

    donors, donor_source, donor_skews = [(None, [])], "text", []
    if t.get("include_donor"):
        d_prompts, donor_source, donor_skews = _aux_values("donor", "donor")
        d_levels = _dedupe([parse_level_spec(x, n) for x in
                            generate_values(**t["donor_levels_spec"], val_type=str)])
        for dl in d_levels:
            if not dl:
                raise ValueError("Give the donor levels to copy, e.g. '1-3' or '4-6'.")
        donors = [(p, dl) for p in d_prompts for dl in d_levels]

    jobs, seen = [], set()
    for base in base_jobs:
        # Does the job's own style have any skew? If not, an 'unskewed
        # positive' without skews of its own is just the positive again.
        own_skewed = (any(m != 0 for _, m in (base.get("skews") or []))
                      or any(m != 0 for _, m in ((base.get("mrt3") or {}).get("pre_skews")
                                                  or [])))
        for neg, ns, ts, (lv, val), mask, (dp, dl) in itertools.product(
                neg_prompts, neg_scales, token_strings, edits, masks, donors):
            if neg is not None and ns is not None and float(ns) == 0.0:
                neg, ns = None, None
            if (neg is not None and neg_source == "unskewed" and not neg_skews
                    and not own_skewed):
                neg, ns = None, None  # negative == positive: no effect (checked)
            if (dp is not None and donor_source == "unskewed" and not donor_skews
                    and not own_skewed):
                dp = None  # donor == own tokens: no effect
            tok = dict(neg_prompt=neg, neg_scale=ns if neg is not None else None,
                       edit_level=lv, edit_value=val if lv else None,
                       mask_levels=list(mask), donor_prompt=dp,
                       donor_levels=list(dl) if dp is not None else [])
            if neg is not None:
                tok.update(neg_source=neg_source, neg_skews=neg_skews)
            if dp is not None:
                tok.update(donor_source=donor_source, donor_skews=donor_skews)
            if ts is not None:
                tok["token_string"] = list(ts)
            job = dict(base)
            if style_tokens_active(tok):
                job["tok"] = tok
            key = json.dumps({k: v for k, v in job.items() if k not in ("status", "output_path")},
                             sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            jobs.append(job)
    return jobs


# =====================================================================
# Job list from CSV: rows of values laid over the GUI's job list
# =====================================================================

# Columns that only describe a result, or are worked out from the others
# (survey manifests and Tokens Only CSVs carry them); skipped when read.
JOB_CSV_IGNORED = {"index", "status", "output_path", "output_name", "tokens", "unedited_tokens",
                   "negative_tokens", "same_tokens_as", "same_tokens_through", "csv_row",
                   "style_tokens_original", "style_tokens_edited", "style_tokens_negative"}

_JOB_CSV_ALIASES = {"zero": "zero_out", "zeroout": "zero_out", "prompt": "text_prompt",
                    "top_k": "topk", "chunks": "num_chunks", "scale": "global_scale",
                    "diverge": "divergence", "dim": "dimension", "mag": "magnitude"}


def job_csv_header(name: str) -> str:
    """A CSV header as a column key: case, spaces and hyphens don't matter."""
    key = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    return _JOB_CSV_ALIASES.get(key, key)


def _csv_bool(text: str) -> bool:
    t = text.strip().lower()
    if t in ("1", "true", "yes", "y", "on"):
        return True
    if t in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"expected true/false, got {text!r}")


def _csv_skews(text: str) -> List[list]:
    """Skews as the manifest writes them ([[12, 5.0], ...]) or as the
    Multi-skew list takes them (12+5, 40-2); 'none' or [] for no skew."""
    t = text.strip()
    if t.lower() == "none":
        return []
    if t.startswith("["):
        val = json.loads(t)
        if val and not isinstance(val[0], (list, tuple)):
            val = [val]  # a single [dim, mag] pair
        out = [[int(d), float(m)] for d, m in val]
    else:
        out = [[int(d), float(m)] for d, m in parse_skew_list(t)]
    for d, _ in out:
        if not 0 <= d < 768:
            raise ValueError(f"skew dimension must be 0-767, got {d}")
    return out


def _csv_opt_float(text: str) -> Optional[float]:
    t = text.strip().lower()
    return None if t in ("none", "full") else float(t)


def _csv_divergence(text: str, version: str, extra: dict) -> Optional[list]:
    """'4s->seed 1; 8s->seed 42' (as the manifest writes it), or '4:1; 8:42';
    'none' for no divergence. Times are rounded down to their chunk."""
    t = text.strip()
    if t.lower() == "none":
        return None
    chunk = divergence_chunk_seconds(version, extra)
    out, seen = [], set()
    for part in [p for p in re.split(r"[;|]", t) if p.strip()]:
        nums = re.findall(r"-?\d+(?:\.\d+)?", part)
        if len(nums) != 2:
            raise ValueError(f"couldn't read divergence point {part.strip()!r} "
                             "(write it as 8s->seed 2, or 8:2)")
        tm, sd = float(nums[0]), int(float(nums[1]))
        if tm < 0:
            raise ValueError(f"divergence time {nums[0]} is negative")
        if not 0 <= sd <= DIVERGE_MAX_SEED:
            raise ValueError(f"replacement seed {sd} is out of range (0 to {DIVERGE_MAX_SEED})")
        tr = round(math.floor(tm / chunk + 1e-9) * chunk, 6)
        if tr in seen:
            raise ValueError(f"two divergence points fall in the chunk starting at {tr:g}s")
        seen.add(tr)
        out.append([tr, sd])
    return sorted(out) or None


_JOB_CSV_PLAIN = {
    # column: (parser, versions it can be used on (None = all))
    "text_prompt": (str, None), "prompt_b": (lambda s: None if s.strip().lower() == "none" else s, None),
    "alpha": (float, None), "interpolate": (_csv_bool, None),
    "temperature": (float, None), "topk": (int, None), "guidance": (float, None),
    "seed": (int, None), "num_chunks": (int, None), "crossfade": (int, None),
    "cfg_notes": (float, None), "cfg_drums": (float, None), "global_scale": (float, None),
    "zero_out": (lambda s: int(_csv_bool(s)), None), "skews": (_csv_skews, None),
    "midi_path": (str, {"MRT2", "MRT2-Torch"}), "midi_duration": (_csv_opt_float, None),
    "midi_start_time": (float, None), "midi_onset_window": (int, None),
    "midi_use_free_token": (_csv_bool, None),
    "start_point_path": (str, {"MRT1", "MRT2-Torch"}), "start_point_mode": (str, None),
    "start_point_time": (float, None), "start_point_duration": (_csv_opt_float, None),
    "style_audio_path": (str, None), "style_audio_source_type": (str, None),
    "style_audio_mode": (str, None), "style_audio_time": (float, None),
    "style_audio_duration": (_csv_opt_float, None),
}
_JOB_CSV_MRT3 = {
    "mrt3_input_path": str, "mrt3_input_start": float, "mrt3_input_duration": _csv_opt_float,
    "mrt3_encoder_delay": int, "mrt3_role": lambda s: s.strip().lower(), "mrt3_cfg_audio": float,
    "mrt3_cfg_role": float, "mrt3_style_rvq_levels": int, "mrt3_use_mapper": _csv_bool,
    "mrt3_mapper_seed": int, "mrt3_pre_skews": _csv_skews, "mrt3_noise_scale": float,
}
_JOB_CSV_TOK = {"neg_prompt", "neg_scale", "neg_source", "neg_skews", "token_string",
                "token_edit_level", "token_edit_value", "mask_levels", "donor_prompt",
                "donor_levels", "donor_source", "donor_skews"}


def job_csv_known_columns(version: str) -> List[str]:
    n = STYLE_TOKEN_LEVELS.get(version, 12)
    return (list(_JOB_CSV_PLAIN) + ["dimension", "magnitude"] + list(_JOB_CSV_MRT3)
            + sorted(_JOB_CSV_TOK) + ["divergence"] + [f"l{i}" for i in range(1, n + 1)])


def read_job_csv(path: str, version: str) -> Tuple[List[str], List[dict]]:
    """Read a job-list CSV: returns (the columns used, one {column: text}
    dict per row with blank cells left out). Raises ValueError naming any
    unknown column."""
    if not path or not os.path.isfile(path):
        raise ValueError(f"Job list CSV not found: {path!r}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("The job list CSV is empty.")
        keys = [job_csv_header(h) for h in header]
        if "tokens" in keys:
            # A Tokens Only CSV: its L1..Ln columns are the tokens each job
            # worked out, not token settings, so they're skipped like "tokens".
            keys = ["" if re.fullmatch(r"l\d+", k) else k for k in keys]
        known = set(job_csv_known_columns("MRT3")) | {f"l{i}" for i in range(1, 13)}
        unknown = [h for h, k in zip(header, keys) if k and k not in known
                   and k not in JOB_CSV_IGNORED]
        if unknown:
            raise ValueError("The job list CSV has columns MaRTiNE doesn't know: "
                             + ", ".join(repr(u) for u in unknown)
                             + ". Use the survey manifest's column names.")
        dup = sorted({k for k in keys if k and keys.count(k) > 1 and k not in JOB_CSV_IGNORED})
        if dup:
            raise ValueError("The job list CSV repeats columns: " + ", ".join(dup))
        rows = []
        for raw in reader:
            if not raw:
                continue  # an empty line (a row of blank cells is a row: all GUI values)
            row = {}
            for k, cell in zip(keys, raw):
                if k and k not in JOB_CSV_IGNORED and cell.strip() != "":
                    row[k] = cell
            rows.append(row)
    if not rows:
        raise ValueError("The job list CSV has a header but no rows.")
    used = [k for k in dict.fromkeys(keys) if k and k not in JOB_CSV_IGNORED]
    return used, rows


def apply_job_csv_row(cfg, job: dict, row: dict) -> dict:
    """One GUI job with a CSV row's values laid over it."""
    version = cfg.version
    job = dict(job)
    if ("dimension" in row or "magnitude" in row) and "skews" in row:
        raise ValueError("give either skews or dimension + magnitude, not both")
    for col, text in row.items():
        if col in _JOB_CSV_PLAIN:
            parse, versions = _JOB_CSV_PLAIN[col]
            try:
                val = parse(text)
            except (ValueError, TypeError) as e:
                raise ValueError(f"column {col}: {e}")
            if versions and val and version not in versions:
                raise ValueError(f"column {col} doesn't apply to {version}")
            job[col] = val
    if "dimension" in row or "magnitude" in row:
        old = job.get("skews") or [[0, 0.0]]
        d = int(row["dimension"]) if "dimension" in row else int(old[0][0])
        m = float(row["magnitude"]) if "magnitude" in row else float(old[0][1])
        if not 0 <= d < 768:
            raise ValueError(f"column dimension: must be 0-767, got {d}")
        job["skews"] = [[d, m]] + [list(x) for x in (job.get("skews") or [])[1:]]
    # Filling in the details of a path given only in the CSV.
    if "style_audio_path" in row and job.get("style_audio_path"):
        if "style_audio_source_type" not in row:
            job["style_audio_source_type"] = (
                "csv" if job["style_audio_path"].lower().endswith(".csv") else "audio")
        job["style_audio_mode"] = job.get("style_audio_mode") or "head"
        if job.get("style_audio_duration") is None and "style_audio_duration" not in row:
            job["style_audio_duration"] = 10.0
    if job.get("start_point_path"):
        job["start_point_mode"] = job.get("start_point_mode") or "head"
    if job.get("style_audio_source_type") not in (None, "", "audio", "csv"):
        raise ValueError("column style_audio_source_type: use audio or csv")

    m3_cols = [c for c in row if c in _JOB_CSV_MRT3]
    if m3_cols:
        if version != "MRT3":
            raise ValueError(f"columns {', '.join(m3_cols)} only apply to MRT3")
        m3 = dict(job.get("mrt3") or {})
        for col in m3_cols:
            try:
                val = _JOB_CSV_MRT3[col](row[col])
            except (ValueError, TypeError) as e:
                raise ValueError(f"column {col}: {e}")
            m3[col[len("mrt3_"):]] = val
        if m3.get("input_path") in ("", "none", "None"):
            m3["input_path"] = None
        if m3.get("role") not in MRT3_ROLE_CHOICES:
            raise ValueError(f"column mrt3_role: unknown role {m3.get('role')!r}")
        if not 1 <= int(m3.get("style_rvq_levels", 6)) <= 12:
            raise ValueError("column mrt3_style_rvq_levels: must be 1-12")
        m3["cfg_audio"] = mrt3_snap_cfg(float(m3.get("cfg_audio", 0.6)), MRT3_CFG_AUDIO_GRID)
        m3["cfg_role"] = mrt3_snap_cfg(float(m3.get("cfg_role", 3.6)), MRT3_CFG_ROLE_GRID)
        job["mrt3"] = m3
    if version == "MRT3" and job.get("mrt3") is not None:
        job["guidance"] = mrt3_snap_cfg(float(job["guidance"]), MRT3_CFG_STYLE_GRID)
        m3 = dict(job["mrt3"])
        m3["text_style"] = not job.get("style_audio_path") and job.get("zero_out") != 1
        job["mrt3"] = m3

    tok_cols = [c for c in row if c in _JOB_CSV_TOK or re.fullmatch(r"l\d+", c)]
    if tok_cols:
        job = _apply_job_csv_tok(cfg, job, row, tok_cols)

    if "divergence" in row:
        if version not in ("MRT1", "MRT2", "MRT3"):
            raise ValueError("column divergence doesn't apply to " + version)
        try:
            dv = _csv_divergence(row["divergence"], version, cfg.extra)
        except ValueError as e:
            raise ValueError(f"column divergence: {e}")
        if dv and not job.get("midi_path") and not (job.get("mrt3") or {}).get("input_path"):
            length = int(job["num_chunks"]) * divergence_chunk_seconds(version, cfg.extra)
            dv = [p for p in dv if p[0] < length - 1e-9]  # points past the clip's end
        job.pop("diverge", None)
        if dv:
            job["diverge"] = dv
    return job


def _apply_job_csv_tok(cfg, job: dict, row: dict, cols: List[str]) -> dict:
    version = cfg.version
    n = STYLE_TOKEN_LEVELS.get(version)
    tok = dict(job.get("tok") or dict(neg_prompt=None, neg_scale=None, edit_level=None,
                                       edit_value=None, mask_levels=[], donor_prompt=None,
                                       donor_levels=[]))

    def _get(col, parse):
        try:
            return parse(row[col])
        except (ValueError, TypeError) as e:
            raise ValueError(f"column {col}: {e}")

    def _src(col):
        s = row[col].strip().lower()
        s = {v.lower(): k for k, v in AUX_STYLE_SOURCE_LABELS.items()}.get(s, s)
        if s not in AUX_STYLE_SOURCES:
            raise ValueError(f"column {col}: use one of {', '.join(AUX_STYLE_SOURCES)}")
        return s

    if "neg_prompt" in row:
        v = row["neg_prompt"]
        tok["neg_prompt"] = None if v.strip().lower() == "none" else v
    if "neg_source" in row:
        tok["neg_source"] = _src("neg_source")
        if tok["neg_source"] == "unskewed" and tok.get("neg_prompt") is None:
            tok["neg_prompt"] = ""
    if "neg_skews" in row:
        tok["neg_skews"] = _get("neg_skews", _csv_skews)
    if "neg_scale" in row and version != "MRT1":
        tok["neg_scale"] = _get("neg_scale", float)
    if tok.get("neg_prompt") is not None:
        tok.setdefault("neg_source", "text")
        tok.setdefault("neg_skews", [])
        if version != "MRT1" and tok.get("neg_scale") is None:
            tok["neg_scale"] = 1.0
        if tok.get("neg_source", "text") != "text":
            tok["neg_prompt"] = tok["neg_prompt"].strip()
        if tok.get("neg_source") == "tokens":
            _get("neg_prompt", lambda s: parse_token_string(s, n))
        if version != "MRT1" and float(tok["neg_scale"]) == 0.0:
            tok["neg_prompt"] = None
    if tok.get("neg_prompt") is None:
        tok["neg_scale"] = None
        tok.pop("neg_source", None)
        tok.pop("neg_skews", None)

    if "donor_prompt" in row:
        v = row["donor_prompt"]
        tok["donor_prompt"] = None if v.strip().lower() == "none" else v
    if "donor_source" in row:
        tok["donor_source"] = _src("donor_source")
        if tok["donor_source"] == "unskewed" and tok.get("donor_prompt") is None:
            tok["donor_prompt"] = ""
    if "donor_skews" in row:
        tok["donor_skews"] = _get("donor_skews", _csv_skews)
    if "donor_levels" in row:
        tok["donor_levels"] = _get("donor_levels", lambda s: parse_level_spec(s, n))
    if tok.get("donor_prompt") is not None:
        tok.setdefault("donor_source", "text")
        tok.setdefault("donor_skews", [])
        if not tok.get("donor_levels"):
            raise ValueError("column donor_prompt: give donor_levels too (e.g. 1-3)")
    else:
        tok["donor_levels"] = []
        tok.pop("donor_source", None)
        tok.pop("donor_skews", None)

    if "token_string" in row:
        v = row["token_string"].strip()
        ts = None if v.lower() == "none" else _get("token_string",
                                                   lambda s: parse_token_string(s, n))
        tok["token_string"] = ts
    lv_cols = sorted((int(c[1:]), c) for c in cols if re.fullmatch(r"l\d+", c))
    if lv_cols:
        ts = list(tok.get("token_string") or [None] * n)
        for lv, col in lv_cols:
            if not 1 <= lv <= n:
                raise ValueError(f"column {col.upper()}: {version} has levels 1-{n}")
            v = row[col].strip()
            ts[lv - 1] = _get(col, lambda s: parse_token_string(s, 1)[0])
        tok["token_string"] = ts
    if tok.get("token_string") is not None and all(x is None for x in tok["token_string"]):
        tok.pop("token_string", None)
    if tok.get("token_string") is None:
        tok.pop("token_string", None)

    if "token_edit_level" in row:
        tok["edit_level"] = _get("token_edit_level", int) or None
    if "token_edit_value" in row:
        tok["edit_value"] = _get("token_edit_value",
                                 lambda s: -1 if s.strip().upper() == "M" else int(s))
    if tok.get("edit_level"):
        if not 1 <= int(tok["edit_level"]) <= n:
            raise ValueError(f"column token_edit_level: {version} has levels 1-{n}")
        if tok.get("edit_value") is None:
            raise ValueError("column token_edit_level: give token_edit_value too")
    else:
        tok["edit_level"], tok["edit_value"] = None, None
    if "mask_levels" in row:
        tok["mask_levels"] = _get("mask_levels", lambda s: parse_level_spec(s, n))

    job.pop("tok", None)
    if style_tokens_active(tok):
        if n is None:
            raise ValueError(f"negative prompts and style tokens don't apply to {version}")
        job["tok"] = tok
    return job


def expand_job_csv(cfg, base_jobs: List[dict]) -> List[dict]:
    """Lay each CSV row over every job the GUI settings make, row by row;
    duplicates are dropped. Each job records its row number (csv_row)."""
    j = cfg.job_csv or {}
    if not j:
        return base_jobs
    _, rows = read_job_csv(j.get("path", ""), cfg.version)

    # A row's own columns replace those settings outright, so GUI jobs that
    # differ only in them give the same job: keep one of each (worked out
    # once per set of columns), rather than applying the row to them all.
    groups = {}

    tok_fields = {"token_edit_level": "edit_level", "token_edit_value": "edit_value"}

    def _bases_for(row):
        drop = set(c for c in row if c in _JOB_CSV_PLAIN)
        if "divergence" in row:
            drop.add("diverge")
        m3_drop = {c[len("mrt3_"):] for c in row if c in _JOB_CSV_MRT3} | {"text_style"}
        tok_drop = {tok_fields.get(c, c) for c in row if c in _JOB_CSV_TOK}
        sig = (frozenset(drop), frozenset(m3_drop), frozenset(tok_drop))
        if sig not in groups:
            kept, seen_p = [], set()
            for b in base_jobs:
                proj = {k: v for k, v in b.items()
                        if k not in drop and k not in ("status", "output_path")}
                if isinstance(proj.get("mrt3"), dict):
                    proj["mrt3"] = {k: v for k, v in proj["mrt3"].items() if k not in m3_drop}
                if isinstance(proj.get("tok"), dict):
                    proj["tok"] = {k: v for k, v in proj["tok"].items() if k not in tok_drop}
                pk = json.dumps(proj, sort_keys=True, default=str)
                if pk not in seen_p:
                    seen_p.add(pk)
                    kept.append(b)
            groups[sig] = kept
        return groups[sig]

    jobs, seen = [], set()
    for r, row in enumerate(rows, start=1):
        for base in _bases_for(row):
            try:
                job = apply_job_csv_row(cfg, base, row)
            except ValueError as e:
                raise ValueError(f"Job list CSV, row {r}: {e}")
            key = json.dumps({k: v for k, v in job.items()
                              if k not in ("status", "output_path", "csv_row")},
                             sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            job["csv_row"] = r
            jobs.append(job)
    return jobs


# =====================================================================
# Persistence (resume after a crash) and CSV export
# =====================================================================

def config_fingerprint(cfg: SurveyConfig) -> str:
    d = dataclasses.asdict(cfg)
    if not d.get("mrt3"):
        d.pop("mrt3", None)  # keeps pre-MRT3 fingerprints (and resume) unchanged
    if not d.get("style_tokens"):
        d.pop("style_tokens", None)  # likewise for surveys without token settings
    if not d.get("divergence"):
        d.pop("divergence", None)  # and without divergence points
    if not d.get("job_csv"):
        d.pop("job_csv", None)  # and without a job list CSV
    payload = json.dumps(d, sort_keys=True, default=str)
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def state_file_path(output_dir: str) -> str:
    return os.path.join(output_dir, ".survey_progress.json")


def load_state(output_dir: str) -> Optional[dict]:
    path = state_file_path(output_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def save_state(output_dir: str, fingerprint: str, jobs: List[dict]):
    path = state_file_path(output_dir)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({"fingerprint": fingerprint, "jobs": jobs}, f)
    os.replace(tmp_path, path)


MANIFEST_FIELDS = [
    "index", "status", "skews", "text_prompt", "interpolate", "prompt_b",
    "alpha", "temperature", "topk", "guidance", "seed", "num_chunks",
    "crossfade", "cfg_notes", "cfg_drums", "global_scale", "midi_path",
    "midi_duration", "midi_start_time", "midi_onset_window",
    "midi_use_free_token", "start_point_path", "start_point_mode",
    "start_point_time", "start_point_duration", "style_audio_path", "style_audio_source_type",
    "style_audio_mode", "style_audio_time", "style_audio_duration",
    "zero_out", "output_path",
    # MRT3-only columns (blank for other versions), appended at the end so
    # existing columns keep their positions.
    "mrt3_input_path", "mrt3_input_start", "mrt3_input_duration",
    "mrt3_encoder_delay", "mrt3_role", "mrt3_cfg_audio", "mrt3_cfg_role",
    "mrt3_style_rvq_levels", "mrt3_use_mapper", "mrt3_mapper_seed",
    "mrt3_pre_skews", "mrt3_noise_scale",
    # Negative prompt and style-token columns (MRT1/MRT2/MRT3; blank when unused).
    "neg_prompt", "neg_scale", "token_edit_level", "token_edit_value",
    "mask_levels", "donor_prompt", "donor_levels",
    "neg_source", "neg_skews", "donor_source", "donor_skews", "token_string",
    # Divergence points (blank when unused): "time s -> seed n; ...".
    "divergence",
    # Row of the job list CSV the job came from (blank when unused).
    "csv_row",
    # The style tokens each job was generated from (M = masked level), as
    # the model's tokenizer gave them, after any edits, and the negative
    # style's; blank for jobs not yet run.
    "style_tokens_original", "style_tokens_edited", "style_tokens_negative",
]

_MRT3_MANIFEST_KEYS = ("input_path", "input_start", "input_duration", "encoder_delay",
                       "role", "cfg_audio", "cfg_role", "style_rvq_levels",
                       "use_mapper", "mapper_seed", "pre_skews", "noise_scale")


def manifest_row(i: int, job: dict) -> dict:
    """One manifest-CSV row for a job."""
    row = {
        "index": i,
        "status": job.get("status", ""),
        "skews": json.dumps(job.get("skews", [])),
        "text_prompt": job.get("text_prompt", ""),
        "interpolate": job.get("interpolate", False),
        "prompt_b": job.get("prompt_b") or "",
        "alpha": job.get("alpha", 0.0),
        "temperature": job.get("temperature", ""),
        "topk": job.get("topk", ""),
        "guidance": job.get("guidance", ""),
        "seed": job.get("seed", ""),
        "num_chunks": job.get("num_chunks", ""),
        "crossfade": job.get("crossfade", ""),
        "cfg_notes": job.get("cfg_notes", 1.0),
        "cfg_drums": job.get("cfg_drums", 1.0),
        "global_scale": job.get("global_scale", 1.0),
        "midi_path": job.get("midi_path") or "",
        "midi_duration": job.get("midi_duration"),
        "midi_start_time": job.get("midi_start_time", 0.0),
        "midi_onset_window": job.get("midi_onset_window", 1),
        "midi_use_free_token": job.get("midi_use_free_token", False),
        "start_point_path": job.get("start_point_path") or "",
        "start_point_mode": job.get("start_point_mode") or "",
        "start_point_time": job.get("start_point_time", 0.0),
        "start_point_duration": job.get("start_point_duration"),
        "style_audio_path": job.get("style_audio_path") or "",
        "style_audio_source_type": job.get("style_audio_source_type") or "",
        "style_audio_mode": job.get("style_audio_mode") or "",
        "style_audio_time": job.get("style_audio_time", 0.0),
        "style_audio_duration": job.get("style_audio_duration"),
        "zero_out": job.get("zero_out", 0),
        "output_path": job.get("output_path") or "",
    }
    m3 = job.get("mrt3") or {}
    for k in _MRT3_MANIFEST_KEYS:
        v = m3.get(k)
        row["mrt3_" + k] = "" if v is None else v
    tk_ = job.get("tok") or {}
    row["neg_prompt"] = "" if tk_.get("neg_prompt") is None else tk_["neg_prompt"]
    row["neg_scale"] = "" if tk_.get("neg_scale") is None else tk_["neg_scale"]
    row["token_edit_level"] = tk_.get("edit_level") or ""
    row["token_edit_value"] = "" if not tk_.get("edit_level") else tk_.get("edit_value")
    row["mask_levels"] = format_level_spec(tk_.get("mask_levels") or [])
    row["donor_prompt"] = "" if tk_.get("donor_prompt") is None else tk_["donor_prompt"]
    row["donor_levels"] = format_level_spec(tk_.get("donor_levels") or [])
    row["neg_source"] = tk_.get("neg_source", "") if tk_.get("neg_prompt") is not None else ""
    row["neg_skews"] = json.dumps(tk_["neg_skews"]) if tk_.get("neg_skews") else ""
    row["donor_source"] = (tk_.get("donor_source", "")
                           if tk_.get("donor_prompt") is not None else "")
    row["donor_skews"] = json.dumps(tk_["donor_skews"]) if tk_.get("donor_skews") else ""
    row["token_string"] = (" ".join(token_entry_text(v) for v in tk_["token_string"])
                           if tk_.get("token_string") else "")
    row["divergence"] = describe_divergence(job.get("diverge"))
    row["csv_row"] = job.get("csv_row", "")
    tks = job.get("tokens") or {}
    row["style_tokens_original"] = tks.get("original") or ""
    row["style_tokens_edited"] = tks.get("edited") or ""
    row["style_tokens_negative"] = tks.get("negative") or ""
    return row


def export_manifest_csv(output_dir: str, jobs: List[dict]) -> str:
    """Flatten the job list (with per-job status/output_path) into a
    timestamped CSV next to the audio files, so results can be
    sorted/filtered outside this tool, and so successive exports (e.g.
    after resuming a survey) don't overwrite earlier manifests. Returns
    the path written.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"survey_manifest_{timestamp}.csv")
    os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for i, job in enumerate(jobs, start=1):
            row = manifest_row(i, job)
            writer.writerow(row)
    return path


def job_output_name(cfg: SurveyConfig, job: dict) -> str:
    """The output filename a job renders to."""
    midi_name = None
    if job.get("midi_path"):
        midi_name = os.path.splitext(os.path.basename(job["midi_path"]))[0]

    start_name = None
    if job.get("start_point_path"):
        start_name = os.path.splitext(os.path.basename(job["start_point_path"]))[0]

    style_audio_name = None
    if job.get("style_audio_path"):
        style_audio_name = os.path.splitext(os.path.basename(job["style_audio_path"]))[0]

    fname = build_output_path(
        job["skews"], job["text_prompt"], job["temperature"], job["topk"],
        job["guidance"], job["seed"], job["num_chunks"], job["crossfade"],
        job["zero_out"], cfg.variant, cfg.deterministic,
        cfg.version, cfg_notes=job.get("cfg_notes", 1.0),
        cfg_drums=job.get("cfg_drums", 1.0),
        global_scale=job.get("global_scale", 1.0),
        interpolate=job.get("interpolate", False),
        prompt_b=job.get("prompt_b"), alpha=job.get("alpha", 0.0),
        midi_name=midi_name,
        midi_use_free_token=job.get("midi_use_free_token", False),
        start_name=start_name, start_mode=job.get("start_point_mode"),
        start_time=job.get("start_point_time", 0.0),
        start_duration=job.get("start_point_duration"),
        style_audio_name=style_audio_name, style_audio_mode=job.get("style_audio_mode"),
        style_audio_time=job.get("style_audio_time", 0.0),
        style_audio_duration=job.get("style_audio_duration"),
        style_audio_source_type=job.get("style_audio_source_type", "audio"),
        mrt3=job.get("mrt3"), tok=job.get("tok"), diverge=job.get("diverge"),
    )
    return fname


class SurveyRunner:
    def __init__(self, backend: Backend, cfg: SurveyConfig, log: Callable[[str], None]):
        self.backend = backend
        self.cfg = cfg
        self.log = log
        self.stop_flag = threading.Event()
        # Read by the GUI's progress bar: jobs finished (done, skipped or
        # failed) out of total, and the time spent on jobs generated in this
        # run, for the estimate of time left.
        self.progress = dict(finished=0, total=0, skipped=0, failed=0, generated=0,
                             gen_seconds=0.0, running=False)
        self._dv_points = divergence_points(cfg) if cfg.divergence else []

    def _job_extra(self, job: dict) -> dict:
        """cfg.extra plus the job's own MRT3, style-token and divergence
        settings."""
        if (not job.get("mrt3") and not job.get("tok") and not self._dv_points
                and not job.get("diverge")):
            return self.cfg.extra
        extra = dict(self.cfg.extra)
        if job.get("mrt3"):
            extra["mrt3"] = job["mrt3"]
        if job.get("tok"):
            extra["tok"] = job["tok"]
        if self._dv_points or job.get("diverge"):
            extra["diverge"] = job.get("diverge") or []
            # Jobs that differ only in their divergence seeds share the
            # opening up to the first point (see run_divergent_units()).
            key = json.dumps(dict(
                job={k: v for k, v in job.items()
                     if k not in ("diverge", "status", "output_path", "csv_row", "tokens")},
                version=self.cfg.version, variant=self.cfg.variant,
                deterministic=self.cfg.deterministic, extra=self.cfg.extra),
                sort_keys=True, default=str)
            # Shared up to the job's own first point (a job list CSV can give
            # each row its own), or else the survey's first point.
            first = (job["diverge"][0][0] if job.get("diverge")
                     else self._dv_points[0][0])
            extra["diverge_cache"] = dict(key=key, time=first)
        return extra

    def run(self, jobs: List[dict], resume: bool = False,
            on_progress: Callable[[int, int], None] = None):
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        fingerprint = config_fingerprint(self.cfg)

        if resume:
            state = load_state(self.cfg.output_dir)
            if state is not None and state.get("fingerprint") == fingerprint:
                jobs = state["jobs"]
                done_count = sum(1 for j in jobs if j.get("status") == "done")
                self.log(f"Resuming survey: {done_count}/{len(jobs)} jobs already done.")
            else:
                self.log("No matching saved progress found — starting fresh.")
                resume = False

        if not resume:
            save_state(self.cfg.output_dir, fingerprint, jobs)

        total = len(jobs)
        prog = self.progress
        prog.update(total=total, finished=sum(1 for j in jobs if j.get("status") == "done"),
                    skipped=0, failed=0, generated=0, gen_seconds=0.0, running=True)
        try:
            self._run_jobs(jobs, total, fingerprint, on_progress)
        finally:
            prog["running"] = False

    def _run_jobs(self, jobs, total, fingerprint, on_progress):
        prog = self.progress
        for i, job in enumerate(jobs, start=1):
            if job.get("status") == "done":
                continue
            if self.stop_flag.is_set():
                self.log(f"Stopped after {i - 1}/{total} jobs.")
                save_state(self.cfg.output_dir, fingerprint, jobs)
                manifest_path = export_manifest_csv(self.cfg.output_dir, jobs)
                self.log(f"Manifest written to {manifest_path}")
                return

            try:
                self._run_one(i, job, jobs, total, fingerprint, on_progress)
            except Exception:
                # Anything that goes wrong outside the generation itself
                # (the filename, saving progress...) also only fails this job.
                job["status"] = "error"
                self.log(f"[{i}/{total}] ERROR (job skipped):\n{traceback.format_exc()}")
                self._recover()
                prog["finished"] += 1
                prog["failed"] += 1
                try:
                    save_state(self.cfg.output_dir, fingerprint, jobs)
                except Exception:
                    pass

        manifest_path = export_manifest_csv(self.cfg.output_dir, jobs)
        self.log(f"Survey complete: {total} jobs. Manifest written to {manifest_path}")
        failed = sum(1 for j in jobs if j.get("status") == "error")
        if failed:
            self.log(f"{failed} job{'s' if failed != 1 else ''} failed (status 'error' in the "
                     "manifest; their errors are in the log above). Run the survey again and "
                     "choose Resume to retry just those.")

    def _output_name(self, job: dict) -> str:
        """The job's filename. Neighbour tokens (nK) are named by the actual
        tokens they stand for, which needs the style model to work out."""
        if job_has_neighbour_tokens(job) and self.cfg.version in STYLE_TOKEN_LEVELS:
            if getattr(self, "_sm", None) is None:
                self._sm = load_style_only_model(self.cfg.version, self.backend, log=self.log)
            job = resolve_job_neighbours(self.cfg.version, self._sm, job)
        return job_output_name(self.cfg, job)

    def _recover(self):
        """After a failed job: make the backend recompile for the next job's
        seed (a failure partway through reseeding can leave it unusable),
        and drop any shared divergence opening."""
        b = self.backend
        if hasattr(b, "current_seed"):
            b.current_seed = None
        b._dv_cache = None

    def _run_one(self, i, job, jobs, total, fingerprint, on_progress):
        prog = self.progress
        fname = self._output_name(job)
        path = os.path.join(self.cfg.output_dir, fname)

        if self.cfg.skip_existing and os.path.exists(path):
            job["status"] = "done"
            job["output_path"] = path
            self.log(f"[{i}/{total}] SKIPPED (already exists): {path}")
            save_state(self.cfg.output_dir, fingerprint, jobs)
            prog["finished"] += 1
            prog["skipped"] += 1
            if on_progress:
                on_progress(i, total)
            return

        self.log(f"[{i}/{total}] STARTED: {job}")
        job["status"] = "running"
        save_state(self.cfg.output_dir, fingerprint, jobs)
        self.backend._job_tokens = None
        self.backend._composite = None
        t_job = time.time()
        try:
            audio_obj, seconds, sr = self.backend.run_job(
                skews=job["skews"], text_prompt=job["text_prompt"],
                temperature=job["temperature"], topk=job["topk"],
                guidance=job["guidance"], seed=job["seed"],
                num_chunks=job["num_chunks"], crossfade=job["crossfade"],
                zero_out=job["zero_out"], cfg_notes=job.get("cfg_notes", 1.0),
                cfg_drums=job.get("cfg_drums", 1.0),
                global_scale=job.get("global_scale", 1.0),
                prompt_b=job.get("prompt_b"), alpha=job.get("alpha", 0.0),
                interpolate=job.get("interpolate", False),
                midi_path=job.get("midi_path"), midi_duration=job.get("midi_duration"),
                midi_start_time=job.get("midi_start_time", 0.0),
                midi_onset_window=job.get("midi_onset_window", 1),
                midi_use_free_token=job.get("midi_use_free_token", False),
                start_point_path=job.get("start_point_path"),
                start_point_mode=job.get("start_point_mode"),
                start_point_time=job.get("start_point_time", 0.0),
                start_point_duration=job.get("start_point_duration"),
                style_audio_path=job.get("style_audio_path"),
                style_audio_mode=job.get("style_audio_mode"),
                style_audio_time=job.get("style_audio_time", 0.0),
                style_audio_duration=job.get("style_audio_duration"),
                style_audio_source_type=job.get("style_audio_source_type", "audio"),
                extra=self._job_extra(job),
            )
            self.backend.write(audio_obj, path)
            self.backend.write_extras(path)
            job["status"] = "done"
            job["output_path"] = path
            self.log(f"[{i}/{total}] FINISHED: {seconds:.2f}s @ {sr}Hz -> {path}")
        except Exception:
            # A failed job is marked and skipped; the survey carries on (and
            # Resume tries it again later).
            job["status"] = "error"
            self.log(f"[{i}/{total}] ERROR (job skipped, survey continues):\n"
                     f"{traceback.format_exc()}")
            self._recover()
        toks = getattr(self.backend, "_job_tokens", None)
        if toks:
            # The style tokens the job was generated from, for the manifest.
            base, pos, neg = toks
            job["tokens"] = dict(
                original=describe_style_tokens(base),
                edited=describe_style_tokens(pos) if pos is not None else None,
                negative=describe_style_tokens(neg) if neg is not None else None)
        save_state(self.cfg.output_dir, fingerprint, jobs)
        prog["finished"] += 1
        if job["status"] == "error":
            prog["failed"] += 1
        else:
            prog["generated"] += 1
            prog["gen_seconds"] += time.time() - t_job
        if on_progress:
            on_progress(i, total)


# =====================================================================
# Tokens-only survey: the style tokens each job would send, without audio
# =====================================================================

class StyleOnlyModel:
    """A version's style model (MusicCoCa) on its own, with the small part of
    the full model's interface that the token computation uses, so a
    tokens-only survey can run without loading the generator."""

    def __init__(self, style_model, version: str):
        self._style_model = style_model
        self.style_model = style_model
        self._version = version

    def embed_style(self, source, use_mapper: bool = False, seed: int = 0):
        if self._version == "MRT1":
            return self._style_model.embed(source)
        return self._style_model.embed(source, True, use_mapper, seed)

    def tokenize_style(self, emb):
        return self._style_model.tokenize(emb)


def load_style_only_model(version: str, backend=None, log=None) -> StyleOnlyModel:
    """Reuse the loaded model's style model when the right version is
    loaded; otherwise load MusicCoCa alone (it must already be downloaded,
    which loading the full model once does)."""
    if backend is not None and getattr(backend, "model", None) is not None \
            and backend.name == version:
        m = backend.model
        return StyleOnlyModel(m.style_model if version == "MRT1" else m._style_model, version)
    if version not in STYLE_TOKEN_LEVELS:
        raise ValueError("Tokens-only surveys work on MRT1, MRT2 and MRT3 (MRT2-Torch has "
                         "its own style model).")
    try:
        from magenta_rt import musiccoca
    except ImportError as e:
        raise ImportError(f"Couldn't import magenta_rt for {version}; start MaRTiNE from "
                          f"{version}'s virtualenv.") from e
    if log:
        log(f"[Tokens] Loading the {version} style model (MusicCoCa) on its own...")
    sm = musiccoca.MusicCoCa(lazy=True) if version == "MRT1" else musiccoca.MusicCoCa()
    return StyleOnlyModel(sm, version)


def compute_job_tokens(version: str, sm, job: dict, log=None):
    """The style tokens a job sends the model, worked out the same way as
    the backends' run_job(). Returns (unedited, final, negative or None),
    each a list of ints (-1 = masked): 6 levels on MRT1, 12 on MRT2/MRT3."""
    m3 = job.get("mrt3") or {}
    tok = job.get("tok") or {}
    src = job.get("text_prompt", "")
    if job.get("style_audio_path"):
        if job.get("style_audio_source_type") == "csv":
            src = load_style_csv_embedding(job["style_audio_path"])
        else:
            dur = job.get("style_audio_duration")
            src = load_style_audio_slice(sm, job["style_audio_path"], job.get("style_audio_mode"),
                                         job.get("style_audio_time", 0.0),
                                         10.0 if dur is None else dur)
    if version == "MRT3":
        embedder = _MRT3StyleAdapter(sm, bool(m3.get("use_mapper", True)),
                                     int(m3.get("mapper_seed", 0)),
                                     pre_skews=m3.get("pre_skews") or [],
                                     noise_scale=float(m3.get("noise_scale", 1.0)))
    else:
        embedder = sm
    prompt_b, alpha = job.get("prompt_b"), job.get("alpha", 0.0)
    interpolate = job.get("interpolate", False)
    zero_out, gscale = job.get("zero_out", 0), job.get("global_scale", 1.0)
    style_emb = compute_style_embedding(embedder, src, prompt_b, alpha, interpolate)
    modified = intervene(style_emb, job.get("skews") or [], zero_out, 0, global_scale=gscale)
    n = STYLE_TOKEN_LEVELS[version]
    raw = [int(x) for x in np.asarray(sm.tokenize_style(modified)).reshape(-1)]
    base = (raw + [-1] * 12)[:n]
    levels = None
    if version == "MRT3":
        levels = int(m3.get("style_rvq_levels", 6))
        base[levels:] = [-1] * (n - levels)
    final, neg = list(base), None
    if style_tokens_active(tok):
        audio_dur = None if version == "MRT1" else 10.0
        if version == "MRT3":
            neg_embedder = _MRT3StyleAdapter(sm, bool(m3.get("use_mapper", True)),
                                             int(m3.get("mapper_seed", 0)), pre_skews=[],
                                             noise_scale=float(m3.get("noise_scale", 1.0)))

            def unskewed():
                emb = (compute_style_embedding(neg_embedder, src, prompt_b, alpha, interpolate)
                       if embedder._pre_skews else style_emb)
                return intervene(emb, [], zero_out, 0, global_scale=gscale)
        else:
            neg_embedder = sm

            def unskewed():
                return intervene(style_emb, [], zero_out, 0, global_scale=gscale)
        aux = make_aux_embedding(
            neg_embedder, unskewed,
            lambda path: load_style_audio_slice(sm, path, "head", 0.0,
                                                10.0 if audio_dur is None else audio_dur))
        pos, neg = build_job_style_tokens(tok, base, aux, sm.tokenize_style, n,
                                          neg_levels_kept=levels,
                                          resolve=neighbour_resolver(version,
                                                                     lambda: sm._style_model))
        if pos is not None:
            final = pos
    return base, final, neg


def job_has_neighbour_tokens(job: dict) -> bool:
    return any(isinstance(v, str) for v in ((job.get("tok") or {}).get("token_string") or []))


def resolve_job_neighbours(version: str, sm, job: dict, tokens=None) -> dict:
    """A copy of the job with its nK token-string entries replaced by the
    tokens they stand for, so its filename names the actual tokens, as if
    they'd been typed in. tokens: compute_job_tokens()'s result, if already
    worked out."""
    if not job_has_neighbour_tokens(job):
        return job
    base, final, _ = tokens or compute_job_tokens(version, sm, job)
    tok = dict(job["tok"])
    edited_after = set(tok.get("mask_levels") or [])
    if tok.get("edit_level"):
        edited_after.add(int(tok["edit_level"]))
    resolve = None
    ts = []
    for i, v in enumerate(tok["token_string"]):
        if isinstance(v, str):
            if (i + 1) in edited_after:
                # A later edit or mask hides the value in the final tokens:
                # work it out on its own.
                resolve = resolve or neighbour_resolver(version, lambda: sm._style_model)
                v = resolve_token_entry(v, i + 1, base[i], resolve)
            else:
                v = int(final[i])
        ts.append(v)
    tok["token_string"] = ts
    out = dict(job)
    out["tok"] = tok
    return out


TOKENS_LOG_LIMIT = 5000  # jobs listed one by one in the log during a tokens-only run


def _skew_label(d, m) -> str:
    return f"{int(d)}" + (f"{float(m):g}" if float(m) < 0 else f"+{float(m):g}")


def token_change_rows(rows: List[dict]) -> List[dict]:
    """Keep only the jobs where the style tokens change along a single-skew
    magnitude sweep. Jobs that differ only in the magnitude of their first
    skew form a sweep; within it, magnitudes are read outward from zero
    (0, then +1, +2, ... and separately -1, -2, ...), and a job is kept
    when its tokens differ from the one just before it (closer to zero).
    Each kept row's same_tokens_through gives the last magnitude with the
    same tokens. A token set that comes back after a gap is kept again.
    Jobs without a skew, and failed jobs, are always kept."""
    groups, keep = {}, set()
    for r in rows:
        job = r["_job"]
        sk = job.get("skews") or []
        if not sk or r.get("_key") is None:
            keep.add(r["_i"])
            continue
        gj = {k: v for k, v in job.items() if k not in ("status", "output_path", "skews")}
        gj["_skews"] = [[sk[0][0], None]] + [list(x) for x in sk[1:]]
        groups.setdefault(json.dumps(gj, sort_keys=True, default=str), []).append(r)
    for members in groups.values():
        by_mag = {}
        for r in members:
            by_mag.setdefault(float(r["_job"]["skews"][0][1]), r)
        zero = [by_mag[0.0]] if 0.0 in by_mag else []
        pos = zero + [by_mag[m] for m in sorted(x for x in by_mag if x > 0)]
        neg = zero + [by_mag[m] for m in sorted((x for x in by_mag if x < 0), reverse=True)]
        ends = {}  # run start's index -> label of the last magnitude in the run, per side
        for side, seq in (("+", pos), ("-", neg)):
            run_start = None
            for r in seq:
                if run_start is None or r["_key"] != run_start["_key"]:
                    run_start = r
                    keep.add(r["_i"])
                ends.setdefault(run_start["_i"], {})[side] = _skew_label(*r["_job"]["skews"][0])
        for r in members:
            if r["_i"] in ends:
                e = ends[r["_i"]]
                if zero and r is zero[0]:
                    # Zero's run reaches out in both directions.
                    r["same_tokens_through"] = f"{e.get('-')} to {e.get('+')}"
                else:
                    r["same_tokens_through"] = e.get("+") or e.get("-")
    return [r for r in rows if r["_i"] in keep]


def export_tokens_csv(cfg: SurveyConfig, jobs: List[dict], sm, log=None,
                      stop_flag: Optional[threading.Event] = None,
                      progress: Optional[dict] = None, changes_only: bool = False) -> str:
    """Write a tokens-only survey: every job's settings (as in the manifest)
    and would-be filename, plus the style tokens it sends the model, one
    column per level (-1 = masked), and which earlier job (if any) sends
    exactly the same style tokens. Each job's tokens are also logged as
    they're worked out. changes_only: write only the magnitudes where the
    tokens change (see token_change_rows())."""
    n = STYLE_TOKEN_LEVELS[cfg.version]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(cfg.output_dir, exist_ok=True)
    path = os.path.join(cfg.output_dir, f"survey_tokens{'_changes' if changes_only else ''}"
                                        f"_{timestamp}.csv")
    level_cols = [f"L{i + 1}" for i in range(n)]
    fields = (["index", "output_name", "tokens", "unedited_tokens", "negative_tokens",
               "same_tokens_as"] + (["same_tokens_through"] if changes_only else [])
              + level_cols
              + [f for f in MANIFEST_FIELDS if f not in ("index", "status", "output_path")])
    first_seen, n_dup, n_err = {}, 0, 0
    t0 = time.time()
    if progress is not None:
        progress.update(finished=0, total=len(jobs), skipped=0, failed=0, generated=0,
                        gen_seconds=0.0, running=True)
    rows = []
    for i, job in enumerate(jobs, start=1):
        if stop_flag is not None and stop_flag.is_set():
            if log:
                log(f"[Tokens] Stopped after {i - 1}/{len(jobs)} jobs.")
            break
        t_job = time.time()
        try:
            base, final, neg = compute_job_tokens(cfg.version, sm, job)
            key = (tuple(final), tuple(neg) if neg is not None else None)
            same = first_seen.setdefault(key, i)
            if same != i:
                n_dup += 1
            name = job_output_name(cfg, resolve_job_neighbours(cfg.version, sm, job,
                                                                (base, final, neg)))
            row = manifest_row(i, job)
            row.update(index=i, output_name=name,
                       tokens=describe_style_tokens(final),
                       unedited_tokens=describe_style_tokens(base),
                       negative_tokens=describe_style_tokens(neg) if neg is not None else "",
                       same_tokens_as="" if same == i else same)
            row.update({c: v for c, v in zip(level_cols, final)})
            row["_key"] = key
            ok = True
            if log and i <= TOKENS_LOG_LIMIT:
                msg = f"[Tokens] {i}/{len(jobs)} {os.path.splitext(name)[0]}: {row['tokens']}"
                if final != [int(x) for x in base]:
                    msg += f"  (unedited: {row['unedited_tokens']})"
                if neg is not None:
                    msg += f"  | negative: {row['negative_tokens']}"
                if same != i:
                    msg += f"  (same as job {same})"
                log(msg)
                if i == TOKENS_LOG_LIMIT and len(jobs) > i:
                    log(f"[Tokens] (the remaining {len(jobs) - i} jobs aren't listed here; "
                        "see the CSV)")
        except Exception as e:
            # A job that fails is written with its error and skipped.
            n_err += 1
            ok = False
            if log:
                log(f"[Tokens] Job {i} failed (skipped): {type(e).__name__}: {e}")
            try:
                row = manifest_row(i, job)
            except Exception:
                row = {}
            row.update(index=i, tokens=f"ERROR: {type(e).__name__}: {e}")
            row["_key"] = None
        row["_i"], row["_job"] = i, job
        rows.append(row)
        if progress is not None:
            progress["finished"] += 1
            if ok:
                progress["generated"] += 1
                progress["gen_seconds"] += time.time() - t_job
            else:
                progress["failed"] += 1
        if log and i > TOKENS_LOG_LIMIT and (i % 500 == 0 or i == len(jobs)):
            log(f"[Tokens] {i}/{len(jobs)} jobs ({time.time() - t0:.1f}s)")

    written = token_change_rows(rows) if changes_only else rows
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in written:
            writer.writerow({k: v for k, v in row.items() if not k.startswith("_")})
    if log:
        log(f"[Tokens] {len(first_seen)} distinct style-token inputs among {len(rows)} jobs "
            f"({n_dup} repeat an earlier job's tokens).")
        if changes_only:
            log(f"[Tokens] Wrote the {len(written)} jobs where the tokens change "
                f"(of {len(rows)}) to {path}")
        else:
            log(f"[Tokens] Written to {path}")
        if n_err:
            log(f"[Tokens] {n_err} job{'s' if n_err != 1 else ''} failed; their rows say "
                "ERROR in the tokens column.")
    if progress is not None:
        progress["running"] = False
    return path


# =====================================================================
# Tkinter GUI
# =====================================================================

class SweepRow(ttk.Frame):
    """A single sweep-parameter row: label + mode selector + inputs that
    swap depending on the chosen mode (Fixed / List / Range)."""

    def __init__(self, parent, label: str, val_type: type = float,
                 default_fixed: str = "0", default_mode: str = "fixed",
                 modes: tuple = ("fixed", "list", "range")):
        super().__init__(parent)
        self.val_type = val_type
        self.modes = modes

        ttk.Label(self, text=label, width=14, anchor="w").grid(row=0, column=0, sticky="w")

        self.mode_var = tk.StringVar(value=default_mode)
        self.mode_box = ttk.Combobox(self, textvariable=self.mode_var, state="readonly",
                                      width=8, values=list(modes))
        self.mode_box.grid(row=0, column=1, padx=4)
        self.mode_box.bind("<<ComboboxSelected>>", lambda e: self._refresh())

        self.fixed_var = tk.StringVar(value=default_fixed)
        self.list_var = tk.StringVar(value="")
        self.start_var = tk.StringVar(value="")
        self.end_var = tk.StringVar(value="")
        self.step_var = tk.StringVar(value="")

        self.fixed_entry = ttk.Entry(self, textvariable=self.fixed_var, width=14)

        self.list_entry = ttk.Entry(self, textvariable=self.list_var, width=34)

        self.range_frame = ttk.Frame(self)
        ttk.Label(self.range_frame, text="start").grid(row=0, column=0)
        ttk.Entry(self.range_frame, textvariable=self.start_var, width=8).grid(row=0, column=1, padx=2)
        ttk.Label(self.range_frame, text="end").grid(row=0, column=2)
        ttk.Entry(self.range_frame, textvariable=self.end_var, width=8).grid(row=0, column=3, padx=2)
        ttk.Label(self.range_frame, text="step").grid(row=0, column=4)
        ttk.Entry(self.range_frame, textvariable=self.step_var, width=8).grid(row=0, column=5, padx=2)

        self._refresh()

    def _refresh(self):
        for w in (self.fixed_entry, self.list_entry, self.range_frame):
            w.grid_forget()
        mode = self.mode_var.get()
        if mode == "fixed":
            self.fixed_entry.grid(row=0, column=2, sticky="w")
        elif mode == "list":
            self.list_entry.grid(row=0, column=2, sticky="w")
        elif mode == "range":
            self.range_frame.grid(row=0, column=2, sticky="w")

    def spec(self) -> dict:
        mode = self.mode_var.get()
        return dict(
            mode=mode,
            fixed=self.fixed_var.get(),
            list_str=self.list_var.get(),
            range_start=self.start_var.get() or None,
            range_end=self.end_var.get() or None,
            range_step=self.step_var.get() or None,
        )

    def set_enabled(self, enabled: bool):
        """Grey the whole row out (used when a parameter doesn't apply
        to the currently selected version, or is moot for the current
        job configuration)."""
        self.mode_box.configure(state=("readonly" if enabled else "disabled"))
        entry_state = "normal" if enabled else "disabled"
        for w in (self.fixed_entry, self.list_entry):
            w.configure(state=entry_state)
        for child in self.range_frame.winfo_children():
            try:
                child.configure(state=entry_state)
            except tk.TclError:
                pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MaRTiNE: Magenta RealTime Numerical Explorer")
        self.geometry("920x700")

        self.backend: Optional[Backend] = None
        self.log_queue: "queue.Queue[str]" = queue.Queue()
        self.runner: Optional[SurveyRunner] = None
        self.run_thread: Optional[threading.Thread] = None

        self._build_ui()
        self.after(150, self._drain_log_queue)
        self.after(500, self._refresh_summaries)

    # ---------------- UI construction ----------------

    def _build_ui(self):
        # ---------------- Buttons + Log (pinned at the bottom, always visible) ----------------
        # Packed first (with side="bottom") so they claim their space before
        # the scrollable region above claims the rest of the window.
        btn_frame = ttk.Frame(self, padding=8)
        btn_frame.pack(side="bottom", fill="x")
        ttk.Button(btn_frame, text="Preview Job Count", command=self._on_preview).pack(side="left")
        self.run_btn = ttk.Button(btn_frame, text="Run Survey", command=self._on_run)
        self.run_btn.pack(side="left", padx=8)
        self.stop_btn = ttk.Button(btn_frame, text="Stop After Current Job",
                                    command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left")
        ttk.Button(btn_frame, text="Export CSV", command=self._on_export_csv).pack(side="left", padx=8)
        self.tokens_btn = ttk.Button(btn_frame, text="Tokens Only (CSV)",
                                     command=self._on_tokens_only)
        self.tokens_btn.pack(side="left")
        self.tok_changes_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(btn_frame, text="Token changes only",
                        variable=self.tok_changes_var).pack(side="left", padx=(4, 0))
        self.job_count_var = tk.StringVar(value="")
        ttk.Label(btn_frame, textvariable=self.job_count_var, foreground="gray").pack(
            side="right")

        prog_frame = ttk.Frame(self, padding=(8, 0))
        prog_frame.pack(side="bottom", fill="x")
        self.progress_bar = ttk.Progressbar(prog_frame, mode="determinate", maximum=1)
        self.progress_bar.pack(side="left", fill="x", expand=True)
        self.progress_var = tk.StringVar(value="No survey running.")
        ttk.Label(prog_frame, textvariable=self.progress_var, width=58, anchor="e").pack(
            side="right", padx=(8, 0))
        self.after(500, self._update_progress)

        log_frame = ttk.LabelFrame(self, text="Log", padding=4)
        log_frame.pack(side="bottom", fill="x", padx=8, pady=(0, 4))
        self.log_text = scrolledtext.ScrolledText(log_frame, height=8, state="disabled", wrap="word")
        self.log_text.pack(fill="both", expand=True)

        # ---------------- Scrollable region for all survey/parameter panels ----------------
        # Everything below lives inside this canvas so the window can stay a
        # reasonable, fixed height regardless of how many sections are added.
        canvas_container = ttk.Frame(self)
        canvas_container.pack(side="top", fill="both", expand=True)

        canvas = tk.Canvas(canvas_container, highlightthickness=0)
        vscroll = ttk.Scrollbar(canvas_container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        scroll_frame = ttk.Frame(canvas)
        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        def _on_frame_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        scroll_frame.bind("<Configure>", _on_frame_configure)

        def _on_canvas_configure(event):
            canvas.itemconfig(canvas_window, width=event.width)

        canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event):
            if getattr(event, "num", None) == 4:
                canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                canvas.yview_scroll(1, "units")
            else:
                delta = getattr(event, "delta", 0)
                if delta:
                    canvas.yview_scroll(int(-1 * (delta / 120)), "units")

        # Bound on the canvas itself (entered/left) rather than bind_all, so
        # scrolling elsewhere in the app (e.g. inside the log pane) isn't hijacked.
        canvas.bind("<Enter>", lambda e: (
            canvas.bind_all("<MouseWheel>", _on_mousewheel),
            canvas.bind_all("<Button-4>", _on_mousewheel),
            canvas.bind_all("<Button-5>", _on_mousewheel),
        ))
        canvas.bind("<Leave>", lambda e: (
            canvas.unbind_all("<MouseWheel>"),
            canvas.unbind_all("<Button-4>"),
            canvas.unbind_all("<Button-5>"),
        ))

        top = ttk.Frame(scroll_frame, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="Version:").grid(row=0, column=0, sticky="w")
        self.version_var = tk.StringVar(value="MRT1")
        version_box = ttk.Combobox(top, textvariable=self.version_var, state="readonly",
                                    width=11, values=["MRT1", "MRT2", "MRT2-Torch", "MRT3"])
        version_box.grid(row=0, column=1, padx=4)
        version_box.bind("<<ComboboxSelected>>", lambda e: self._on_version_change())

        ttk.Label(top, text="Variant/size:").grid(row=0, column=2, sticky="w")
        self.variant_var = tk.StringVar(value=MRT1Backend.SIZES[0])
        self.variant_box = ttk.Combobox(top, textvariable=self.variant_var, state="readonly",
                                         width=12, values=MRT1Backend.SIZES)
        self.variant_box.grid(row=0, column=3, padx=4)

        self.deterministic_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Deterministic", variable=self.deterministic_var).grid(
            row=0, column=4, padx=8)
        self.mrt3_bf16_var = tk.BooleanVar(value=True)
        self.mrt3_bf16_check = ttk.Checkbutton(
            top, text="Half-precision (~5 GB GPU memory)",
            variable=self.mrt3_bf16_var)
        self.mrt3_bf16_check.grid(row=0, column=5, columnspan=3, sticky="w")

        ttk.Label(top, text="Output dir:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.output_dir_var = tk.StringVar(value=os.path.join(os.getcwd(), "survey_output"))
        ttk.Entry(top, textvariable=self.output_dir_var, width=48).grid(
            row=1, column=1, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(top, text="Browse...", command=self._browse_output_dir).grid(
            row=1, column=4, pady=(6, 0))

        self.load_btn = ttk.Button(top, text="Load Model", command=self._on_load_model)
        self.load_btn.grid(row=1, column=5, padx=8, pady=(6, 0))
        self.model_status_var = tk.StringVar(value="No model loaded.")
        ttk.Label(top, textvariable=self.model_status_var, foreground="gray").grid(
            row=2, column=0, columnspan=6, sticky="w", pady=(2, 0))

        self.skip_existing_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Skip jobs whose output file already exists",
                         variable=self.skip_existing_var).grid(
            row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))

        # ---------------- General ----------------
        general_frame = self._section(scroll_frame, "General", "general")

        self.prompt_row = SweepRow(general_frame, "Text prompt", str, "", "fixed",
                                    modes=("fixed", "list"))
        self.prompt_row.pack(fill="x", pady=2)

        self.temp_row = SweepRow(general_frame, "Temperature", float,
                                  str(MRT1Backend.DEFAULT_TEMPERATURE), "fixed")
        self.temp_row.pack(fill="x", pady=2)

        self.topk_row = SweepRow(general_frame, "Top-k", int, "40", "fixed")
        self.topk_row.pack(fill="x", pady=2)

        self.guidance_row = SweepRow(general_frame, "Guidance", float,
                                      str(MRT1Backend.DEFAULT_GUIDANCE), "fixed")
        self.guidance_row.pack(fill="x", pady=2)

        self.seed_row = SweepRow(general_frame, "Seed", int, "0", "fixed")
        self.seed_row.pack(fill="x", pady=2)

        self.chunks_row = SweepRow(general_frame, "Num chunks", int, "20", "fixed")
        self.chunks_row.pack(fill="x", pady=2)

        frames_frame = ttk.Frame(general_frame)
        frames_frame.pack(fill="x", pady=2)
        ttk.Label(frames_frame, text="frames/chunk", width=14, anchor="w").pack(side="left")
        self.frames_var = tk.StringVar(value=str(MRT2Backend.FRAMES_PER_CHUNK_DEFAULT))
        self.frames_entry = ttk.Entry(frames_frame, textvariable=self.frames_var, width=8)
        self.frames_entry.pack(side="left")
        ttk.Label(frames_frame, text="  (MRT2/MRT2-Torch/MRT3; ignored when MIDI or MRT3 input audio is on)",
                  foreground="gray").pack(side="left")

        self.crossfade_row = SweepRow(general_frame, "Crossfade", int, "4", "fixed")
        self.crossfade_row.pack(fill="x", pady=2)
        self.crossfade_hint_var = tk.StringVar(value="")
        ttk.Label(general_frame, textvariable=self.crossfade_hint_var,
                  foreground="gray").pack(anchor="w")

        self.scale_row = SweepRow(general_frame, "Global scale", float, "1.0", "fixed")
        self.scale_row.pack(fill="x", pady=2)
        ttk.Label(general_frame,
                  text="Multiplies the whole embedding before skews are added. "
                       "0 = same as Zero-out; -1 flips polarity; <1 attenuates; >1 amplifies. "
                       "Zero-out (in Single-skew, below) takes precedence when both apply to a job.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w")

        # ---------------- Single-skew ----------------
        sweep_container = self._section(scroll_frame, "Single-skew", "skew")

        self.include_skew_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(sweep_container, text="Apply embedding-dimension skew",
                         variable=self.include_skew_var).pack(anchor="w")

        self.dim_row = SweepRow(sweep_container, "Dimension", int, "0", "range")
        self.dim_row.start_var.set("0")
        self.dim_row.end_var.set("767")
        self.dim_row.step_var.set("1")
        self.dim_row.pack(fill="x", pady=2)

        self.mag_row = SweepRow(sweep_container, "Magnitude", float, "10", "list")
        self.mag_row.list_var.set("5, -5, 10, -10, 20, -20")
        self.mag_row.pack(fill="x", pady=2)

        zo_frame = ttk.Frame(sweep_container)
        zo_frame.pack(fill="x", pady=2)
        ttk.Label(zo_frame, text="Zero-out", width=14, anchor="w").pack(side="left")
        self.zo_true_var = tk.BooleanVar(value=False)
        self.zo_false_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(zo_frame, text="True (zero base embedding)", variable=self.zo_true_var,
                         command=self._update_zero_out_state).pack(side="left")
        ttk.Checkbutton(zo_frame, text="False (keep base embedding)", variable=self.zo_false_var,
                         command=self._update_zero_out_state).pack(side="left")

        # ---------------- Multi-skew (combine several dimensions per job) ----------------
        multiskew_frame = self._section(
            scroll_frame, "Multi-skew (several dimensions in one job)", "multiskew")

        self.include_multiskew_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(multiskew_frame, text="Apply multi-skew combination(s)",
                         variable=self.include_multiskew_var,
                         command=self._update_multiskew_enabled).pack(anchor="w")

        list_row = ttk.Frame(multiskew_frame)
        list_row.pack(fill="x", pady=2)
        ttk.Label(list_row, text="Skew list", width=14, anchor="w").pack(side="left")
        self.multiskew_list_var = tk.StringVar(value="")
        self.multiskew_list_entry = ttk.Entry(list_row, textvariable=self.multiskew_list_var, width=50)
        self.multiskew_list_entry.pack(side="left")
        ttk.Label(multiskew_frame, text="e.g. 256+7, 573-12, 610+0.5, 644-0.25",
                  foreground="gray").pack(anchor="w")

        mode_row = ttk.Frame(multiskew_frame)
        mode_row.pack(fill="x", pady=2)
        self.multiskew_mode_row = mode_row
        ttk.Label(mode_row, text="Mode", width=14, anchor="w").pack(side="left")
        self.multiskew_mode_var = tk.StringVar(value="concurrent")
        self.multiskew_mode_box = ttk.Combobox(
            mode_row, textvariable=self.multiskew_mode_var, state="readonly",
            width=12, values=["concurrent", "groups"])
        self.multiskew_mode_box.pack(side="left")
        self.multiskew_mode_box.bind("<<ComboboxSelected>>", lambda e: self._refresh_multiskew_mode())

        self.multiskew_n_row = ttk.Frame(multiskew_frame)
        ttk.Label(self.multiskew_n_row, text="Group size (n)", width=14, anchor="w").pack(side="left")
        self.multiskew_n_var = tk.StringVar(value="2")
        self.multiskew_n_entry = ttk.Entry(self.multiskew_n_row, textvariable=self.multiskew_n_var, width=6)
        self.multiskew_n_entry.pack(side="left")

        ttk.Label(multiskew_frame,
                  text="Concurrent: every listed skew applied together in every job.  "
                       "Groups of n: every n-way combination from the list is its own job "
                       "(combinations that would skew the same dimension twice are skipped).",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        # ---------------- Prompt interpolation / extrapolation ----------------
        interp_frame = self._section(scroll_frame, "Prompt interpolation / extrapolation",
                                     "interp")

        self.include_interp_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(interp_frame, text="Enable prompt interpolation/extrapolation",
                         variable=self.include_interp_var,
                         command=self._update_interp_enabled).pack(anchor="w")

        self.prompt_b_row = SweepRow(interp_frame, "Prompt B", str, "", "fixed",
                                      modes=("fixed", "list"))
        self.prompt_b_row.pack(fill="x", pady=2)

        self.alpha_row = SweepRow(interp_frame, "Alpha", float, "0.5", "fixed")
        self.alpha_row.pack(fill="x", pady=2)

        ttk.Label(interp_frame,
                  text="style = (1 - alpha) * A + alpha * B.  alpha=0 -> pure A, alpha=1 -> pure B. "
                       "Values outside [0, 1] extrapolate past B or away from it "
                       "(e.g. exaggerate what distinguishes A from B). Leave B empty to "
                       "extrapolate a single prompt away from neutral.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        # ---------------- Starting point (MRT1 and MRT2-Torch) ----------------
        start_frame = self._section(scroll_frame, "Starting point", "start",
                                    versions={"MRT1", "MRT2-Torch"})

        self.include_start_point_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(start_frame, text="Use starting point", variable=self.include_start_point_var,
                         command=self._update_start_point_enabled).pack(anchor="w")

        start_source_row = ttk.Frame(start_frame)
        start_source_row.pack(fill="x", pady=2)
        ttk.Label(start_source_row, text="Source", width=14, anchor="w").pack(side="left")
        self.start_source_mode_var = tk.StringVar(value="single")
        self.start_source_box = ttk.Combobox(
            start_source_row, textvariable=self.start_source_mode_var, state="readonly",
            width=10, values=["single", "folder"])
        self.start_source_box.pack(side="left")
        self.start_source_box.bind("<<ComboboxSelected>>", lambda e: self._update_start_point_enabled())

        start_path_row = ttk.Frame(start_frame)
        start_path_row.pack(fill="x", pady=2)
        ttk.Label(start_path_row, text="Path", width=14, anchor="w").pack(side="left")
        self.start_path_var = tk.StringVar(value="")
        self.start_path_entry = ttk.Entry(start_path_row, textvariable=self.start_path_var, width=44)
        self.start_path_entry.pack(side="left")
        self.start_browse_btn = ttk.Button(start_path_row, text="Browse...",
                                            command=self._browse_start_point_path)
        self.start_browse_btn.pack(side="left", padx=4)

        start_mode_row = ttk.Frame(start_frame)
        start_mode_row.pack(fill="x", pady=2)
        ttk.Label(start_mode_row, text="Mode", width=14, anchor="w").pack(side="left")
        self.start_mode_var = tk.StringVar(value=START_POINT_MODE_LABELS["head"])
        self.start_mode_box = ttk.Combobox(
            start_mode_row, textvariable=self.start_mode_var, state="readonly",
            width=16, values=list(START_POINT_MODE_LABELS.values()))
        self.start_mode_box.pack(side="left")
        self.start_mode_box.bind("<<ComboboxSelected>>", lambda e: self._update_start_point_enabled())
        ttk.Label(start_mode_row, text="  Custom time (s)").pack(side="left", padx=(10, 0))
        self.start_time_var = tk.StringVar(value="")
        self.start_time_entry = ttk.Entry(start_mode_row, textvariable=self.start_time_var, width=8)
        self.start_time_entry.pack(side="left", padx=(4, 0))
        ttk.Label(start_mode_row, text="  Duration (s, MRT2-Torch)").pack(side="left", padx=(10, 0))
        self.start_point_duration_var = tk.StringVar(value="8.0")
        self.start_point_duration_entry = ttk.Entry(
            start_mode_row, textvariable=self.start_point_duration_var, width=6)
        self.start_point_duration_entry.pack(side="left", padx=(4, 0))

        self.start_composite_var = tk.BooleanVar(value=False)
        self.start_composite_check = ttk.Checkbutton(
            start_frame, text="Also write a composite (_composite.wav): the source, up to where the "
                              "continuation takes over, running into the result",
            variable=self.start_composite_var)
        self.start_composite_check.pack(anchor="w", pady=2)

        ttk.Label(start_frame,
                  text="MRT1: seeds the 10-second rolling audio context from a slice of the "
                       "source file (context_tokens), so generation continues from that point "
                       "instead of from silence — 'Start of source' and 'End of source' use the "
                       "first/last 10s of the file, 'At custom time' uses the 10s immediately "
                       "preceding the given time; Duration is ignored (MRT1's window is always "
                       "10s). MRT2-Torch: seeds the model's KV cache from a slice of the source "
                       "file (prefill_f() — confirmed working: a prefilled continuation is "
                       "audibly influenced by the seed audio, unlike an unprefilled one), where "
                       "Duration sets how much audio to use (default 8s; the receptive field is "
                       "~19.7s and quality reportedly holds up to ~60s of seed audio, per the "
                       "model's own MLX export notes); source audio at any sample rate is "
                       "accepted and resampled automatically as needed. Shorter sources (or "
                       "times near the start) simply give the model less context to work with. "
                       "Folder mode surveys every audio file in the folder as its own sweep "
                       "axis. Not supported on the JAX MRT2 backend. Composite: with a custom "
                       "time, the source is cut at that time, since that is where the "
                       "continuation starts. It is written only for jobs generated while the box "
                       "is ticked, not for ones skipped as already done.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))


        # ---------------- Style source (any version) ----------------
        style_audio_frame = self._section(scroll_frame, "Style source (audio or CSV in place of "
                                          "the text prompt)", "style_source")

        self.include_style_audio_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(style_audio_frame, text="Override Text prompt above with an external source",
                         variable=self.include_style_audio_var,
                         command=self._update_style_audio_enabled).pack(anchor="w")

        style_audio_type_row = ttk.Frame(style_audio_frame)
        style_audio_type_row.pack(fill="x", pady=2)
        ttk.Label(style_audio_type_row, text="Source type", width=14, anchor="w").pack(side="left")
        self.style_audio_source_type_var = tk.StringVar(value="Audio file")
        self.style_audio_type_box = ttk.Combobox(
            style_audio_type_row, textvariable=self.style_audio_source_type_var, state="readonly",
            width=14, values=["Audio file", "CSV embedding"])
        self.style_audio_type_box.pack(side="left")
        self.style_audio_type_box.bind(
            "<<ComboboxSelected>>", lambda e: self._update_style_audio_enabled())

        self.style_audio_tether_var = tk.BooleanVar(value=False)
        self.style_audio_tether_check = ttk.Checkbutton(
            style_audio_frame,
            text="Tether to starting point (same file, same window; audio only; MRT1/MRT2-Torch)",
            variable=self.style_audio_tether_var, command=self._update_style_audio_enabled)
        self.style_audio_tether_check.pack(anchor="w")

        style_audio_source_row = ttk.Frame(style_audio_frame)
        style_audio_source_row.pack(fill="x", pady=2)
        ttk.Label(style_audio_source_row, text="Source", width=14, anchor="w").pack(side="left")
        self.style_audio_source_mode_var = tk.StringVar(value="single")
        self.style_audio_source_box = ttk.Combobox(
            style_audio_source_row, textvariable=self.style_audio_source_mode_var, state="readonly",
            width=10, values=["single", "folder"])
        self.style_audio_source_box.pack(side="left")
        self.style_audio_source_box.bind(
            "<<ComboboxSelected>>", lambda e: self._update_style_audio_enabled())

        style_audio_path_row = ttk.Frame(style_audio_frame)
        style_audio_path_row.pack(fill="x", pady=2)
        ttk.Label(style_audio_path_row, text="Path", width=14, anchor="w").pack(side="left")
        self.style_audio_path_var = tk.StringVar(value="")
        self.style_audio_path_entry = ttk.Entry(
            style_audio_path_row, textvariable=self.style_audio_path_var, width=44)
        self.style_audio_path_entry.pack(side="left")
        self.style_audio_browse_btn = ttk.Button(
            style_audio_path_row, text="Browse...", command=self._browse_style_audio_path)
        self.style_audio_browse_btn.pack(side="left", padx=4)

        style_audio_mode_row = ttk.Frame(style_audio_frame)
        style_audio_mode_row.pack(fill="x", pady=2)
        ttk.Label(style_audio_mode_row, text="Mode", width=14, anchor="w").pack(side="left")
        self.style_audio_mode_var = tk.StringVar(value=START_POINT_MODE_LABELS["head"])
        self.style_audio_mode_box = ttk.Combobox(
            style_audio_mode_row, textvariable=self.style_audio_mode_var, state="readonly",
            width=16, values=list(START_POINT_MODE_LABELS.values()))
        self.style_audio_mode_box.pack(side="left")
        self.style_audio_mode_box.bind(
            "<<ComboboxSelected>>", lambda e: self._update_style_audio_enabled())
        ttk.Label(style_audio_mode_row, text="  Custom time (s)").pack(side="left", padx=(10, 0))
        self.style_audio_time_var = tk.StringVar(value="")
        self.style_audio_time_entry = ttk.Entry(
            style_audio_mode_row, textvariable=self.style_audio_time_var, width=8)
        self.style_audio_time_entry.pack(side="left", padx=(4, 0))
        ttk.Label(style_audio_mode_row, text="  Duration (s)").pack(side="left", padx=(10, 0))
        self.style_audio_duration_var = tk.StringVar(value="10.0")
        self.style_audio_duration_entry = ttk.Entry(
            style_audio_mode_row, textvariable=self.style_audio_duration_var, width=6)
        self.style_audio_duration_entry.pack(side="left", padx=(4, 0))

        ttk.Label(style_audio_frame,
                  text="Audio file (any version): embeds a slice of the source into the "
                       "model's style-conditioning space in place of the Text prompt above. "
                       "MRT1/MRT2 (JAX): model.embed_style() accepts audio directly and pools it "
                       "into a single style vector, the same way it does for text. MRT2-Torch: "
                       "model.processor routes a (samples, sample_rate) pair to MusicCoCa's audio "
                       "tower the same way — confirmed working via a standalone probe script "
                       "before being wired in here (ranks plausible genre words highest by "
                       "similarity, and produces audibly-influenced continuations vs. a "
                       "text-styled control); source audio at any sample rate is accepted and "
                       "resampled automatically as needed. MRT3: works the same way — the slice "
                       "is embedded by MusicCoCa's audio encoder and becomes style tokens like a "
                       "text prompt (skews, token edits and negatives apply; the text mapper "
                       "settings don't). This is separate from MRT3's input audio, which is the "
                       "track it accompanies; the two can be used together. Duration controls "
                       "how much audio is pooled over: the audio is cut into 10 s clips that are "
                       "embedded and averaged, and a last clip shorter than 10 s is padded with "
                       "silence, so multiples of 10 s (10, 20, 30) pool most cleanly. Tethering ignores the settings above and instead reuses the "
                       "starting point's own file and window exactly, so the continuation is "
                       "guided by a style read from the same audio it's continuing — requires "
                       "'Use starting point' too, only applies to an audio source, and therefore "
                       "needs a version with starting-point support (MRT1 or MRT2-Torch, not JAX "
                       "MRT2). CSV embedding (any version): imports an arbitrary 768-value CSV "
                       "directly as the style embedding, skipping the embedding step entirely — "
                       "for externally computed or hand-crafted embeddings (mode/time/duration/"
                       "tethering don't apply, since a raw embedding has no time window). Folder "
                       "mode (when not tethered) surveys every file as its own sweep axis.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))


        # ---------------- MIDI conditioning (MRT2 / MRT2-Torch only) ----------------
        midi_frame = self._section(scroll_frame, "MIDI conditioning", "midi",
                                   versions=set(MRT2_LIKE_VERSIONS))

        self.include_midi_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(midi_frame, text="Use MIDI conditioning", variable=self.include_midi_var,
                         command=self._update_midi_enabled).pack(anchor="w")

        source_row = ttk.Frame(midi_frame)
        source_row.pack(fill="x", pady=2)
        ttk.Label(source_row, text="Source", width=14, anchor="w").pack(side="left")
        self.midi_source_mode_var = tk.StringVar(value="single")
        self.midi_source_box = ttk.Combobox(
            source_row, textvariable=self.midi_source_mode_var, state="readonly",
            width=10, values=["single", "folder"])
        self.midi_source_box.pack(side="left")
        self.midi_source_box.bind("<<ComboboxSelected>>", lambda e: self._update_midi_enabled())

        path_row = ttk.Frame(midi_frame)
        path_row.pack(fill="x", pady=2)
        ttk.Label(path_row, text="Path", width=14, anchor="w").pack(side="left")
        self.midi_path_var = tk.StringVar(value="")
        self.midi_path_entry = ttk.Entry(path_row, textvariable=self.midi_path_var, width=44)
        self.midi_path_entry.pack(side="left")
        self.midi_browse_btn = ttk.Button(path_row, text="Browse...", command=self._browse_midi_path)
        self.midi_browse_btn.pack(side="left", padx=4)

        params_row = ttk.Frame(midi_frame)
        params_row.pack(fill="x", pady=2)
        ttk.Label(params_row, text="Duration (s)", width=14, anchor="w").pack(side="left")
        self.midi_duration_var = tk.StringVar(value="full")
        self.midi_duration_entry = ttk.Entry(params_row, textvariable=self.midi_duration_var, width=8)
        self.midi_duration_entry.pack(side="left", padx=(0, 12))
        ttk.Label(params_row, text="Start time (s)").pack(side="left")
        self.midi_start_time_var = tk.StringVar(value="0.0")
        self.midi_start_time_entry = ttk.Entry(params_row, textvariable=self.midi_start_time_var, width=8)
        self.midi_start_time_entry.pack(side="left", padx=(4, 12))
        ttk.Label(params_row, text="Onset window (frames)").pack(side="left")
        self.midi_onset_window_var = tk.StringVar(value="1")
        self.midi_onset_window_entry = ttk.Entry(
            params_row, textvariable=self.midi_onset_window_var, width=6)
        self.midi_onset_window_entry.pack(side="left", padx=(4, 0))

        free_row = ttk.Frame(midi_frame)
        free_row.pack(fill="x", pady=2)
        self.midi_use_free_token_var = tk.BooleanVar(value=False)
        self.midi_free_check = ttk.Checkbutton(
            free_row, text="Use 'free' token for sustained notes (looser sync)",
            variable=self.midi_use_free_token_var)
        self.midi_free_check.pack(anchor="w")

        ttk.Label(midi_frame,
                  text="Folder mode surveys every .mid/.midi file in the folder as its own sweep "
                       "axis, combined with everything else. Requires 'pip install pretty_midi'. "
                       "Duration 'full' uses the whole file. When enabled, Num chunks and "
                       "frames/chunk (in General, above) are ignored — clip length is set by the "
                       "MIDI data (or Duration) instead, generated frame-by-frame. The 'free' token "
                       "choice is recorded in the output filename so runs with and without it don't "
                       "collide under Skip-existing.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 4))

        self.cfg_notes_row = SweepRow(midi_frame, "cfg_notes", float, "1.0", "fixed")
        self.cfg_notes_row.pack(fill="x", pady=2)
        self.cfg_drums_row = SweepRow(midi_frame, "cfg_drums", float, "1.0", "fixed")
        self.cfg_drums_row.pack(fill="x", pady=2)
        self.cfg_range_hint_var = tk.StringVar(value="")
        ttk.Label(midi_frame, textvariable=self.cfg_range_hint_var,
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(2, 0))

        # ---------------- Style tokens (MRT1, MRT2, MRT3) ----------------
        tok_frame = self._section(scroll_frame, "Style tokens", "tokens",
                                  versions=set(STYLE_TOKEN_LEVELS))
        self.mrt3_levels_row = SweepRow(tok_frame, "Style RVQ levels", int, "6", "fixed")
        self.mrt3_levels_row.pack(fill="x", pady=2)
        ttk.Label(self.mrt3_levels_row, text="MRT3: how many of the 12 levels reach the model "
                                             "(Google's default 6)",
                  foreground="gray").grid(row=0, column=3, sticky="w", padx=4)
        self.tok_string_row = SweepRow(tok_frame, "Style tokens", str, "", "fixed",
                                       modes=("fixed", "list"))
        self.tok_string_row.pack(fill="x", pady=2)
        ttk.Label(self.tok_string_row, text="blank = none; e.g. '* * 500 * M' (* keeps)",
                  foreground="gray").grid(row=0, column=3, sticky="w", padx=4)

        lvl_head = ttk.Frame(tok_frame)
        lvl_head.pack(fill="x", pady=(6, 0))
        self.tok_levels_var = tk.BooleanVar(value=False)
        self.tok_levels_check = ttk.Checkbutton(
            lvl_head, text="Sweep token levels individually", variable=self.tok_levels_var,
            command=self._update_tok_enabled)
        self.tok_levels_check.pack(side="left")
        ttk.Label(lvl_head, text="   Swept levels:").pack(side="left")
        self.tok_levels_mode_var = tk.StringVar(value="one swept level at a time")
        self.tok_levels_mode_box = ttk.Combobox(
            lvl_head, textvariable=self.tok_levels_mode_var, state="readonly", width=28,
            values=["one swept level at a time", "every combination of swept levels"])
        self.tok_levels_mode_box.pack(side="left", padx=4)
        self.tok_levels_unchanged_var = tk.BooleanVar(value=True)
        self.tok_levels_unchanged_check = ttk.Checkbutton(
            lvl_head, text="Include unchanged tokens", variable=self.tok_levels_unchanged_var)
        self.tok_levels_unchanged_check.pack(side="left", padx=(8, 0))
        self.tok_levels_frame = ttk.Frame(tok_frame)
        self.tok_level_rows = []
        for i in range(12):
            row = SweepRow(self.tok_levels_frame, f"Level {i + 1}", str, "*", "fixed")
            row.pack(fill="x", pady=1)
            self.tok_level_rows.append(row)
        self.tok_levels_help = ttk.Label(self.tok_levels_frame,
                  text="Each level: * (unchanged), M (mask), a value 0-1023, nK (the K-th "
                       "nearest token to the level's own token, e.g. n1), ~K (the own token "
                       "and its K nearest: ~2 = *, n1, n2), a list ('0, 512, M') or a range "
                       "(0 to 1023 step 64). A level with a single "
                       "value (M, or one number) is fixed: it applies to every job. Levels "
                       "with several values are swept: 'one swept level at a time' runs each "
                       "swept level's values with the other swept levels unchanged (the jobs "
                       "add up); 'every combination' multiplies them. Untick 'Include unchanged "
                       "tokens' to leave out the job where every swept level keeps its own "
                       "token (e.g. when that clip already exists). Applied on top of "
                       "Style tokens.", foreground="gray", wraplength=780,
                  justify="left")
        self.tok_levels_help.pack(anchor="w")
        self.tok_levels_anchor = lvl_head
        self.tok_hint_var = tk.StringVar(value="")
        ttk.Label(tok_frame, textvariable=self.tok_hint_var, foreground="gray",
                  wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        # ---------------- Negative style (MRT1, MRT2, MRT3) ----------------
        neg_frame = self._section(scroll_frame, "Negative style", "negative",
                                  versions=set(STYLE_TOKEN_LEVELS))
        self.tok_neg_var = tk.BooleanVar(value=False)
        self.tok_neg_check = ttk.Checkbutton(
            neg_frame, text="Negative style (guide generation away from it)",
            variable=self.tok_neg_var, command=self._update_tok_enabled)
        self.tok_neg_check.pack(anchor="w")
        self.tok_neg_source_var, self.tok_neg_source_box, self.tok_neg_skews_var, \
            self.tok_neg_skews_entry = self._aux_source_rows(neg_frame, "Neg. source", "Neg. skews")
        self.tok_neg_prompt_row = SweepRow(neg_frame, "Neg. prompt", str, "", "fixed",
                                           modes=("fixed", "list"))
        self.tok_neg_prompt_row.pack(fill="x", pady=2)
        self.tok_neg_scale_row = SweepRow(neg_frame, "Neg. strength", float, "1.0", "fixed")
        self.tok_neg_scale_row.pack(fill="x", pady=2)
        self.tok_neg_scale_hint_var = tk.StringVar(value="")
        ttk.Label(self.tok_neg_scale_row, textvariable=self.tok_neg_scale_hint_var,
                  foreground="gray").grid(row=0, column=3, sticky="w", padx=4)
        self.tok_neg_hint_var = tk.StringVar(value="")
        ttk.Label(neg_frame, textvariable=self.tok_neg_hint_var, foreground="gray",
                  wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        # ---------------- Token neighbours (MRT1, MRT2, MRT3) ----------------
        nb_frame = self._section(scroll_frame, "Token neighbours", "neighbours",
                                 versions=set(STYLE_TOKEN_LEVELS))
        nb_row = ttk.Frame(nb_frame)
        nb_row.pack(fill="x", pady=2)
        self.nb_level_var = tk.StringVar(value="1")
        self.nb_token_var = tk.StringVar(value="")
        self.nb_other_var = tk.StringVar(value="")
        self.nb_count_var = tk.StringVar(value="10")
        for label, var, w in (("Level", self.nb_level_var, 4), ("Token", self.nb_token_var, 6),
                              ("Compare with", self.nb_other_var, 18),
                              ("Nearest", self.nb_count_var, 5)):
            ttk.Label(nb_row, text=label).pack(side="left", padx=(0, 4))
            ttk.Entry(nb_row, textvariable=var, width=w).pack(side="left", padx=(0, 12))
        self.nb_btn = ttk.Button(nb_row, text="Look up", command=self._on_neighbours)
        self.nb_btn.pack(side="left")
        ttk.Label(nb_frame, foreground="gray", wraplength=780, justify="left", text=(
            "Each level has its own codebook of 1024 vectors in the 768-dim style space, and "
            "a token names one of them; the style is roughly the sum of its levels' vectors. "
            "Look up lists a token's nearest tokens at that level (Nearest), and how far it "
            "is from the Compare with tokens (several, comma-separated): their distance (the "
            "measure the tokenizer uses to choose tokens), and how many tokens are nearer. "
            "The results go to the log. In Style tokens, nK and ~K use the same neighbours.")
        ).pack(anchor="w", pady=(4, 0))

        # ---------------- Divergence points (MRT1, MRT2, MRT3) ----------------
        dv_frame = self._section(scroll_frame, "Divergence points", "diverge",
                                 versions={"MRT1", "MRT2", "MRT3"})
        self.dv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(dv_frame, text="Divergence points (change the sampling seed partway "
                                       "through each clip)",
                        variable=self.dv_var, command=self._update_dv_enabled).pack(anchor="w")
        self.dv_original_var = tk.BooleanVar(value=True)
        self.dv_original_check = ttk.Checkbutton(
            dv_frame, text="Also render each clip without divergence (the shared original)",
            variable=self.dv_original_var)
        self.dv_original_check.pack(anchor="w", pady=(0, 2))
        self.dv_rows = []
        for i in range(self.DIVERGE_POINTS):
            row = ttk.Frame(dv_frame)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=f"Point {i + 1} at (s)", width=14, anchor="w").pack(side="left")
            tvar = tk.StringVar(value="")
            tentry = ttk.Entry(row, textvariable=tvar, width=8)
            tentry.pack(side="left", padx=(0, 8))
            seeds = SweepRow(row, "New seeds", int, "1", "list")
            seeds.list_var.set("1, 2, 3")
            seeds.pack(side="left", fill="x")
            self.dv_rows.append((tvar, tentry, seeds))
        self.dv_hint_var = tk.StringVar(value="")
        ttk.Label(dv_frame, textvariable=self.dv_hint_var, foreground="gray",
                  wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        # ---------------- Job list from CSV (all versions) ----------------
        csv_frame = self._section(scroll_frame, "Job list from CSV", "csv")
        self.jcsv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(csv_frame, text="Use a job list CSV (each row's values replace the "
                                        "other sections' settings, for every job)",
                        variable=self.jcsv_var, command=self._update_jcsv_enabled).pack(anchor="w")
        jrow = ttk.Frame(csv_frame)
        jrow.pack(fill="x", pady=2)
        ttk.Label(jrow, text="CSV file", width=14, anchor="w").pack(side="left")
        self.jcsv_path_var = tk.StringVar(value="")
        self.jcsv_entry = ttk.Entry(jrow, textvariable=self.jcsv_path_var, width=60)
        self.jcsv_entry.pack(side="left")
        self.jcsv_browse = ttk.Button(jrow, text="Browse...", command=self._browse_jcsv)
        self.jcsv_browse.pack(side="left", padx=4)
        self.jcsv_status_var = tk.StringVar(value="")
        ttk.Label(csv_frame, textvariable=self.jcsv_status_var, wraplength=780,
                  justify="left").pack(anchor="w", pady=(2, 0))
        ttk.Label(csv_frame, foreground="gray", wraplength=780, justify="left", text=(
            "Use the survey manifest's column names (case and spaces don't matter), e.g. skews, "
            "zero_out, text_prompt, seed, guidance, token_string, L1-L12, neg_prompt, "
            "divergence, mrt3_role. Each row is applied to every job the other sections make: "
            "its columns replace those settings and sweeps, everything else is swept as usual, "
            "and duplicate jobs are dropped. A blank cell uses the section's setting. Values are "
            "written as the manifest writes them (skews [[12, 5.0]] or 12+5, divergence "
            "8s->seed 2 or 8:2; none clears skews, a negative prompt or divergence). A whole "
            "earlier manifest works too: its index, status and output_path are skipped."
        )).pack(anchor="w", pady=(4, 0))

        # ---------------- MRT3: audio input & accompaniment (MRT3 only) ----------------
        mrt3_frame = self._section(scroll_frame, "MRT3 audio input & accompaniment",
                                   "mrt3_input", versions={"MRT3"})

        self.mrt3_include_input_var = tk.BooleanVar(value=False)
        self.mrt3_input_check = ttk.Checkbutton(
            mrt3_frame, text="Use input audio (generate an accompaniment to a track)",
            variable=self.mrt3_include_input_var, command=self._update_mrt3_enabled)
        self.mrt3_input_check.pack(anchor="w", pady=(4, 0))

        m3_source_row = ttk.Frame(mrt3_frame)
        m3_source_row.pack(fill="x", pady=2)
        ttk.Label(m3_source_row, text="Source", width=14, anchor="w").pack(side="left")
        self.mrt3_source_mode_var = tk.StringVar(value="single")
        self.mrt3_source_box = ttk.Combobox(
            m3_source_row, textvariable=self.mrt3_source_mode_var, state="readonly",
            width=10, values=["single", "folder"])
        self.mrt3_source_box.pack(side="left")

        m3_path_row = ttk.Frame(mrt3_frame)
        m3_path_row.pack(fill="x", pady=2)
        ttk.Label(m3_path_row, text="Path", width=14, anchor="w").pack(side="left")
        self.mrt3_input_path_var = tk.StringVar(value="")
        self.mrt3_input_path_entry = ttk.Entry(m3_path_row, textvariable=self.mrt3_input_path_var,
                                               width=44)
        self.mrt3_input_path_entry.pack(side="left")
        self.mrt3_browse_btn = ttk.Button(m3_path_row, text="Browse...",
                                          command=self._browse_mrt3_input_path)
        self.mrt3_browse_btn.pack(side="left", padx=4)

        m3_params_row = ttk.Frame(mrt3_frame)
        m3_params_row.pack(fill="x", pady=2)
        ttk.Label(m3_params_row, text="Start (s)", width=14, anchor="w").pack(side="left")
        self.mrt3_input_start_var = tk.StringVar(value="0.0")
        self.mrt3_input_start_entry = ttk.Entry(m3_params_row, textvariable=self.mrt3_input_start_var,
                                                width=8)
        self.mrt3_input_start_entry.pack(side="left", padx=(0, 12))
        ttk.Label(m3_params_row, text="Duration (s)").pack(side="left")
        self.mrt3_input_duration_var = tk.StringVar(value="full")
        self.mrt3_input_duration_entry = ttk.Entry(
            m3_params_row, textvariable=self.mrt3_input_duration_var, width=8)
        self.mrt3_input_duration_entry.pack(side="left", padx=(4, 12))

        m3_mix_row = ttk.Frame(mrt3_frame)
        m3_mix_row.pack(fill="x", pady=2)
        self.mrt3_write_mix_var = tk.BooleanVar(value=True)
        self.mrt3_mix_check = ttk.Checkbutton(
            m3_mix_row, text="Also write an input-left / output-right mix (_LRmix.wav), "
                             "output delayed by 7 +", variable=self.mrt3_write_mix_var)
        self.mrt3_mix_check.pack(side="left")
        self.mrt3_mix_offset_var = tk.StringVar(value="0")
        self.mrt3_mix_offset_entry = ttk.Entry(m3_mix_row, textvariable=self.mrt3_mix_offset_var,
                                               width=4)
        self.mrt3_mix_offset_entry.pack(side="left", padx=4)
        ttk.Label(m3_mix_row, text="frames").pack(side="left")
        m3_sum_row = ttk.Frame(mrt3_frame)
        m3_sum_row.pack(fill="x", pady=2)
        self.mrt3_write_sum_var = tk.BooleanVar(value=False)
        self.mrt3_sum_check = ttk.Checkbutton(
            m3_sum_row, text="Also write a summed stereo mix (_sum.wav): input + output, left "
                             "with left and right with right, same output delay",
            variable=self.mrt3_write_sum_var)
        self.mrt3_sum_check.pack(side="left")

        self.mrt3_cfg_audio_row = SweepRow(mrt3_frame, "Audio guidance", float, "0.6", "fixed")
        self.mrt3_cfg_audio_row.pack(fill="x", pady=2)

        self.mrt3_role_row = SweepRow(mrt3_frame, "Role", str, "masked", "fixed",
                                      modes=("fixed", "list"))
        self.mrt3_role_row.pack(fill="x", pady=2)
        ttk.Label(mrt3_frame, text="    Roles: " + ", ".join(MRT3_ROLE_CHOICES)
                  + "   (list mode: e.g. 'bass, drums+other, masked')",
                  foreground="gray").pack(anchor="w")
        self.mrt3_cfg_role_row = SweepRow(mrt3_frame, "Role guidance", float, "3.6", "fixed")
        self.mrt3_cfg_role_row.pack(fill="x", pady=2)
        mapper_frame = self._section(scroll_frame, "MRT3 text mapper", "mapper",
                                     versions={"MRT3"})
        m3_mapper_row = ttk.Frame(mapper_frame)
        m3_mapper_row.pack(fill="x", pady=2)
        ttk.Label(m3_mapper_row, text="Text mapper", width=14, anchor="w").pack(side="left")
        self.mrt3_mapper_on_var = tk.BooleanVar(value=True)
        self.mrt3_mapper_off_var = tk.BooleanVar(value=False)
        self.mrt3_mapper_on_check = ttk.Checkbutton(m3_mapper_row, text="On",
                                                    variable=self.mrt3_mapper_on_var)
        self.mrt3_mapper_on_check.pack(side="left")
        self.mrt3_mapper_off_check = ttk.Checkbutton(m3_mapper_row, text="Off",
                                                     variable=self.mrt3_mapper_off_var)
        self.mrt3_mapper_off_check.pack(side="left")
        self.mrt3_mapper_seed_row = SweepRow(mapper_frame, "Mapper seed", int, "0", "fixed")
        self.mrt3_mapper_seed_row.pack(fill="x", pady=2)
        self.mrt3_noise_row = SweepRow(mapper_frame, "Mapper noise", float, "1.0", "fixed")
        self.mrt3_noise_row.pack(fill="x", pady=2)
        ttk.Label(self.mrt3_noise_row, text="x scale (1 = Google's; 0 = none)",
                  foreground="gray").grid(row=0, column=3, sticky="w", padx=4)

        self.mrt3_pre_skew_var = tk.BooleanVar(value=False)
        self.mrt3_pre_skew_check = ttk.Checkbutton(
            mapper_frame, text="Pre-mapper skew (added to the raw text embedding before the "
                             "mapper; combines with the ordinary skews)",
            variable=self.mrt3_pre_skew_var, command=self._update_mrt3_enabled)
        self.mrt3_pre_skew_check.pack(anchor="w", pady=(4, 0))
        self.mrt3_pre_dim_row = SweepRow(mapper_frame, "Pre dimension", int, "0", "fixed")
        self.mrt3_pre_dim_row.pack(fill="x", pady=2)
        self.mrt3_pre_mag_row = SweepRow(mapper_frame, "Pre magnitude", float, "1.0", "fixed")
        self.mrt3_pre_mag_row.pack(fill="x", pady=2)
        m3_pre_list_row = ttk.Frame(mapper_frame)
        m3_pre_list_row.pack(fill="x", pady=2)
        ttk.Label(m3_pre_list_row, text="Pre extra skews", width=14, anchor="w").pack(side="left")
        self.mrt3_pre_list_var = tk.StringVar(value="")
        self.mrt3_pre_list_entry = ttk.Entry(m3_pre_list_row, textvariable=self.mrt3_pre_list_var,
                                             width=34)
        self.mrt3_pre_list_entry.pack(side="left", padx=4)
        ttk.Label(m3_pre_list_row, text="optional, applied together in every job, e.g. "
                                        "'256+7, 573-12'", foreground="gray").pack(side="left")

        ttk.Label(mapper_frame,
                  text="Text mapper: MRT3's text-to-audio-space mapping of text prompts "
                       "(Google's examples use it); its seed varies the mapping's random "
                       "component, and Mapper noise scales that random input (0 = a fixed, "
                       "'central' reading of the prompt). Pre-mapper skews are added to the "
                       "raw text embedding before the mapper (the log shows that embedding's "
                       "norm, for choosing magnitudes); with the mapper off they act before "
                       "normalization. All of these apply to text prompts only (each prompt, "
                       "when interpolating), not to audio/CSV style sources or zero-out jobs.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        ttk.Label(mrt3_frame,
                  text="Input audio: the track is encoded (once per file) and fed to MRT3 one "
                       "40 ms frame at a time, like MIDI conditioning; clip length follows the "
                       "input (Start/Duration; 'full' = to the end), so Num chunks and "
                       "frames/chunk are ignored. Without input audio, MRT3 runs with its input "
                       "masked, as a plain style-prompted generator, and Num chunks x "
                       "frames/chunk set the length. Role: bass, drums, other, bass+drums, "
                       "bass+other, drums+other, bass+drums+other, or masked (list mode sweeps "
                       "them, e.g. 'bass, drums'). 'Guidance' in General is MRT3's style "
                       "guidance (-1 to 4, steps of 0.2); Audio guidance is 0 to 2 (steps of "
                       "0.1); Role guidance -1 to 4 (steps of 0.2). MRT3 rounds guidance to "
                       "those steps, and so does the job list, so values that would sound "
                       "identical aren't rendered twice. Mixes: MRT3 plays ahead of its "
                       "input, so the output is delayed 7 frames (40 ms each) to line up; the "
                       "extra offset is a manual correction on top (negative values allowed). "
                       "Harmony may still lag, since chord changes can't be anticipated.",
                  foreground="gray", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        self._layout_sections()
        self._on_version_change()
        self._update_zero_out_state()
        self._refresh_multiskew_mode()
        self._update_multiskew_enabled()
        self._update_interp_enabled()
        self._update_start_point_enabled()
        self._update_midi_enabled()

    # ---------------- callbacks ----------------

    def _on_version_change(self):
        version = self.version_var.get()
        backend_cls = BACKENDS[version]
        sizes = backend_cls.SIZES
        self.variant_box["values"] = sizes
        self.variant_var.set(sizes[0])
        is_v1 = version == "MRT1"
        is_mrt2_like = version in MRT2_LIKE_VERSIONS

        # Temperature, Guidance and Top-k defaults match each model's own defaults.
        self.temp_row.fixed_var.set(str(backend_cls.DEFAULT_TEMPERATURE))
        self.guidance_row.fixed_var.set(str(backend_cls.DEFAULT_GUIDANCE))
        self.topk_row.fixed_var.set(str(getattr(backend_cls, "DEFAULT_TOPK", 40)))

        # Crossfade only applies to MRT1; grey it out (rather than
        # hide it) for MRT2/MRT2-Torch so row order stays stable.
        self.crossfade_row.set_enabled(is_v1)
        self.crossfade_hint_var.set(
            "" if is_v1 else "Crossfade only applies to MRT1 and is ignored here.")

        # cfg_notes / cfg_drums only apply to MRT2/MRT2-Torch; frames-per-chunk
        # to everything but MRT1 (see _update_chunks_enabled()).
        self.cfg_notes_row.set_enabled(is_mrt2_like)
        self.cfg_drums_row.set_enabled(is_mrt2_like)

        # Valid cfg_notes/cfg_drums ranges differ between the JAX and
        # PyTorch backends (checked against each backend's own clamping),
        # so this hint is backend-specific rather than a single static note.
        if version == "MRT2":
            self.cfg_range_hint_var.set(
                "CFG weights on the notes/drums conditioning above; only take effect "
                "when MIDI conditioning is enabled. Valid range (JAX MRT2): cfg_notes "
                "0.0-8.0 (steps of 0.2), cfg_drums 0.0-8.0 (steps of 1.0).")
        elif version == "MRT2-Torch":
            self.cfg_range_hint_var.set(
                "CFG weights on the notes/drums conditioning above; only take effect "
                "when MIDI conditioning is enabled. Valid range (PyTorch port): "
                "cfg_notes -1.0-7.0 (steps of 0.2), cfg_drums -1.0-7.0 (steps of 1.0).")
        else:
            self.cfg_range_hint_var.set(
                "CFG weights on the notes/drums conditioning above; only take effect "
                "when MIDI conditioning is enabled (MRT2 or MRT2-Torch).")

        # MIDI conditioning is MRT2/MRT2-Torch only; re-evaluate its enabled
        # state (and the knock-on effect on Num chunks / frames-per-chunk) too.
        self._update_midi_enabled()

        # Starting point is MRT1/MRT2-Torch only; re-evaluate its enabled state too.
        self._update_start_point_enabled()

        # The MRT3 section only applies to MRT3.
        self._update_mrt3_enabled()
        # Negative prompt / token editing: MRT1, MRT2 and MRT3.
        self._update_tok_enabled()
        self._update_dv_enabled()
        self._update_jcsv_enabled()
        # Show only the sections that apply to this version.
        self._layout_sections()

        self.backend = None
        self.model_status_var.set("No model loaded.")

    def _update_zero_out_state(self):
        # If the survey includes any zero-out jobs, global scale is
        # irrelevant to those jobs (the embedding is zeroed before it
        # would apply), so grey it out to make that clear. Re-enabled once
        # "True" is unchecked. Text prompt greying is handled jointly with
        # style-from-audio via _update_prompt_row_enabled(), since either
        # one alone is reason enough to grey it out.
        self.scale_row.set_enabled(not self.zo_true_var.get())
        self._update_prompt_row_enabled()

    def _update_prompt_row_enabled(self):
        # The Text prompt row matters only when style actually comes from
        # typed text: not when the embedding is zeroed out, and not when
        # style-from-audio is overriding it. Both callbacks defer to this
        # single method so they can't fight over the row's state.
        zero_active = self.zo_true_var.get()
        style_audio_active = self.include_style_audio_var.get()
        self.prompt_row.set_enabled(not zero_active and not style_audio_active)

    def _refresh_multiskew_mode(self):
        if self.multiskew_mode_var.get() == "groups":
            self.multiskew_n_row.pack(fill="x", pady=2, after=self.multiskew_mode_row)
        else:
            self.multiskew_n_row.pack_forget()

    def _update_multiskew_enabled(self):
        enabled = self.include_multiskew_var.get()
        state = "normal" if enabled else "disabled"
        self.multiskew_list_entry.configure(state=state)
        self.multiskew_mode_box.configure(state=("readonly" if enabled else "disabled"))
        self.multiskew_n_entry.configure(state=state)

    def _update_interp_enabled(self):
        enabled = self.include_interp_var.get()
        self.prompt_b_row.set_enabled(enabled)
        self.alpha_row.set_enabled(enabled)

    def _update_midi_enabled(self):
        is_mrt2_like = self.version_var.get() in MRT2_LIKE_VERSIONS
        active = self.include_midi_var.get() and is_mrt2_like
        state = "normal" if active else "disabled"
        self.midi_source_box.configure(state=("readonly" if active else "disabled"))
        self.midi_path_entry.configure(state=state)
        self.midi_browse_btn.configure(state=state)
        self.midi_duration_entry.configure(state=state)
        self.midi_start_time_entry.configure(state=state)
        self.midi_onset_window_entry.configure(state=state)
        self.midi_free_check.configure(state=state)

        self._update_chunks_enabled()

    def _update_chunks_enabled(self):
        # Clip length is dictated by the MIDI data / MRT3 input audio (or
        # their Duration) instead of Num chunks / frames-per-chunk when
        # either is active. frames/chunk never applies to MRT1.
        version = self.version_var.get()
        midi_active = self.include_midi_var.get() and version in MRT2_LIKE_VERSIONS
        mrt3_input_active = (version == "MRT3"
                             and getattr(self, "mrt3_include_input_var", None) is not None
                             and self.mrt3_include_input_var.get())
        length_from_input = midi_active or mrt3_input_active
        self.chunks_row.set_enabled(not length_from_input)
        frames_ok = version != "MRT1" and not length_from_input
        self.frames_entry.configure(state=("normal" if frames_ok else "disabled"))

    def _update_mrt3_enabled(self):
        if not hasattr(self, "mrt3_pre_list_entry"):
            return  # called during construction, before the MRT3 section exists
        is_mrt3 = self.version_var.get() == "MRT3"
        st = "normal" if is_mrt3 else "disabled"
        for w in (self.mrt3_bf16_check, self.mrt3_input_check, self.mrt3_mapper_on_check,
                  self.mrt3_mapper_off_check):
            w.configure(state=st)
        for row in (self.mrt3_role_row, self.mrt3_cfg_role_row, self.mrt3_levels_row,
                    self.mrt3_mapper_seed_row, self.mrt3_noise_row):
            row.set_enabled(is_mrt3)
        self.mrt3_pre_skew_check.configure(state=st)
        pre_active = is_mrt3 and self.mrt3_pre_skew_var.get()
        for row in (self.mrt3_pre_dim_row, self.mrt3_pre_mag_row):
            row.set_enabled(pre_active)
        self.mrt3_pre_list_entry.configure(state=("normal" if pre_active else "disabled"))
        input_active = is_mrt3 and self.mrt3_include_input_var.get()
        ist = "normal" if input_active else "disabled"
        self.mrt3_source_box.configure(state=("readonly" if input_active else "disabled"))
        for w in (self.mrt3_input_path_entry, self.mrt3_browse_btn, self.mrt3_input_start_entry,
                  self.mrt3_input_duration_entry,
                  self.mrt3_mix_check, self.mrt3_mix_offset_entry, self.mrt3_sum_check):
            w.configure(state=ist)
        self.mrt3_cfg_audio_row.set_enabled(input_active)
        self._update_chunks_enabled()

    _TOK_HINTS = {
        "MRT1": "MRT1 reads 6 style tokens (levels 1-6), each 0-1023; level 1 is the coarsest.",
        "MRT2": "MRT2 reads 12 style tokens (levels 1-12), each 0-1023; level 1 is the coarsest.",
        "MRT3": ("MRT3 reads 12 style tokens (levels 1-12), each 0-1023; level 1 is the "
                 "coarsest. Only the first Style RVQ levels reach the model, except levels "
                 "you set here, which always do."),
    }
    _NEG_HINTS = {
        "MRT1": ("MRT1 already guides away from a blank (masked) style; a negative style "
                 "takes the blank's place, so its strength is the ordinary Guidance (Neg. "
                 "strength isn't used)."),
        "MRT2": ("Neg. strength s steers away from the negative: each step's scores become "
                 "positive + s x (positive - negative), so 0 = off; try 0.5-3. It runs the "
                 "model twice per step (slower, more GPU memory)."),
        "MRT3": ("Neg. strength s steers away from the negative: each step's scores become "
                 "positive + s x (positive - negative), so 0 = off; try 0.5-3. It runs the "
                 "model twice per step (slower, more GPU memory). A text negative uses the "
                 "same text mapper settings, without pre-mapper skews."),
    }

    # ---------------- collapsible sections ----------------

    # Display order of the sections (top to bottom).
    SECTION_ORDER = ("general", "csv", "style_source", "skew", "multiskew", "mapper", "tokens",
                     "neighbours", "interp", "negative", "diverge", "midi", "mrt3_input", "start")

    DIVERGE_POINTS = 4  # rows in the Divergence points section

    def _update_jcsv_enabled(self):
        st = "normal" if self.jcsv_var.get() else "disabled"
        self.jcsv_entry.configure(state=st)
        self.jcsv_browse.configure(state=st)

    def _browse_jcsv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.jcsv_path_var.set(path)

    def _gather_job_csv(self) -> dict:
        """{path, md5} of the job list CSV, or {} when off."""
        if not self.jcsv_var.get():
            return {}
        path = self.jcsv_path_var.get().strip()
        if not path or not os.path.isfile(path):
            raise ValueError(f"Job list CSV not found: {path!r}")
        with open(path, "rb") as f:
            digest = hashlib.md5(f.read()).hexdigest()
        return dict(path=path, md5=digest)

    def _update_dv_enabled(self):
        on = self.dv_var.get()
        st = "normal" if on else "disabled"
        self.dv_original_check.configure(state=st)
        for _, tentry, seeds in self.dv_rows:
            tentry.configure(state=st)
            seeds.set_enabled(on)
        self._update_dv_hint()

    def _update_dv_hint(self):
        version = self.version_var.get()
        if version == "MRT1":
            chunk = "2 s (each MRT1 chunk has its own seed, drawn from the job's Seed)"
            how = "that chunk's seed is swapped for the replacement seed; later chunks keep theirs"
        else:
            try:
                fpc = int(self.frames_var.get())
                chunk = f"{fpc / 25.0:g} s (Frames per chunk / 25)"
            except (ValueError, tk.TclError):
                chunk = "Frames per chunk / 25 s"
            how = ("the model's sampling random key is replaced by one made from the "
                   "replacement seed, and it carries on from there")
        self.dv_hint_var.set(
            f"At each point (rounded down to the start of its chunk: {chunk}), {how}. "
            "The music up to the first point is the same for every variant: it's generated "
            "once and reused. Several points give every combination of their seeds. Each "
            "point adds _dv<time>r<seed> to the filename. Leave a time blank to skip the row."
            + ("" if version == "MRT1" else
               " A point at 0 s changes the whole clip, much like a different Seed."))

    def _section(self, parent, title: str, key: str, versions=None, expanded: bool = False):
        """A collapsible section: a frame whose header (click to open or close)
        shows the title and a one-line summary of its settings. versions: the
        model versions it applies to (hidden for others; None = all). Returns
        the body frame to build the section's controls in."""
        if not hasattr(self, "_sections"):
            self._sections = {}
        outer = ttk.Frame(parent)
        ttk.Separator(outer, orient="horizontal").pack(fill="x", pady=(0, 2))
        header = ttk.Frame(outer)
        header.pack(fill="x")
        arrow = ttk.Label(header, text="\u25be" if expanded else "\u25b8", width=2,
                          cursor="hand2")
        arrow.pack(side="left")
        title_lbl = ttk.Label(header, text=title, cursor="hand2",
                              font=("TkDefaultFont", 10, "bold"))
        title_lbl.pack(side="left")
        summary = tk.StringVar(value="")
        summary_lbl = ttk.Label(header, textvariable=summary, foreground="gray", cursor="hand2")
        summary_lbl.pack(side="left", padx=(10, 0))
        body = ttk.Frame(outer, padding=(18, 0, 0, 0))
        if expanded:
            body.pack(fill="x", pady=(2, 4))
        self._sections[key] = dict(outer=outer, body=body, arrow=arrow, summary=summary,
                                   versions=versions, expanded=expanded)
        for w in (arrow, title_lbl, summary_lbl, header):
            w.bind("<Button-1>", lambda e, k=key: self._toggle_section(k))
        return body

    def _toggle_section(self, key: str, expanded: Optional[bool] = None):
        sec = self._sections[key]
        sec["expanded"] = (not sec["expanded"]) if expanded is None else expanded
        if sec["expanded"]:
            sec["body"].pack(fill="x", pady=(2, 4))
        else:
            sec["body"].pack_forget()
        sec["arrow"].configure(text="\u25be" if sec["expanded"] else "\u25b8")

    def _layout_sections(self):
        """Pack the sections in SECTION_ORDER, leaving out those that don't
        apply to the selected version."""
        if not hasattr(self, "_sections"):
            return
        version = self.version_var.get()
        for key in self.SECTION_ORDER:
            sec = self._sections.get(key)
            if sec:
                sec["outer"].pack_forget()
        for key in self.SECTION_ORDER:
            sec = self._sections.get(key)
            if sec and (sec["versions"] is None or version in sec["versions"]):
                sec["outer"].pack(fill="x", padx=8, pady=(2, 2))
        if hasattr(self, "mrt3_bf16_check"):
            if version == "MRT3":
                self.mrt3_bf16_check.grid()
            else:
                self.mrt3_bf16_check.grid_remove()

    @staticmethod
    def _base(path: str) -> str:
        return os.path.basename(str(path).rstrip("/\\"))

    @staticmethod
    def _spec_text(spec: dict) -> str:
        """Short description of a SweepRow spec, for section summaries."""
        mode = spec.get("mode")
        if mode == "list":
            items = [x.strip() for x in str(spec.get("list_str", "")).split(",") if x.strip()]
            txt = ", ".join(items[:4]) + (f" (+{len(items) - 4})" if len(items) > 4 else "")
            return f"[{txt}]"
        if mode == "range":
            return f"{spec.get('range_start')} to {spec.get('range_end')} step {spec.get('range_step')}"
        v = str(spec.get("fixed", ""))
        return repr(v) if v == "" else v

    def _section_summaries(self) -> dict:
        S = self._spec_text
        out = {}
        out["general"] = (f"prompt {S(self.prompt_row.spec())}, temp {S(self.temp_row.spec())}, "
                          f"top-k {S(self.topk_row.spec())}, guidance {S(self.guidance_row.spec())}, "
                          f"seed {S(self.seed_row.spec())}")
        if self.include_style_audio_var.get():
            src = ("starting point's own audio" if self.style_audio_tether_var.get()
                   else self._base(self.style_audio_path_var.get()) or "(no path)")
            out["style_source"] = f"on: {self.style_audio_source_type_var.get()}, {src}"
        else:
            out["style_source"] = "off"
        zo = "+".join(x for x, v in (("zero-out", self.zo_true_var.get()),
                                     ("no zero-out", self.zo_false_var.get())) if v)
        out["skew"] = ((f"dimension {S(self.dim_row.spec())}, magnitude {S(self.mag_row.spec())}"
                        if self.include_skew_var.get() else "no skew") + f"; {zo}")
        out["multiskew"] = (f"on: {self.multiskew_list_var.get() or '(empty)'} "
                            f"({self.multiskew_mode_var.get()})"
                            if self.include_multiskew_var.get() else "off")
        mapper = "/".join(x for x, v in (("on", self.mrt3_mapper_on_var.get()),
                                         ("off", self.mrt3_mapper_off_var.get())) if v)
        out["mapper"] = (f"mapper {mapper or 'none'}, seed {S(self.mrt3_mapper_seed_row.spec())}, "
                         f"noise {S(self.mrt3_noise_row.spec())}"
                         + (f"; pre-skew {S(self.mrt3_pre_dim_row.spec())}"
                            f"{S(self.mrt3_pre_mag_row.spec())}"
                            if self.mrt3_pre_skew_var.get() else ""))
        parts = []
        if self.version_var.get() == "MRT3":
            parts.append(f"{S(self.mrt3_levels_row.spec())} levels")
        ts = self.tok_string_row.spec()
        if (ts["fixed"] if ts["mode"] == "fixed" else ts["list_str"]).strip():
            parts.append(f"tokens {S(ts)}")
        if self.tok_levels_var.get():
            swept = [f"L{i + 1} {S(r.spec())}" for i, r in enumerate(self.tok_level_rows)
                     if (r.spec()["mode"] != "fixed" or r.spec()["fixed"].strip() not in ("", "*"))]
            parts.append("levels: " + (", ".join(swept[:4]) + (" ..." if len(swept) > 4 else "")
                                       if swept else "all *"))
        out["tokens"] = "; ".join(parts) or "unchanged"
        out["interp"] = (f"on: B {S(self.prompt_b_row.spec())}, alpha {S(self.alpha_row.spec())}"
                         if self.include_interp_var.get() else "off")
        if self.tok_neg_var.get():
            src = self._aux_source_key(self.tok_neg_source_var.get())
            what = ("unskewed positive" if src == "unskewed"
                    else f"{src} {S(self.tok_neg_prompt_row.spec())}")
            if self.tok_neg_skews_var.get().strip():
                what += f" + skews {self.tok_neg_skews_var.get().strip()}"
            if self.version_var.get() != "MRT1":
                what += f", strength {S(self.tok_neg_scale_row.spec())}"
            out["negative"] = "on: " + what
        else:
            out["negative"] = "off"
        out["neighbours"] = "look up the tokens nearest to a token, at one level"
        if self.jcsv_var.get():
            path = self.jcsv_path_var.get().strip()
            try:
                cols, rows = read_job_csv(path, self.version_var.get())
                info = f"{len(rows)} row{'s' if len(rows) != 1 else ''}: {', '.join(cols)}"
                self.jcsv_status_var.set(info)
            except Exception as e:
                info = "can't read it"
                self.jcsv_status_var.set(str(e))
            out["csv"] = f"on: {self._base(path) or '(no file)'} ({info})"
        else:
            out["csv"] = "off"
            self.jcsv_status_var.set("")
        if self.dv_var.get():
            pts = [f"{tvar.get().strip()}s: {S(seeds.spec())}"
                   for tvar, _, seeds in self.dv_rows if tvar.get().strip()]
            out["diverge"] = ("on: " + "; ".join(pts)) if pts else "on: (no times yet)"
        else:
            out["diverge"] = "off"
        out["midi"] = (f"on: {self._base(self.midi_path_var.get()) or '(no path)'}"
                       if self.include_midi_var.get() else "off")
        out["mrt3_input"] = ((f"on: {self._base(self.mrt3_input_path_var.get()) or '(no path)'}"
                              f", role {S(self.mrt3_role_row.spec())}")
                             if self.mrt3_include_input_var.get()
                             else f"off (plain generation); role {S(self.mrt3_role_row.spec())}")
        out["start"] = (f"on: {self._base(self.start_path_var.get()) or '(no path)'}"
                        if self.include_start_point_var.get() else "off")
        return out

    def _refresh_summaries(self):
        """Update section summaries and the live job count (every 0.8 s; the
        job list is only rebuilt when the settings have changed)."""
        try:
            self._update_dv_hint()  # it names the chunk length, which can change
            for key, text in self._section_summaries().items():
                sec = self._sections.get(key)
                if sec:
                    sec["summary"].set(text if len(text) <= 110 else text[:107] + "...")
        except Exception:
            pass
        try:
            cfg = self._gather_config()
            key = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
            if key != getattr(self, "_last_count_key", None):
                self._last_count_key = key
                n = len(build_job_list(cfg))
                self.job_count_var.set(f"{n:,} job{'s' if n != 1 else ''}")
        except Exception as e:
            self._last_count_key = None
            msg = str(e).splitlines()[0] if str(e) else type(e).__name__
            self.job_count_var.set("Not runnable: " + (msg if len(msg) <= 70 else msg[:67] + "..."))
        self.after(800, self._refresh_summaries)

    def _aux_source_rows(self, parent, source_label: str, skews_label: str):
        """Source selector and own-skews entry for the negative or donor style."""
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=source_label, width=14, anchor="w").pack(side="left")
        var = tk.StringVar(value=AUX_STYLE_SOURCE_LABELS["text"])
        box = ttk.Combobox(row, textvariable=var, state="readonly", width=18,
                           values=[AUX_STYLE_SOURCE_LABELS[k] for k in AUX_STYLE_SOURCES])
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda e: self._update_tok_enabled())
        ttk.Label(row, text=skews_label).pack(side="left", padx=(12, 4))
        skews_var = tk.StringVar(value="")
        entry = ttk.Entry(row, textvariable=skews_var, width=22)
        entry.pack(side="left")
        ttk.Label(row, text="optional, e.g. '256+20, 573-12'",
                  foreground="gray").pack(side="left", padx=4)
        return var, box, skews_var, entry

    @staticmethod
    def _aux_source_key(label: str) -> str:
        return {v: k for k, v in AUX_STYLE_SOURCE_LABELS.items()}.get(label, "text")

    def _update_tok_enabled(self):
        if not hasattr(self, "tok_neg_hint_var"):
            return  # called during construction, before these sections exist
        version = self.version_var.get()
        ok = version in STYLE_TOKEN_LEVELS
        neg = ok and self.tok_neg_var.get()
        self.tok_neg_check.configure(state=("normal" if ok else "disabled"))
        self.tok_neg_source_box.configure(state=("readonly" if neg else "disabled"))
        self.tok_neg_skews_entry.configure(state=("normal" if neg else "disabled"))
        self.tok_neg_prompt_row.set_enabled(
            neg and self._aux_source_key(self.tok_neg_source_var.get()) != "unskewed")
        self.tok_neg_scale_row.set_enabled(neg and version != "MRT1")
        self.tok_neg_scale_hint_var.set("MRT1: uses Guidance" if version == "MRT1" else
                                        "0 = off; try 0.5-3")
        self.tok_string_row.set_enabled(ok)
        self.tok_levels_check.configure(state=("normal" if ok else "disabled"))
        self.mrt3_levels_row.set_enabled(version == "MRT3")
        if version == "MRT3":
            self.mrt3_levels_row.pack(fill="x", pady=2, before=self.tok_string_row)
        else:
            self.mrt3_levels_row.pack_forget()
        lv_on = ok and self.tok_levels_var.get()
        self.tok_levels_mode_box.configure(state=("readonly" if lv_on else "disabled"))
        self.tok_levels_unchanged_check.configure(state=("normal" if lv_on else "disabled"))
        if lv_on:
            self.tok_levels_frame.pack(fill="x", after=self.tok_levels_anchor)
        else:
            self.tok_levels_frame.pack_forget()
        n_lv = STYLE_TOKEN_LEVELS.get(version, 12)
        for row in self.tok_level_rows:
            row.pack_forget()
        for i, row in enumerate(self.tok_level_rows):
            row.set_enabled(lv_on and i < n_lv)
            if i < n_lv:
                row.pack(fill="x", pady=1, before=self.tok_levels_help)
        self.tok_hint_var.set(
            self._TOK_HINTS.get(version, "")
            + (" Style tokens sets every level at once: values 0-1023, M masks, * keeps the "
               "prompt's own value, nK takes its K-th nearest token; a shorter string leaves "
               "the rest as *. Tokens Only (CSV), "
               "below, lists the tokens of every job in a survey without generating audio. "
               "The log shows each job's tokens."))
        self.tok_neg_hint_var.set(
            self._NEG_HINTS.get(version, "")
            + " Sources: a text prompt; a token string (like Style tokens, where * takes the "
              "job's own token); an audio or CSV file (audio: its first 10 s; list mode sweeps "
              "several paths); or the unskewed positive, i.e. the job's own prompt without "
              "its skews (and MRT3 pre-mapper skews), so the negative pushes further along "
              "the skew direction. Neg. skews are added to whichever source is chosen.")

    def _gather_style_tokens(self) -> dict:
        """The style-token and negative-style settings, or {} when none is in
        use (so the survey's fingerprint is unchanged)."""
        if self.version_var.get() not in STYLE_TOKEN_LEVELS:
            return {}
        ts_spec = self.tok_string_row.spec()
        ts_text = ts_spec["fixed"] if ts_spec["mode"] == "fixed" else ts_spec["list_str"]
        ts_used = bool(ts_text.strip()) and ts_text.strip().lower() != "none"
        n_lv = STYLE_TOKEN_LEVELS[self.version_var.get()]
        level_specs = [r.spec() for r in self.tok_level_rows[:n_lv]]
        lv_used = self.tok_levels_var.get() and any(
            v is not None for sp in level_specs for v in level_sweep_values(sp))
        if not (self.tok_neg_var.get() or ts_used or lv_used):
            return {}
        d = dict(include_neg=self.tok_neg_var.get(), include_edit=False, include_donor=False)
        if ts_used:
            d["token_string_spec"] = ts_spec
        if lv_used:
            d["level_specs"] = level_specs
            d["level_mode"] = ("one_at_a_time" if self.tok_levels_mode_var.get()
                               .startswith("one") else "combinations")
            if not self.tok_levels_unchanged_var.get():
                # Stored only when off, so surveys saved before this existed resume.
                d["level_include_unchanged"] = False
        if d["include_neg"]:
            d["neg_source"] = self._aux_source_key(self.tok_neg_source_var.get())
            d["neg_skews_str"] = self.tok_neg_skews_var.get()
            d["neg_prompt_spec"] = self.tok_neg_prompt_row.spec()
            if self.version_var.get() != "MRT1":
                d["neg_scale_spec"] = self.tok_neg_scale_row.spec()
        return d

    def _browse_mrt3_input_path(self):
        if self.mrt3_source_mode_var.get() == "single":
            path = filedialog.askopenfilename(
                filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.m4a"),
                           ("All files", "*.*")])
        else:
            path = filedialog.askdirectory()
        if path:
            self.mrt3_input_path_var.set(path)

    def _browse_midi_path(self):
        if self.midi_source_mode_var.get() == "single":
            path = filedialog.askopenfilename(
                filetypes=[("MIDI files", "*.mid *.midi"), ("All files", "*.*")])
        else:
            path = filedialog.askdirectory()
        if path:
            self.midi_path_var.set(path)

    def _update_start_point_enabled(self):
        is_mrt1 = self.version_var.get() == "MRT1"
        is_mrt2_torch = self.version_var.get() == "MRT2-Torch"
        active = self.include_start_point_var.get() and (is_mrt1 or is_mrt2_torch)
        state = "normal" if active else "disabled"
        self.start_source_box.configure(state=("readonly" if active else "disabled"))
        self.start_path_entry.configure(state=state)
        self.start_browse_btn.configure(state=state)
        self.start_mode_box.configure(state=("readonly" if active else "disabled"))
        at_custom_time = active and self.start_mode_var.get() == START_POINT_MODE_LABELS["attime"]
        self.start_time_entry.configure(state=("normal" if at_custom_time else "disabled"))
        # Duration is only meaningful for MRT2-Torch's prefill — MRT1's
        # window length is fixed by context_length_frames.
        duration_active = active and is_mrt2_torch
        self.start_point_duration_entry.configure(state=("normal" if duration_active else "disabled"))
        self.start_composite_check.configure(state=state)
        # Tethering's "requires starting point" constraint can change here too.
        self._update_style_audio_enabled()

    def _browse_start_point_path(self):
        if self.start_source_mode_var.get() == "single":
            path = filedialog.askopenfilename(
                filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.m4a"),
                           ("All files", "*.*")])
        else:
            path = filedialog.askdirectory()
        if path:
            self.start_path_var.set(path)

    def _update_style_audio_enabled(self):
        is_mrt1 = self.version_var.get() == "MRT1"
        is_mrt2_torch = self.version_var.get() == "MRT2-Torch"
        is_csv = self.style_audio_source_type_var.get() == "CSV embedding"
        # The checkbox and type dropdown are always available: style from
        # audio (or CSV) now works on any version — confirmed via
        # standalone probes for MRT2's embed_style() and MRT2-Torch's audio
        # tower before being wired in here; see project notes.
        active = self.include_style_audio_var.get()
        self.style_audio_type_box.configure(state=("readonly" if active else "disabled"))

        # Tethering reuses the starting point's time window, so — unlike
        # the general audio-source case above — it still needs a version
        # that actually has a starting point to reuse (MRT1 or
        # MRT2-Torch, not JAX MRT2); and it only ever applies to an audio
        # source, never CSV.
        tether_available = active and (is_mrt1 or is_mrt2_torch) and not is_csv
        self.style_audio_tether_check.configure(state=("normal" if tether_available else "disabled"))
        tethered = tether_available and self.style_audio_tether_var.get()

        # Both CSV and audio-file sources now work on any version.
        own_settings_active = active and not tethered
        own_state = "normal" if own_settings_active else "disabled"
        self.style_audio_source_box.configure(
            state=("readonly" if own_settings_active else "disabled"))
        self.style_audio_path_entry.configure(state=own_state)
        self.style_audio_browse_btn.configure(state=own_state)

        # Mode/custom-time/duration only apply to an audio source — a raw
        # CSV embedding has no time window to speak of.
        audio_settings_active = own_settings_active and not is_csv
        self.style_audio_mode_box.configure(
            state=("readonly" if audio_settings_active else "disabled"))
        at_custom_time = (
            audio_settings_active
            and self.style_audio_mode_var.get() == START_POINT_MODE_LABELS["attime"]
        )
        self.style_audio_time_entry.configure(state=("normal" if at_custom_time else "disabled"))
        self.style_audio_duration_entry.configure(
            state=("normal" if audio_settings_active else "disabled"))

        self._update_prompt_row_enabled()

    def _browse_style_audio_path(self):
        is_csv = self.style_audio_source_type_var.get() == "CSV embedding"
        if self.style_audio_source_mode_var.get() == "single":
            if is_csv:
                path = filedialog.askopenfilename(
                    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
            else:
                path = filedialog.askopenfilename(
                    filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.m4a"),
                               ("All files", "*.*")])
        else:
            path = filedialog.askdirectory()
        if path:
            self.style_audio_path_var.set(path)

    def _browse_output_dir(self):
        d = filedialog.askdirectory()
        if d:
            self.output_dir_var.set(d)

    def _log(self, msg: str):
        self.log_queue.put(msg)

    def _drain_log_queue(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self.log_text.configure(state="normal")
                self.log_text.insert("end", msg + "\n")
                self.log_text.see("end")
                self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(150, self._drain_log_queue)

    @staticmethod
    def _fmt_duration(sec: float) -> str:
        sec = int(round(sec))
        if sec < 60:
            return f"{sec} s"
        m, s_ = divmod(sec, 60)
        if m < 60:
            return f"{m} min {s_:02d} s"
        h, m = divmod(m, 60)
        return f"{h} h {m:02d} min"

    def _update_progress(self):
        """Survey progress bar and text, from the runner's counts (every 0.5 s)."""
        try:
            kind = getattr(self, "_progress_kind", None)
            if kind == "tokens":
                p = getattr(self, "_tok_progress", None)
            else:
                r = self.runner
                p = r.progress if r is not None else None
            if p and p["total"]:
                done, total = p["finished"], p["total"]
                self.progress_bar.configure(maximum=total, value=done)
                text = (("Tokens only: " if kind == "tokens" else "")
                        + f"{done:,} / {total:,} jobs ({100.0 * done / total:.0f}%)")
                if p["skipped"]:
                    text += f", {p['skipped']:,} skipped"
                if p.get("failed"):
                    text += f", {p['failed']:,} failed"
                if p["running"] and done < total:
                    if p["generated"]:
                        left = p["gen_seconds"] / p["generated"] * (total - done)
                        text += f", about {self._fmt_duration(left)} left"
                    else:
                        text += ", estimating time left..."
                elif not p["running"]:
                    text += " (finished)" if done >= total else " (stopped)"
                self.progress_var.set(text)
        except Exception:
            pass
        self.after(500, self._update_progress)

    def _on_load_model(self):
        version = self.version_var.get()
        variant = self.variant_var.get()
        deterministic = self.deterministic_var.get()
        bf16 = self.mrt3_bf16_var.get()
        self.load_btn.configure(state="disabled")
        self.model_status_var.set(f"Loading {version} ({variant})... this can take a while.")

        def worker():
            try:
                backend = BACKENDS[version](log=self._log)
                if version == "MRT3":
                    backend.bf16 = bf16
                backend.load(variant, deterministic)
                self.backend = backend
                self.model_status_var.set(f"{version} ({variant}) loaded and ready.")
            except Exception:
                self._log(traceback.format_exc())
                self.model_status_var.set("Model load FAILED — see log.")
                messagebox.showerror("Model load failed",
                                      "See the log pane for the full traceback.")
            finally:
                self.load_btn.configure(state="normal")

        threading.Thread(target=worker, daemon=True).start()

    def _gather_config(self) -> SurveyConfig:
        zero_out_values = []
        if self.zo_true_var.get():
            zero_out_values.append(1)
        if self.zo_false_var.get():
            zero_out_values.append(0)
        if not zero_out_values:
            raise ValueError("Select at least one Zero-out option (True and/or False).")

        extra = dict(frames_per_chunk=self.frames_var.get())

        multi_skew_n = None
        if self.include_multiskew_var.get() and self.multiskew_mode_var.get() == "groups":
            n_str = self.multiskew_n_var.get().strip()
            if not n_str:
                raise ValueError("Group size (n) is required when using 'Groups of n' mode.")
            try:
                multi_skew_n = int(n_str)
            except ValueError:
                raise ValueError(f"Group size (n) must be an integer, got {n_str!r}.")

        mrt3 = {}
        if self.version_var.get() == "MRT3":
            mapper_values = []
            if self.mrt3_mapper_on_var.get():
                mapper_values.append(True)
            if self.mrt3_mapper_off_var.get():
                mapper_values.append(False)
            if not mapper_values:
                raise ValueError("Select at least one Text mapper option (On and/or Off).")
            mrt3 = dict(
                include_input=self.mrt3_include_input_var.get(),
                input_source_mode=self.mrt3_source_mode_var.get(),
                input_path=self.mrt3_input_path_var.get(),
                input_start=self.mrt3_input_start_var.get(),
                input_duration=self.mrt3_input_duration_var.get(),
                write_mix=self.mrt3_write_mix_var.get(),
                mix_extra_offset=self.mrt3_mix_offset_var.get(),
                role_spec=self.mrt3_role_row.spec(),
                cfg_audio_spec=self.mrt3_cfg_audio_row.spec(),
                cfg_role_spec=self.mrt3_cfg_role_row.spec(),
                style_rvq_levels_spec=self.mrt3_levels_row.spec(),
                mapper_values=mapper_values,
                mapper_seed_spec=self.mrt3_mapper_seed_row.spec(),
                noise_scale_spec=self.mrt3_noise_row.spec(),
                include_pre_skew=self.mrt3_pre_skew_var.get(),
                pre_dimension_spec=self.mrt3_pre_dim_row.spec(),
                pre_magnitude_spec=self.mrt3_pre_mag_row.spec(),
                pre_skew_list_str=self.mrt3_pre_list_var.get(),
            )

        return SurveyConfig(
            version=self.version_var.get(),
            variant=self.variant_var.get(),
            deterministic=self.deterministic_var.get(),
            output_dir=self.output_dir_var.get(),
            include_skew=self.include_skew_var.get(),
            dimension_spec=self.dim_row.spec(),
            magnitude_spec=self.mag_row.spec(),
            prompt_spec=self.prompt_row.spec(),
            temperature_spec=self.temp_row.spec(),
            topk_spec=self.topk_row.spec(),
            guidance_spec=self.guidance_row.spec(),
            seed_spec=self.seed_row.spec(),
            num_chunks_spec=self.chunks_row.spec(),
            crossfade_spec=self.crossfade_row.spec(),
            cfg_notes_spec=self.cfg_notes_row.spec(),
            cfg_drums_spec=self.cfg_drums_row.spec(),
            global_scale_spec=self.scale_row.spec(),
            zero_out_values=zero_out_values,
            include_multi_skew=self.include_multiskew_var.get(),
            multi_skew_list_str=self.multiskew_list_var.get(),
            multi_skew_mode=self.multiskew_mode_var.get(),
            multi_skew_n=multi_skew_n,
            include_interp=self.include_interp_var.get(),
            prompt_b_spec=self.prompt_b_row.spec(),
            alpha_spec=self.alpha_row.spec(),
            skip_existing=self.skip_existing_var.get(),
            # Hidden sections (not available on this version) are left out.
            include_midi=(self.include_midi_var.get()
                          and self.version_var.get() in MRT2_LIKE_VERSIONS),
            midi_source_mode=self.midi_source_mode_var.get(),
            midi_path=self.midi_path_var.get(),
            midi_duration=self.midi_duration_var.get(),
            midi_start_time=self.midi_start_time_var.get(),
            midi_onset_window=self.midi_onset_window_var.get(),
            midi_use_free_token=self.midi_use_free_token_var.get(),
            include_start_point=(self.include_start_point_var.get()
                                 and self.version_var.get() in ("MRT1", "MRT2-Torch")),
            start_point_source_mode=self.start_source_mode_var.get(),
            start_point_path=self.start_path_var.get(),
            start_point_mode=START_POINT_MODE_VALUES[self.start_mode_var.get()],
            start_point_time=self.start_time_var.get(),
            start_point_duration=self.start_point_duration_var.get(),
            include_style_audio=self.include_style_audio_var.get(),
            style_audio_tether=self.style_audio_tether_var.get(),
            style_audio_source_type=(
                "csv" if self.style_audio_source_type_var.get() == "CSV embedding" else "audio"
            ),
            style_audio_source_mode=self.style_audio_source_mode_var.get(),
            style_audio_path=self.style_audio_path_var.get(),
            style_audio_mode=START_POINT_MODE_VALUES[self.style_audio_mode_var.get()],
            style_audio_time=self.style_audio_time_var.get(),
            style_audio_duration=self.style_audio_duration_var.get(),
            extra=extra,
            mrt3=mrt3,
            style_tokens=self._gather_style_tokens(),
            divergence=self._gather_divergence(),
            job_csv=self._gather_job_csv(),
        )

    def _gather_divergence(self) -> dict:
        """The divergence-point settings, or {} when off (so the survey's
        fingerprint is unchanged)."""
        if not self.dv_var.get() or self.version_var.get() not in ("MRT1", "MRT2", "MRT3"):
            return {}
        return dict(points=[dict(time=tvar.get().strip(), seed_spec=seeds.spec())
                            for tvar, _, seeds in self.dv_rows if tvar.get().strip()],
                    include_original=bool(self.dv_original_var.get()))

    def _on_preview(self):
        try:
            cfg = self._gather_config()
            jobs = build_job_list(cfg)
            messagebox.showinfo("Survey preview", f"This survey would run {len(jobs)} job(s).")
        except Exception as e:
            messagebox.showerror("Invalid configuration", str(e))

    def _on_run(self):
        if self.backend is None:
            messagebox.showerror("No model loaded", "Click 'Load Model' first.")
            return
        try:
            cfg = self._gather_config()
            jobs = build_job_list(cfg)
        except Exception as e:
            messagebox.showerror("Invalid configuration", str(e))
            return

        resume = False
        existing_state = load_state(cfg.output_dir)
        if existing_state is not None:
            fp = config_fingerprint(cfg)
            if existing_state.get("fingerprint") == fp:
                prior_jobs = existing_state.get("jobs", [])
                done_count = sum(1 for j in prior_jobs if j.get("status") == "done")
                if done_count > 0 and messagebox.askyesno(
                    "Resume survey?",
                    f"Found saved progress for this exact survey "
                    f"({done_count}/{len(prior_jobs)} jobs already done). Resume it?",
                ):
                    resume = True
            else:
                if not messagebox.askyesno(
                    "Existing progress found",
                    "This output folder has saved progress from a different survey "
                    "configuration. Starting a new survey here will overwrite it. Continue?",
                ):
                    return

        if not resume and len(jobs) > 200:
            if not messagebox.askyesno(
                "Large survey",
                f"This survey has {len(jobs)} jobs, which may take a very long time. Continue?",
            ):
                return

        if hasattr(self.backend, "write_sum_mix"):
            self.backend.write_sum_mix = (cfg.version == "MRT3" and self.mrt3_write_sum_var.get())
        self.backend.write_composite = bool(self.start_composite_var.get())
        self.runner = SurveyRunner(self.backend, cfg, log=self._log)
        self._progress_kind = "survey"
        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        def worker():
            try:
                self.runner.run(jobs, resume=resume)
            finally:
                self.run_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")

        self.run_thread = threading.Thread(target=worker, daemon=True)
        self.run_thread.start()

    def _on_stop(self):
        if getattr(self, "tokens_stop", None) is not None:
            self.tokens_stop.set()
        if self.runner:
            self.runner.stop_flag.set()
            self._log("Stop requested — will halt after the current job finishes.")

    def _on_tokens_only(self):
        """Run the current survey through the style model alone and write
        each job's style tokens to a CSV — no audio, no generator."""
        try:
            cfg = self._gather_config()
            jobs = build_job_list(cfg)
            if cfg.version not in STYLE_TOKEN_LEVELS:
                raise ValueError("Tokens-only surveys work on MRT1, MRT2 and MRT3.")
        except Exception as e:
            messagebox.showerror("Invalid configuration", str(e))
            return
        self.tokens_btn.configure(state="disabled")
        self.tokens_stop = threading.Event()
        changes_only = bool(self.tok_changes_var.get())
        # Shown by the progress bar while it runs (see _update_progress()).
        self._tok_progress = dict(finished=0, total=len(jobs), skipped=0, failed=0, generated=0,
                                  gen_seconds=0.0, running=True)
        self._progress_kind = "tokens"
        backend = self.backend

        def worker():
            try:
                sm = load_style_only_model(cfg.version, backend, log=self._log)
                self._log(f"[Tokens] Working out style tokens for {len(jobs)} jobs...")
                export_tokens_csv(cfg, jobs, sm, log=self._log, stop_flag=self.tokens_stop,
                                  progress=self._tok_progress, changes_only=changes_only)
            except Exception:
                self._log(f"[Tokens] ERROR:\n{traceback.format_exc()}")
            finally:
                self._tok_progress["running"] = False
                self.tokens_btn.configure(state="normal")

        threading.Thread(target=worker, daemon=True).start()

    def _on_neighbours(self):
        """Look up a token's nearest tokens, and its distance to others, at one
        level (in a thread: the style model may need loading first)."""
        version = self.version_var.get()
        try:
            if version not in STYLE_TOKEN_LEVELS:
                raise ValueError("Token neighbours work on MRT1, MRT2 and MRT3.")
            n_lv = STYLE_TOKEN_LEVELS[version]
            level = int(self.nb_level_var.get())
            if not 1 <= level <= n_lv:
                raise ValueError(f"{version} has levels 1-{n_lv}.")
            token = int(self.nb_token_var.get())
            others = [int(x) for x in self.nb_other_var.get().replace(";", ",").split(",")
                      if x.strip()]
            count = int(self.nb_count_var.get() or 0)
            for t in [token] + others:
                if not 0 <= t < STYLE_TOKEN_CODEBOOK:
                    raise ValueError(f"Tokens are 0-{STYLE_TOKEN_CODEBOOK - 1}, got {t}.")
        except ValueError as e:
            messagebox.showerror("Token neighbours", str(e))
            return
        backend = self.backend
        self.nb_btn.configure(state="disabled")

        def worker():
            try:
                sm = load_style_only_model(version, backend, log=self._log)
                nb = TokenNeighbours(style_codebooks(version, sm._style_model))
                if count > 0:
                    near = nb.nearest(level, token, count)
                    self._log(f"[Neighbours] {version} level {level}, token {token}: nearest "
                              + ", ".join(f"{t} ({d:.3f})" for t, d in near))
                for o in others:
                    c = nb.compare(level, token, o)
                    self._log(
                        f"[Neighbours] {version} level {level}: {token} vs {o}: distance "
                        f"{c['distance']:.3f} (from {token}, the nearest token is "
                        f"{c['nearest_distance']:.3f} away and the median "
                        f"{c['typical']:.3f}); {c['rank_of_b']} tokens are nearer to {token} "
                        f"than {o} is, and {c['rank_of_a']} are nearer to {o} than {token} "
                        f"is (of 1023); cosine similarity {c['cosine']:.3f}.")
            except Exception:
                self._log(f"[Neighbours] ERROR:\n{traceback.format_exc()}")
            finally:
                self.nb_btn.configure(state="normal")

        threading.Thread(target=worker, daemon=True).start()

    def _on_export_csv(self):
        output_dir = self.output_dir_var.get()
        state = load_state(output_dir)
        if state is None or not state.get("jobs"):
            messagebox.showerror("No survey data",
                                  "No saved progress found in that output directory yet. "
                                  "Run a survey (or at least Preview + Run once) first.")
            return
        path = export_manifest_csv(output_dir, state["jobs"])
        self._log(f"Exported manifest to {path}")
        messagebox.showinfo("Exported", f"Manifest exported to:\n{path}")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
