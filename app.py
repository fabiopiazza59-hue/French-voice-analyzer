# app_gradio_eval_vocale_expliquee.py
# Installation:
# pip install gradio torch torchaudio librosa soundfile pandas numpy torchmetrics requests speechmos

import os
import io
import csv
import json
import tempfile
import subprocess
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import gradio as gr

import torch
from torchmetrics.audio.nisqa import NonIntrusiveSpeechQualityAssessment

# ---------------------------
# Audio utils
# ---------------------------

def to_path(obj):
    if hasattr(obj, "name"):
        return obj.name
    if isinstance(obj, str):
        return obj
    raise ValueError("Type de fichier non supporté")

def load_mono_16k(path: str) -> Tuple[np.ndarray, int]:
    audio, sr = librosa.load(path, sr=16000, mono=True)
    return audio.astype(np.float32), 16000

def trim_silence(audio: np.ndarray, top_db: float = 40.0) -> np.ndarray:
    if audio.size == 0:
        return audio
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed if trimmed.size > 100 else audio

def save_wav16k(path: str, audio: np.ndarray):
    sf.write(path, audio, 16000, subtype="PCM_16")

# ---------------------------
# NISQA (non-intrusif)
# ---------------------------

_nisqa_metric = None
def compute_nisqa(audio: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    global _nisqa_metric
    if _nisqa_metric is None:
        _nisqa_metric = NonIntrusiveSpeechQualityAssessment(fs=16000)
    wav = torch.tensor(audio, dtype=torch.float32)
    values = _nisqa_metric(wav).detach().cpu().numpy().tolist()  # [overall, noisiness, discontinuity, coloration, loudness]
    return {
        "nisqa_overall": float(values[0]),
        "nisqa_noisiness": float(values[1]),
        "nisqa_discontinuity": float(values[2]),
        "nisqa_coloration": float(values[3]),
        "nisqa_loudness": float(values[4]),
    }

# ---------------------------
# DNSMOS (non-intrusif)
# ---------------------------

try:
    from speechmos import dnsmos
    HAS_DNSMOS = True
except Exception:
    HAS_DNSMOS = False

def compute_dnsmos(audio: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    if not HAS_DNSMOS:
        return {"dnsmos_error": "speechmos non installé"}
    res = dnsmos.run(audio, sr=sr)
    out = {}
    for k in ["ovrl_mos", "sig_mos", "bak_mos", "p808_mos"]:
        if k in res:
            out[f"dnsmos_{k}"] = float(res[k])
    return out

# ---------------------------
# ViSQOL (intrusif, CLI)
# ---------------------------

def run_visqol_cli(
    ref_wav: str,
    deg_wav: str,
    visqol_bin: str,
    speech_model_path: Optional[str] = None
) -> Dict[str, float]:
    cmd = [visqol_bin, "--reference_file", ref_wav, "--degraded_file", deg_wav, "--use_speech_mode"]
    if speech_model_path:
        cmd += ["--similarity_to_quality_model", speech_model_path]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, text=True)
        out = proc.stdout
        mos = None
        for line in out.splitlines():
            low = line.lower()
            if "mos-lqo" in low or "moslqo" in low:
                # extraire le dernier flottant dans la ligne
                import re
                nums = re.findall(r"[-+]?\d*\.\d+|\d+", line)
                if nums:
                    mos = float(nums[-1])
        return {"visqol_moslqo": float(mos)} if mos is not None else {"visqol_error": "MOS-LQO introuvable"}
    except subprocess.CalledProcessError as e:
        return {"visqol_error": f"Erreur ViSQOL: {e.stdout[:500]}"}
    except FileNotFoundError:
        return {"visqol_error": "Binaire ViSQOL introuvable"}

def match_references(samples: List[str], refs: List[str]) -> Dict[str, Optional[str]]:
    ref_by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in refs}
    mapping = {}
    for s in samples:
        stem = os.path.splitext(os.path.basename(s))[0]
        mapping[s] = ref_by_stem.get(stem)
    return mapping

# ---------------------------
# Styling helpers
# ---------------------------

def styled_html_table(df: pd.DataFrame) -> str:
    # Créer une copie pour éviter SettingWithCopy
    df2 = df.copy()
    # Définir une palette sur quelques colonnes clés si présentes
    cols_for_gradient = [c for c in ["nisqa_overall", "dnsmos_ovrl_mos", "visqol_moslqo"] if c in df2.columns]
    styler = df2.style
    if cols_for_gradient:
        styler = styler.background_gradient(subset=cols_for_gradient, cmap="RdYlGn")
    styler = styler.set_table_attributes('class="dataframe table table-striped"').set_caption("Scores par fichier")
    return styler.to_html()

LEGEND_MD = """
#### Légende (comment lire les scores)
- NISQA overall estime la qualité perçue de la parole sans référence, et les quatre dimensions aident au diagnostic : plus haut est meilleur pour overall et plus bas est préférable pour noisiness/discontinuity/coloration/loudness anormale [web:61].  
- DNSMOS ovrl_mos est un score global, sig_mos cible la qualité du signal de parole, bak_mos celle du bruit de fond, p808_mos agrège et s’aligne sur des tests subjectifs P.808, le tout en non‑intrusif [web:68][web:87].  
- ViSQOL MOS‑LQO est une mesure intrusive en mode ‘speech’ quand on dispose d’un signal de référence propre qui correspond au dégradé évalué [web:12][web:86].  
"""

FORMULAS_MD = """
#### Formules et conventions
- Échelle MOS : \(1 \le \\text{MOS} \le 5\), plus haut ≙ meilleure qualité perçue, et les métriques ci‑dessous renvoient des scores de type MOS [web:61][web:68].  
- NISQA renvoie un vecteur \((5,)\) dans l’ordre : \([\\text{overall},\\,\\text{noisiness},\\,\\text{discontinuity},\\,\\text{coloration},\\,\\text{loudness}]\) pour chaque échantillon [web:61].  
- DNSMOS entrée/sortie : audio mono à \(f_s=16\\,000\\,\\text{Hz}\) en entrée, sortie \(\{\\text{ovrl\\_mos},\\text{sig\\_mos},\\text{bak\\_mos},\\text{p808\\_mos}\}\) par fichier [web:68].  
"""

# ---------------------------
# Gradio app
# ---------------------------

def evaluate(
    sample_files: List[object],
    reference_files: Optional[List[object]],
    run_nisqa: bool,
    run_dnsmos_flag: bool,
    run_visqol_flag: bool,
    visqol_bin_path: str,
    visqol_model_path: str,
    trim_db: float
):
    if not sample_files:
        empty = pd.DataFrame()
        return empty, "<p>Aucun fichier.</p>", None, "Aucun fichier fourni."
    sample_paths = [to_path(f) for f in sample_files]
    ref_paths = [to_path(f) for f in (reference_files or [])]
    workdir = tempfile.mkdtemp(prefix="vqa_")
    csv_path = os.path.join(workdir, "scores.csv")

    ref_map = match_references(sample_paths, ref_paths) if ref_paths else {p: None for p in sample_paths}
    rows = []

    for spath in sample_paths:
        try:
            audio, _ = load_mono_16k(spath)
            audio = trim_silence(audio, top_db=float(trim_db))
            row = {"file": os.path.basename(spath), "duration_s": round(len(audio)/16000.0, 3)}

            if run_nisqa:
                row.update(compute_nisqa(audio, 16000))

            if run_dnsmos_flag:
                row.update(compute_dnsmos(audio, 16000))

            if run_visqol_flag:
                ref_p = ref_map.get(spath)
                if ref_p:
                    ref_audio, _ = load_mono_16k(ref_p)
                    ref_audio = trim_silence(ref_audio, top_db=float(trim_db))
                    ref_wav = os.path.join(workdir, f"{os.path.splitext(os.path.basename(ref_p))[0]}_ref.wav")
                    deg_wav = os.path.join(workdir, f"{os.path.splitext(os.path.basename(spath))[0]}_deg.wav")
                    save_wav16k(ref_wav, ref_audio)
                    save_wav16k(deg_wav, audio)
                    if visqol_bin_path.strip():
                        vres = run_visqol_cli(ref_wav, deg_wav, visqol_bin_path.strip(), visqol_model_path.strip() or None)
                        row.update(vres)
                    else:
                        row["visqol_error"] = "Chemin du binaire ViSQOL manquant"
                else:
                    row["visqol_error"] = "Aucune référence correspondante"

            rows.append(row)
        except Exception as e:
            import traceback
            error_msg = f"{str(e)}\n{traceback.format_exc()}"
            rows.append({"file": os.path.basename(spath), "error": error_msg})

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, quoting=csv.QUOTE_NONNUMERIC)
    html_table = styled_html_table(df)
    return df, html_table, csv_path, f"OK : {len(rows)} fichier(s) évalué(s)."

with gr.Blocks(title="Évaluation de voix (FR) – interprétable") as demo:
    gr.Markdown("Interface pour évaluer la qualité de la voix française dans des MP3 avec NISQA, DNSMOS et ViSQOL (optionnel), incluant légende et formules d’interprétation.", elem_id="title")

    with gr.Tab("Évaluer"):
        with gr.Row():
            samples = gr.Files(label="MP3 à évaluer (un ou plusieurs)", file_types=["audio"])
        with gr.Accordion("Options avancées / Références (ViSQOL)", open=False):
            refs = gr.Files(label="Fichiers de référence (même nom de base que les samples)", file_types=["audio"])
            visqol_bin = gr.Textbox(label="Chemin du binaire ViSQOL (optionnel)", placeholder="/chemin/vers/visqol")
            visqol_model = gr.Textbox(label="Chemin du modèle ViSQOL (optionnel)", placeholder="/chemin/vers/model.txt")
        with gr.Row():
            run_nisqa = gr.Checkbox(value=True, label="Activer NISQA (non‑intrusif)")
            run_dnsmos = gr.Checkbox(value=True, label="Activer DNSMOS P.808 (non‑intrusif)")
            run_visqol = gr.Checkbox(value=False, label="Activer ViSQOL (intrusif)")
            trim_db = gr.Slider(10, 60, value=40, step=1, label="Trim des silences (top_db)")
        run_btn = gr.Button("Lancer l’évaluation")

        out_df = gr.Dataframe(label="Résultats par fichier")
        out_html = gr.HTML(label="Tableau stylisé (couleurs d’aide à l’interprétation)")
        out_csv = gr.File(label="Télécharger le CSV")
        out_msg = gr.Markdown()

        run_btn.click(
            fn=evaluate,
            inputs=[samples, refs, run_nisqa, run_dnsmos, run_visqol, visqol_bin, visqol_model, trim_db],
            outputs=[out_df, out_html, out_csv, out_msg]
        )

    with gr.Tab("Légende & explications"):
        gr.Markdown(LEGEND_MD)
        gr.Markdown(FORMULAS_MD)

if __name__ == "__main__":
    demo.launch()
