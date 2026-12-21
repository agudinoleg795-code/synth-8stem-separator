import os
import subprocess
import tempfile
import numpy as np
import soundfile as sf
import librosa
import gradio as gr
from audio_separator.separator import Separator

SAMPLE_RATE = 44100

def process_for_synth(audio_path, out_path, trim_silence=True, normalize=True):
    """Загружает аудио, приводит к 44.1 кГц, чистит тишину, нормализует и сохраняет в 16-bit WAV."""
    if not os.path.exists(audio_path):
        return None
    
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=False)
    if y.ndim == 1:
        y = np.vstack([y, y])

    # 1. Обрезка тишины в начале и конце (порог -50 дБ)
    if trim_silence:
        _, index = librosa.effects.trim(y, top_db=50)
        if index[1] > index[0]:
            y = y[:, index[0]:index[1]]

    # 2. Нормализация громкости под -0.3 dBFS (защита от клиппинга в синтезаторе)
    if normalize:
        max_val = np.max(np.abs(y))
        if max_val > 1e-6:
            target_amp = 10 ** (-0.3 / 20.0)
            y = y * (target_amp / max_val)

    # Запись строго в 16-bit PCM WAV
    sf.write(out_path, y.T, SAMPLE_RATE, subtype='PCM_16')
    return out_path

def split_rhythm_and_solo(electric_guitar_path, temp_dir):
    """Разделяет электрогитару на соло (центр) и ритм (широкое стерео)."""
    y, sr = librosa.load(electric_guitar_path, sr=SAMPLE_RATE, mono=False)
    if y.ndim == 1:
        y = np.vstack([y, y])

    left, right = y[0], y[1]
    mid = (left + right) * 0.5

    solo_stereo = np.vstack([mid, mid])
    rhythm_stereo = np.vstack([left - mid * 0.6, right - mid * 0.6])

    solo_raw = os.path.join(temp_dir, "solo_raw.wav")
    rhythm_raw = os.path.join(temp_dir, "rhythm_raw.wav")

    sf.write(solo_raw, solo_stereo.T, SAMPLE_RATE)
    sf.write(rhythm_raw, rhythm_stereo.T, SAMPLE_RATE)
    return rhythm_raw, solo_raw

def separate_8_stems(input_audio, trim_silence, normalize, progress=gr.Progress()):
    if input_audio is None:
        raise gr.Error("Загрузите аудиофайл!")

    work_dir = tempfile.mkdtemp()
    out_dir = os.path.join(work_dir, "final_16bit_wavs")
    os.makedirs(out_dir, exist_ok=True)

    try:
        # ЭТАП 1: Demucs htdemucs_6s
        progress(0.15, desc="Этап 1/3: Разделение базы (Demucs 6-stems)...")
        demucs_out = os.path.join(work_dir, "demucs")
        cmd = [
            "demucs", "-n", "htdemucs_6s",
            "-o", demucs_out,
            input_audio
        ]
        subprocess.run(cmd, check=True)

        track_name = os.path.splitext(os.path.basename(input_audio))[0]
        stems_folder = os.path.join(demucs_out, "htdemucs_6s", track_name)

        # ЭТАП 2: Разделение гитары на Акустику, Соло и Ритм
        progress(0.55, desc="Этап 2/3: Выделение акустической, соло и ритм-гитар...")
        guitar_stem = os.path.join(stems_folder, "guitar.wav")
        
        sep = Separator(output_dir=work_dir, output_format="WAV")
        sep.load_model(model_filename="UVR-MDX-NET-Inst_HQ_3.onnx")
        guitar_parts = sep.separate(guitar_stem)

        acoustic_raw = os.path.join(work_dir, guitar_parts[0])
        electric_raw = os.path.join(work_dir, guitar_parts[1]) if len(guitar_parts) > 1 else guitar_stem
        rhythm_raw, solo_raw = split_rhythm_and_solo(electric_raw, work_dir)

        # ЭТАП 3: Финальная подготовка 8 дорожек в 16-bit / 44.1 kHz WAV
        progress(0.85, desc="Этап 3/3: Конвертация в 16-bit / 44.1 kHz WAV для синтезатора...")
        
        mapping = {
            "1_Vocals.wav": os.path.join(stems_folder, "vocals.wav"),
            "2_Drums.wav": os.path.join(stems_folder, "drums.wav"),
            "3_Bass.wav": os.path.join(stems_folder, "bass.wav"),
            "4_Rhythm_Guitar.wav": rhythm_raw,
            "5_Solo_Guitar.wav": solo_raw,
            "6_Acoustic_Guitar.wav": acoustic_raw,
            "7_Piano_Keys.wav": os.path.join(stems_folder, "piano.wav"),
            "8_Synthesizers_Other.wav": os.path.join(stems_folder, "other.wav"),
        }

        results = []
        for filename, src_path in mapping.items():
            dst_path = os.path.join(out_dir, filename)
            processed = process_for_synth(src_path, dst_path, trim_silence, normalize)
            results.append(processed)

        progress(1.0, desc="Готово!")
        return results

    except Exception as e:
        raise gr.Error(f"Ошибка при обработке: {str(e)}")

with gr.Blocks(title="8-Stem Synth Separator (16-bit WAV)") as demo:
    gr.Markdown("## 🎹 8-Stem Separator для аппаратных синтезаторов (WAV 16-bit / 44.1 kHz)")
    gr.Markdown("Загрузите трек, чтобы разделить его на 8 отдельных дорожек с подготовкой под синтезатор.")

    with gr.Row():
        audio_input = gr.Audio(type="filepath", label="Исходный трек (MP3, WAV, FLAC)")
        with gr.Column():
            trim_chk = gr.Checkbox(value=True, label="Обрезать тишину в начале и конце")
            norm_chk = gr.Checkbox(value=True, label="Нормализовать громкость под -0.3 dB")
            run_btn = gr.Button("🚀 Разделить на 8 дорожек", variant="primary")

    gr.Markdown("### Скачать готовые стемы (16-bit / 44.1 kHz PCM WAV):")
    with gr.Row():
        out_vocals = gr.Audio(label="1. Вокал (Vocals)", type="filepath")
        out_drums = gr.Audio(label="2. Барабаны (Drums)", type="filepath")
    with gr.Row():
        out_bass = gr.Audio(label="3. Бас (Bass)", type="filepath")
        out_rhythm = gr.Audio(label="4. Ритм-гитара (Rhythm Guitar)", type="filepath")
    with gr.Row():
        out_solo = gr.Audio(label="5. Соло-гитара (Solo Guitar)", type="filepath")
        out_acoustic = gr.Audio(label="6. Акустическая гитара (Acoustic)", type="filepath")
    with gr.Row():
        out_piano = gr.Audio(label="7. Пианино / Клавиши (Piano)", type="filepath")
        out_synth = gr.Audio(label="8. Синтезаторы / Пэды (Synths & Other)", type="filepath")

    run_btn.click(
        fn=separate_8_stems,
        inputs=[audio_input, trim_chk, norm_chk],
        outputs=[out_vocals, out_drums, out_bass, out_rhythm, out_solo, out_acoustic, out_piano, out_synth]
    )

if __name__ == "__main__":
    demo.launch(share=True)
