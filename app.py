import os
import traceback
import subprocess
import tempfile
import numpy as np
import soundfile as sf
import librosa
import scipy.signal as signal
import gradio as gr

SAMPLE_RATE = 44100

def process_for_synth(audio_path, out_path, trim_silence=True, normalize=True):
    """Приводит к 44.1 кГц, чистит тишину, нормализует под -0.3 dB и сохраняет в 16-bit WAV."""
    if not audio_path or not os.path.exists(audio_path):
        return None
    
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=False)
    if y.ndim == 1:
        y = np.vstack([y, y])

    # 1. Обрезка тишины в начале и конце
    if trim_silence:
        _, index = librosa.effects.trim(y, top_db=50)
        if index[1] > index[0]:
            y = y[:, index[0]:index[1]]

    # 2. Нормализация громкости под -0.3 dBFS
    if normalize:
        max_val = np.max(np.abs(y))
        if max_val > 1e-6:
            target_amp = 10 ** (-0.3 / 20.0)
            y = y * (target_amp / max_val)

    sf.write(out_path, y.T, SAMPLE_RATE, subtype='PCM_16')
    return out_path

def split_guitars_3_ways(guitar_path, temp_dir):
    """Делит общую гитарную дорожку на Акустическую, Соло и Ритм без сторонних ONNX-моделей."""
    y, _ = librosa.load(guitar_path, sr=SAMPLE_RATE, mono=False)
    if y.ndim == 1:
        y = np.vstack([y, y])

    # Отделяем перкуссионно-щипковую атаку (акустическая гитара) от сустейна (электрогитара)
    y_harm_L, y_perc_L = librosa.effects.hpss(y[0], margin=2.0)
    y_harm_R, y_perc_R = librosa.effects.hpss(y[1], margin=2.0)

    # Акустика: транзиенты щипка + мягкий верх
    acoustic = np.vstack([y_perc_L * 1.4, y_perc_R * 1.4])

    # Электрогитара (основной сустейн)
    elec_L, elec_R = y_harm_L, y_harm_R
    mid = (elec_L + elec_R) * 0.5  # Центр панорамы -> Соло-гитара

    # Выделяем верхнюю середину для соло (1.2 кГц - 5 кГц)
    sos_solo = signal.butter(4, [900, 5500], btype='bandpass', fs=SAMPLE_RATE, output='sos')
    solo_mid = signal.sosfilt(sos_solo, mid)
    solo = np.vstack([solo_mid, solo_mid])

    # Ритм-гитара: широкое стерео по краям панорамы (вычитаем центр соло)
    rhythm = np.vstack([elec_L - solo_mid * 0.75, elec_R - solo_mid * 0.75])

    p_rhythm = os.path.join(temp_dir, "rhythm_raw.wav")
    p_solo = os.path.join(temp_dir, "solo_raw.wav")
    p_acoustic = os.path.join(temp_dir, "acoustic_raw.wav")

    sf.write(p_rhythm, rhythm.T, SAMPLE_RATE)
    sf.write(p_solo, solo.T, SAMPLE_RATE)
    sf.write(p_acoustic, acoustic.T, SAMPLE_RATE)
    return p_rhythm, p_solo, p_acoustic

def separate_8_stems(input_audio, trim_silence, normalize, progress=gr.Progress()):
    if input_audio is None:
        return [None]*8 + ["⚠️ Сначала загрузите аудиофайл!"]

    work_dir = tempfile.mkdtemp()
    out_dir = os.path.join(work_dir, "final_16bit_wavs")
    os.makedirs(out_dir, exist_ok=True)

    try:
        # Конвертируем входной трек в чистый WAV 44.1kHz через librosa (чтобы Demucs не падал на MP3)
        progress(0.1, desc="Подготовка аудио...")
        clean_input_wav = os.path.join(work_dir, "input_clean.wav")
        y_in, _ = librosa.load(input_audio, sr=SAMPLE_RATE, mono=False)
        if y_in.ndim == 1:
            y_in = np.vstack([y_in, y_in])
        sf.write(clean_input_wav, y_in.T, SAMPLE_RATE)

        # ЭТАП 1: Demucs htdemucs_6s (6 базовых дорожек)
        progress(0.25, desc="Этап 1/3: Нейросеть Demucs делит трек на 6 стемов (1-2 мин)...")
        demucs_out = os.path.join(work_dir, "demucs")
        cmd = ["demucs", "-n", "htdemucs_6s", "-o", demucs_out, clean_input_wav]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Ошибка Demucs:\n{res.stderr[-600:]}")

        stems_folder = os.path.join(demucs_out, "htdemucs_6s", "input_clean")

        # ЭТАП 2: Разделение гитары на Ритм, Соло и Акустику
        progress(0.7, desc="Этап 2/3: Разделение гитар (Ритм / Соло / Акустика)...")
        guitar_stem = os.path.join(stems_folder, "guitar.wav")
        rhythm_raw, solo_raw, acoustic_raw = split_guitars_3_ways(guitar_stem, work_dir)

        # ЭТАП 3: Финальная подготовка 8 дорожек в 16-bit / 44.1 kHz WAV
        progress(0.85, desc="Этап 3/3: Экспорт в WAV 16-bit / 44.1 kHz...")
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
        return results + ["✅ Готово! Все 8 стемов готовы в формате WAV 16-bit / 44.1 kHz. Нажмите на значок скачивания (стрелка вниз) в правом верхнем углу нужной дорожки."]

    except Exception as e:
        err_text = f"❌ Ошибка:\n{str(e)}\n{traceback.format_exc()[-400:]}"
        return [None]*8 + [err_text]

with gr.Blocks(title="8-Stem Synth Separator (16-bit WAV)") as demo:
    gr.Markdown("## 🎹 8-Stem Separator для аппаратных синтезаторов (WAV 16-bit / 44.1 kHz)")
    
    with gr.Row():
        audio_input = gr.Audio(type="filepath", label="Исходный трек (MP3, WAV, FLAC)")
        with gr.Column():
            trim_chk = gr.Checkbox(value=True, label="Обрезать тишину в начале и конце")
            norm_chk = gr.Checkbox(value=True, label="Нормализовать громкость под -0.3 dB")
            run_btn = gr.Button("🚀 Разделить на 8 дорожек", variant="primary")

    status_box = gr.Textbox(label="Статус работы", value="Ожидание трека...", lines=3)

    gr.Markdown("### Готовые стемы (16-bit / 44.1 kHz PCM WAV):")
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
        outputs=[out_vocals, out_drums, out_bass, out_rhythm, out_solo, out_acoustic, out_piano, out_synth, status_box]
    )

if __name__ == "__main__":
    demo.launch(share=True)
