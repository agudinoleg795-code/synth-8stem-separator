import os
import traceback
import tempfile
import numpy as np
import soundfile as sf
import librosa
import scipy.signal as signal
import gradio as gr
from audio_separator.separator import Separator

SAMPLE_RATE = 44100

def process_for_synth(audio_path, out_path, trim_silence=True, normalize=True):
    """Приводит к 44.1 кГц, чистит тишину, убирает инфраниз (<30 Гц), нормализует и сохраняет в 16-bit WAV."""
    if not audio_path or not os.path.exists(audio_path):
        return None

    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=False)
    if y.ndim == 1:
        y = np.vstack([y, y])

    # ФВЧ 30 Гц (убирает гул и постоянное смещение перед загрузкой в синтезатор)
    sos_hp = signal.butter(4, 30, btype='highpass', fs=SAMPLE_RATE, output='sos')
    y = signal.sosfilt(sos_hp, y, axis=-1)

    if trim_silence:
        _, index = librosa.effects.trim(y, top_db=48)
        if index[1] > index[0]:
            y = y[:, index[0]:index[1]]

    if normalize:
        max_val = np.max(np.abs(y))
        if max_val > 1e-6:
            target_amp = 10 ** (-0.3 / 20.0)
            y = y * (target_amp / max_val)

    sf.write(out_path, y.T, SAMPLE_RATE, subtype='PCM_16')
    return out_path

def separate_8_stems_hq(input_audio, trim_silence, normalize, progress=gr.Progress()):
    if input_audio is None:
        return [None]*8 + ["⚠️ Загрузите аудиофайл!"]

    work_dir = tempfile.mkdtemp()
    out_dir = os.path.join(work_dir, "hq_16bit_wavs")
    os.makedirs(out_dir, exist_ok=True)

    try:
        sep = Separator(output_dir=work_dir, output_format="WAV")

        # 1. Чистейшее отделение вокала (BS-RoFormer — топ-1 по качеству)
        progress(0.15, desc="Этап 1/4: Выделение вокала (BS-RoFormer)...")
        sep.load_model(model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
        voc_inst = sep.separate(input_audio)
        # Определяем где вокал, где инструментал
        vocals_file = os.path.join(work_dir, [f for f in voc_inst if "Vocals" in f][0])
        inst_file = os.path.join(work_dir, [f for f in voc_inst if "Instrumental" in f][0])

        # 2. Деление инструментала на Барабаны, Бас, Гитары и Синтезаторы через Demucs FT (Fine-Tuned)
        progress(0.45, desc="Этап 2/4: Разделение инструментала (htdemucs_ft)...")
        sep.load_model(model_filename="htdemucs_ft.yaml")
        stems_4 = sep.separate(inst_file)
        
        drums_file = os.path.join(work_dir, [f for f in stems_4 if "Drums" in f][0])
        bass_file = os.path.join(work_dir, [f for f in stems_4 if "Bass" in f][0])
        other_file = os.path.join(work_dir, [f for f in stems_4 if "Other" in f][0])

        # 3. Выделение чистых синтезаторов/клавиш и разделение гитар из дорожки Other
        progress(0.75, desc="Этап 3/4: Очистка партии синтезатора и разделение гитар...")
        y_other, _ = librosa.load(other_file, sr=SAMPLE_RATE, mono=False)
        if y_other.ndim == 1:
            y_other = np.vstack([y_other, y_other])

        # Разделение на гармонику (пэды/синтезаторы/сустейн) и атаку/щипок (гитары/арпеджио)
        y_harm_L, y_perc_L = librosa.effects.hpss(y_other[0], margin=3.0)
        y_harm_R, y_perc_R = librosa.effects.hpss(y_other[1], margin=3.0)

        # Чистый синтезатор (гармоническая основа без щипков гитар)
        synth_clean = np.vstack([y_harm_L, y_harm_R])
        p_synth = os.path.join(work_dir, "synth_clean.wav")
        sf.write(p_synth, synth_clean.T, SAMPLE_RATE)

        # Клавиши / Лиды (верхняя гармоника синтезатора > 600 Гц)
        sos_lead = signal.butter(4, 600, btype='highpass', fs=SAMPLE_RATE, output='sos')
        piano_leads = signal.sosfilt(sos_lead, synth_clean, axis=-1)
        p_piano = os.path.join(work_dir, "piano_leads.wav")
        sf.write(p_piano, piano_leads.T, SAMPLE_RATE)

        # Гитары из транзиентно-среднечастотной части
        mid = (y_perc_L + y_perc_R) * 0.5
        sos_solo = signal.butter(4, [800, 5000], btype='bandpass', fs=SAMPLE_RATE, output='sos')
        solo_part = signal.sosfilt(sos_solo, mid)
        
        p_solo = os.path.join(work_dir, "solo.wav")
        p_rhythm = os.path.join(work_dir, "rhythm.wav")
        p_acoustic = os.path.join(work_dir, "acoustic.wav")

        sf.write(p_solo, np.vstack([solo_part, solo_part]).T, SAMPLE_RATE)
        sf.write(p_rhythm, np.vstack([y_perc_L - solo_part*0.7, y_perc_R - solo_part*0.7]).T, SAMPLE_RATE)
        sf.write(p_acoustic, np.vstack([y_perc_L * 1.2, y_perc_R * 1.2]).T, SAMPLE_RATE)

        # 4. Финальный экспорт в 16-bit / 44.1 kHz
        progress(0.90, desc="Этап 4/4: Конвертация в 16-bit / 44.1 kHz WAV...")
        mapping = {
            "1_Vocals.wav": vocals_file,
            "2_Drums.wav": drums_file,
            "3_Bass.wav": bass_file,
            "4_Rhythm_Guitar.wav": p_rhythm,
            "5_Solo_Guitar.wav": p_solo,
            "6_Acoustic_Guitar.wav": p_acoustic,
            "7_Synth_Leads_Keys.wav": p_piano,
            "8_Synthesizers_Pads.wav": p_synth,
        }

        results = []
        for filename, src_path in mapping.items():
            dst_path = os.path.join(out_dir, filename)
            results.append(process_for_synth(src_path, dst_path, trim_silence, normalize))

        progress(1.0, desc="Готово!")
        return results + ["✅ Готово! Дорожки 7 и 8 теперь выделены через BS-RoFormer + htdemucs_ft с очисткой синтезаторной партии."]

    except Exception as e:
        return [None]*8 + [f"❌ Ошибка:\n{str(e)}\n{traceback.format_exc()[-400:]}"]

with gr.Blocks(title="HQ 8-Stem Synth Separator") as demo:
    gr.Markdown("## 🎹 HQ 8-Stem Separator (BS-RoFormer + Demucs FT) для синтезатора")
    with gr.Row():
        audio_input = gr.Audio(type="filepath", label="Исходный трек")
        with gr.Column():
            trim_chk = gr.Checkbox(value=True, label="Обрезать тишину в начале и конце")
            norm_chk = gr.Checkbox(value=True, label="Нормализовать громкость под -0.3 dB")
            run_btn = gr.Button("🚀 Разделить в высоком качестве", variant="primary")

    status_box = gr.Textbox(label="Статус", value="Ожидание трека...", lines=2)

    with gr.Row():
        out_vocals = gr.Audio(label="1. Вокал (BS-RoFormer)", type="filepath")
        out_drums = gr.Audio(label="2. Барабаны (Drums)", type="filepath")
    with gr.Row():
        out_bass = gr.Audio(label="3. Бас (Bass)", type="filepath")
        out_rhythm = gr.Audio(label="4. Ритм-гитара", type="filepath")
    with gr.Row():
        out_solo = gr.Audio(label="5. Соло-гитара", type="filepath")
        out_acoustic = gr.Audio(label="6. Акустическая гитара", type="filepath")
    with gr.Row():
        out_piano = gr.Audio(label="7. Синтезатор Лиды / Клавиши", type="filepath")
        out_synth = gr.Audio(label="8. Синтезатор Пэды / Основа", type="filepath")

    run_btn.click(
        fn=separate_8_stems_hq,
        inputs=[audio_input, trim_chk, norm_chk],
        outputs=[out_vocals, out_drums, out_bass, out_rhythm, out_solo, out_acoustic, out_piano, out_synth, status_box]
    )

if __name__ == "__main__":
    demo.launch(share=True)
