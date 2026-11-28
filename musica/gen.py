"""Musichette di sottofondo per l'app per bambini «Il Bosco delle Stelline».
Prima scelta: ACE-Step 1.5 (pesi MIT) in CPU. Se ACE-Step non riesce, riserva: MusicGen small (pesi CC-BY-NC 4.0, solo uso non commerciale)."""
import json, os, sys, traceback

BRANI = {
    "festa": dict(
        caption="cheerful upbeat children's video game music, playful xylophone and glockenspiel melody, ukulele strums, "
                "light hand claps, bouncy bass, happy bright cartoon style, seamless loop, instrumental",
        bpm=118, keyscale="C Major", seed=401),
    "calma": dict(
        caption="gentle calm children's game background music, soft music box and marimba melody, warm pads, "
                "light acoustic guitar, dreamy sweet relaxing lullaby feel, seamless loop, instrumental",
        bpm=88, keyscale="F Major", seed=402),
    "sport": dict(
        caption="energetic happy children's sports game music, bouncy brass stabs and synth melody, drums with claps, "
                "fun exciting cartoon adventure, stadium energy, seamless loop, instrumental",
        bpm=128, keyscale="G Major", seed=403),
    "logica": dict(
        caption="light playful children's puzzle game music, gentle pizzicato strings and marimba, soft woodblock, "
                "curious thoughtful mood, calm steady rhythm, not distracting, seamless loop, instrumental",
        bpm=96, keyscale="D Major", seed=404),
    "natura": dict(
        caption="pastoral children's nature game music, wooden flute melody, acoustic guitar, soft harp, light birdsong feel, "
                "sunny meadow and farm, happy and peaceful, seamless loop, instrumental",
        bpm=100, keyscale="G Major", seed=405),
    "storie": dict(
        caption="soft dreamy bedtime story background music for young children, music box and celesta, gentle harp, "
                "warm soft strings pad, very calm and quiet, sits under narration, seamless loop, instrumental",
        bpm=72, keyscale="F Major", seed=406),
    "acqua": dict(
        caption="gentle underwater aquarium music for young children, soft bubbly marimba and vibraphone, dreamy harp glissandos, "
                "warm pads, slow floating feel, water bubbles atmosphere, calm and magical, seamless loop, instrumental",
        bpm=76, keyscale="E Major", seed=407),
    "gioielli": dict(
        caption="sparkly tinkling children's music for a jewelry and dress-up game, delicate glockenspiel and celesta melody, "
                "music box, wind chimes and tiny bells, light pizzicato, sweet magical princess mood, seamless loop, instrumental",
        bpm=98, keyscale="A Major", seed=408),
}
nome = sys.argv[1]; durata = int(sys.argv[2]) if len(sys.argv) > 2 else 60
b = BRANI[nome]; out = os.path.abspath("uscita"); os.makedirs(out, exist_ok=True)
esito = {"brano": nome, "durata": durata}

def ace():
    sys.path.insert(0, os.path.abspath("ACE-Step-1.5"))
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler
    from acestep.inference import GenerationParams, GenerationConfig, generate_music
    radice = os.path.abspath("ACE-Step-1.5")
    dit = AceStepHandler(); dit.initialize_service(project_root=radice, config_path="acestep-v15-turbo", device="cpu")
    llm = LLMHandler()
    try:
        llm.initialize(checkpoint_dir=os.path.join(radice, "checkpoints"), lm_model_path="acestep-5Hz-lm-0.6B", backend="pt", device="cpu")
    except Exception as e:
        print("modello linguistico non disponibile, si procede senza:", e); llm = None
    p = GenerationParams(caption=b["caption"], lyrics="[Instrumental]", instrumental=True, duration=durata,
                         bpm=b["bpm"], keyscale=b["keyscale"], inference_steps=8, shift=3.0, seed=b["seed"])
    c = GenerationConfig(batch_size=1, audio_format="wav")
    r = generate_music(dit, llm, p, c, save_dir=out)
    if not r.success: raise RuntimeError(r.error)
    src = r.audios[0]["path"]; os.replace(src, os.path.join(out, nome + "-ace.wav"))
    return "ACE-Step 1.5 (MIT)"

def musicgen():
    import torch, scipy.io.wavfile as wf
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    pr = AutoProcessor.from_pretrained("facebook/musicgen-small")
    m = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")
    torch.manual_seed(b["seed"])
    x = pr(text=[b["caption"] + f", {b['bpm']} bpm, {b['keyscale']}"], padding=True, return_tensors="pt")
    a = m.generate(**x, max_new_tokens=int(min(durata, 30) * 50), do_sample=True, guidance_scale=3)
    wf.write(os.path.join(out, nome + "-musicgen.wav"), m.config.audio_encoder.sampling_rate, a[0, 0].numpy())
    return "MusicGen small (CC-BY-NC 4.0)"

modo = sys.argv[3] if len(sys.argv) > 3 else ""
if modo != "--solo-musicgen":
    try:
        esito["modello"] = ace()
    except Exception:
        traceback.print_exc(); esito["errore_ace"] = traceback.format_exc()[-2500:]
if modo == "--solo-musicgen" or (modo != "--solo-ace" and "modello" not in esito):
    try:
        esito["modello"] = musicgen()
    except Exception:
        traceback.print_exc(); esito["errore_musicgen"] = traceback.format_exc()[-1500:]
json.dump(esito, open(os.path.join(out, nome + "-esito" + modo.replace("--", "-") + ".json"), "w"), indent=1)
print(json.dumps(esito, indent=1)[:3000])
