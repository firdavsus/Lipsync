#!/usr/bin/env python3
import os
import tempfile
import shutil
import logging
import time
import asyncio

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

# --- Import your MuseTalk pipeline items (must be on PYTHONPATH / in same repo) ---
# from MuseTalk.scripts.you_module import MuseTalkAvatar, load_models, fast_check_ffmpeg
# Adjust imports to match actual names/locations in your repo:
from test import MuseTalkAvatar, load_models, fast_check_ffmpeg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TELEGRAM_TOKEN = "8387376278:AAG5FYuxuFRQK63QPLYfVNMqZxvZOsXG3Zk"
AVATAR_VIDEO = "info/muxlisa.mp4"
BATCH_SIZE = 32


async def audio_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    # accept voice (ogg/opus) or generic audio
    file_obj = None
    if msg.voice:
        file_obj = await msg.voice.get_file()
    elif msg.audio:
        file_obj = await msg.audio.get_file()
    else:
        await msg.reply_text("Please send a voice note or audio file.")
        return

    # acknowledge
    reply = await msg.reply_text("✅ Received. Downloading and converting audio...")

    tmpdir = tempfile.mkdtemp(prefix="musetalk_")
    try:
        # download incoming file
        input_path = os.path.join(tmpdir, "input_audio")
        await file_obj.download_to_drive(input_path)

        # convert to WAV (mono 16k) for MuseTalk expected input
        wav_path = os.path.join(tmpdir, "input.wav")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            await msg.reply_text("FFmpeg not found on the server. Please install ffmpeg.")
            return

        convert_cmd = [ffmpeg, "-y", "-i", input_path, "-ar", "16000", "-ac", "1", wav_path]
        proc = await asyncio.create_subprocess_exec(*convert_cmd,
                                                    stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0 or not os.path.exists(wav_path):
            logger.error("FFmpeg conversion failed: %s", stderr.decode(errors="ignore"))
            await msg.reply_text("❌ Audio conversion failed.")
            return

        # prepare output path
        out_name = f"musetalk_out_{int(time.time())}.mp4"
        output_path = os.path.join(tmpdir, out_name)

        await reply.edit_text("🔁 Running MuseTalk inference (this can take some time)...")

        # Run blocking inference in a thread pool so the bot stays responsive
        loop = asyncio.get_running_loop()

        # ----------------- CHANGED: return both path + total_time -----------------
        def blocking_infer():
            # avatar.inference returns total_time (seconds) in your implementation
            total_time, fps= avatar.inference(wav_path, output_path, models, batch_size=BATCH_SIZE)
            return output_path, total_time, fps

        try:
            out, total_time, fps = await loop.run_in_executor(None, blocking_infer)
        except Exception as e:
            logger.exception("Inference failed")
            await msg.reply_text(f"❌ Inference failed: {e}")
            return
        # -----------------------------------------------------------------------

        # prepare caption with stats
        time_msg = f"⏱️ Generation time: {total_time:.2f}s" if isinstance(total_time, (int, float)) else "⏱️ Generation time: unknown"
        fps_msg = f"FPS: ~{fps}"


        caption = f"{time_msg}\n{fps_msg}\nGenerated with MuseTalk."

        # send resulting video back with caption
        if os.path.exists(out):
            # open file and send; ensure file is closed after sending
            with open(out, "rb") as vf:
                await msg.reply_video(video=vf, caption=caption)
        else:
            await msg.reply_text("❌ Inference finished but output not found.")

    finally:
        # cleanup
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass

async def start_cmd(update, context):
    await update.message.reply_text(
        "🎙️ Send me a voice message or audio file, and I’ll generate lipsync animation with our avatar Muxlisa ;)"
    )



if __name__ == "__main__":
    if TELEGRAM_TOKEN is None:
        raise SystemExit("Please set TELEGRAM_BOT_TOKEN env var")

    # quick ffmpeg check
    if not fast_check_ffmpeg():
        raise SystemExit("FFmpeg not found. Install ffmpeg and ensure it is on PATH.")

    if not os.path.exists(AVATAR_VIDEO):
        raise SystemExit(f"Avatar video not found: {AVATAR_VIDEO}")

    print("Loading MuseTalk avatar and models (this may take a while)...")
    avatar = MuseTalkAvatar(AVATAR_VIDEO)   # preprocess once
    models = load_models()                  # load weights once

    print("MuseTalk ready. Starting Telegram bot...")

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, audio_handler))

    # Run bot (long polling)
    app.run_polling()
