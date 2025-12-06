import os
import sys
import time
import shutil
import cv2
import torch
import numpy as np
import glob
from tqdm import tqdm
import subprocess
import pickle
from pathlib import Path

# Minimal args setup
class ArgsStub:
    def __init__(self):
        self.version = "v15"
        self.bbox_shift = 0
        self.extra_margin = 10
        self.parsing_mode = "raw"
        self.audio_padding_length_left = 2
        self.audio_padding_length_right = 2
        self.vae_type = "sd-vae"
        self.unet_config = "./models/musetalk/musetalk.json"
        self.unet_model_path = "./models/musetalk/pytorch_model.bin"
        self.whisper_dir = "./models/whisper"
        self.batch_size = 64  # Increased for speed
        self.fps = 25
        self.left_cheek_width = 90
        self.right_cheek_width = 90

args = ArgsStub()
sys.path.append(".")

from musetalk.utils.utils import load_all_model, datagen
from musetalk.utils.preprocessing import get_landmark_and_bbox
from musetalk.utils.blending import get_image_prepare_material, get_image_blending
from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.audio_processor import AudioProcessor
from transformers import WhisperModel

def fast_check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except:
        return False

def read_imgs(img_list):
    frames = []
    for img_path in tqdm(img_list, desc="Loading frames"):
        frame = cv2.imread(img_path)
        frames.append(frame)
    return frames

class MuseTalkAvatar:
    def __init__(self, video_path, avatar_dir="./results/avatar_data"):
        self.avatar_dir = Path(avatar_dir)
        self.video_path = video_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Preprocessing paths
        self.full_imgs_path = self.avatar_dir / "full_imgs"
        self.latents_path = self.avatar_dir / "latents.pt"
        self.coords_path = self.avatar_dir / "coords.pkl"
        self.mask_path = self.avatar_dir / "mask"
        self.mask_coords_path = self.avatar_dir / "mask_coords.pkl"
        
        # Load or create avatar
        if not self._is_avatar_ready():
            print("🆕 Creating new avatar...")
            self._prepare_avatar()
        else:
            print("✅ Loading preprocessed avatar...")
            self._load_avatar()
        
        print(f"🎬 Avatar ready! Total frames: {len(self.frame_list_cycle)}")

    def _is_avatar_ready(self):
        return (self.latents_path.exists() and 
                self.coords_path.exists() and 
                self.mask_coords_path.exists() and
                len(list(self.full_imgs_path.glob("*.png"))) > 0 and
                len(list(self.mask_path.glob("*.png"))) > 0)

    def _prepare_avatar(self):
        # Create directories
        shutil.rmtree(self.avatar_dir, ignore_errors=True)
        self.full_imgs_path.mkdir(parents=True, exist_ok=True)
        self.mask_path.mkdir(parents=True, exist_ok=True)
        
        # Load models needed for preprocessing
        print("⚙️ Loading preprocessing models...")
        vae, _, _ = load_all_model(
            unet_model_path=args.unet_model_path,
            vae_type=args.vae_type,
            unet_config=args.unet_config,
            device=self.device
        )
        fp = FaceParsing(
            left_cheek_width=args.left_cheek_width,
            right_cheek_width=args.right_cheek_width
        )
        
        # Extract frames
        print("📸 Extracting video frames...")
        cap = cv2.VideoCapture(str(self.video_path))
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imwrite(str(self.full_imgs_path / f"{frame_count:08d}.png"), frame)
            frame_count += 1
        cap.release()
        
        if frame_count == 0:
            raise ValueError("No frames extracted from video!")
        
        # Get landmarks
        print("🔍 Detecting faces and landmarks...")
        input_img_list = sorted(glob.glob(str(self.full_imgs_path / "*.[jpJP][pnPN]*[gG]")))
        coord_list, frame_list = get_landmark_and_bbox(input_img_list, args.bbox_shift)
        coord_placeholder = (0.0, 0.0, 0.0, 0.0)
        
        # Process valid frames
        input_latent_list = []
        valid_frame_list = []
        valid_coord_list = []
        
        for bbox, frame in zip(coord_list, frame_list):
            if bbox == coord_placeholder:
                continue
            x1, y1, x2, y2 = bbox
            if args.version == "v15":
                y2 = min(y2 + args.extra_margin, frame.shape[0])
            crop_frame = frame[y1:y2, x1:x2]
            resized_crop_frame = cv2.resize(crop_frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            latents = vae.get_latents_for_unet(resized_crop_frame)
            input_latent_list.append(latents)
            valid_frame_list.append(frame)
            valid_coord_list.append([x1, y1, x2, y2])
        
        if len(input_latent_list) == 0:
            raise ValueError("No valid face detected in video!")
        
        # Create cyclic lists
        self.frame_list_cycle = valid_frame_list + valid_frame_list[::-1]
        self.coord_list_cycle = valid_coord_list + valid_coord_list[::-1]
        self.latent_list_cycle = input_latent_list + input_latent_list[::-1]
        
        # Generate masks
        print("🎭 Generating face masks...")
        self.mask_list_cycle = []
        self.mask_coords_list_cycle = []
        
        for i, frame in enumerate(tqdm(self.frame_list_cycle, desc="Creating masks")):
            x1, y1, x2, y2 = self.coord_list_cycle[i]
            mask, crop_box = get_image_prepare_material(frame, [x1, y1, x2, y2], fp=fp, mode=args.parsing_mode)
            self.mask_list_cycle.append(mask)
            self.mask_coords_list_cycle.append(crop_box)
            cv2.imwrite(str(self.mask_path / f"{i:08d}.png"), mask)
        
        # Save processed data
        print("💾 Saving avatar data...")
        torch.save(self.latent_list_cycle, self.latents_path)
        with open(self.coords_path, 'wb') as f:
            pickle.dump(self.coord_list_cycle, f)
        with open(self.mask_coords_path, 'wb') as f:
            pickle.dump(self.mask_coords_list_cycle, f)
        
        # Save cyclic frames
        for i, frame in enumerate(self.frame_list_cycle):
            cv2.imwrite(str(self.full_imgs_path / f"{i:08d}.png"), frame)

    def _load_avatar(self):
        # Load frames
        frame_paths = sorted(glob.glob(str(self.full_imgs_path / "*.png")))
        self.frame_list_cycle = read_imgs(frame_paths)
        
        # Load masks
        mask_paths = sorted(glob.glob(str(self.mask_path / "*.png")))
        self.mask_list_cycle = read_imgs(mask_paths)
        
        # Load other data
        self.latent_list_cycle = torch.load(self.latents_path, map_location="cpu")
        unet_dtype = torch.float32 
        self.latent_list_cycle = [lat.to(self.device, dtype=unet_dtype, non_blocking=True) for lat in self.latent_list_cycle]
        with open(self.coords_path, 'rb') as f:
            self.coord_list_cycle = pickle.load(f)
        with open(self.mask_coords_path, 'rb') as f:
            self.mask_coords_list_cycle = pickle.load(f)

    from contextlib import nullcontext
    
    @torch.no_grad()
    def inference(self, audio_path, output_path, models, batch_size=32):
        start_time = time.time()
        print(f"\n🎧 Processing audio: {Path(audio_path).name}")
    
        # --- audio -> features / whisper chunks (unchanged) ---
        audio_feats, librosa_len = models['audio_processor'].get_audio_feature(
            audio_path, weight_dtype=models['weight_dtype']
        )
    
        whisper_chunks = models['audio_processor'].get_whisper_chunk(
            audio_feats,                           # input_feature
            models['device'],                      # device (MUST be 2nd)
            models['weight_dtype'],                # weight_dtype
            models['whisper'],                     # whisper_model
            librosa_len,                           # librosa_length (MUST be 5th)
            fps=args.fps,
            audio_padding_length_left=args.audio_padding_length_left,
            audio_padding_length_right=args.audio_padding_length_right,
        )
        video_num = len(whisper_chunks)
        print(f"✅ Audio processed → {video_num} frames to generate")
    
        # ---------------- Prepare ffmpeg streaming ----------------
        if len(self.frame_list_cycle) == 0:
            raise RuntimeError("No avatar frames available for sizing.")
    
        # Use first original frame as canvas size (W x H)
        H, W = self.frame_list_cycle[0].shape[:2]
        fps = args.fps
    
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",    # video from stdin
            "-i", audio_path,                              # audio input (will be muxed)
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            output_path
        ]
    
        print("🎬 Starting ffmpeg pipe...")
        ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    
        # ---------------- Generate frames and stream to ffmpeg ----------------
        frame_idx = 0
        gen = datagen(whisper_chunks, self.latent_list_cycle, batch_size)
    
        # Use CUDA autocast only if CUDA is available; otherwise use nullcontext
        use_cuda = (models['device'].type == 'cuda')
        autocast_ctx = torch.cuda.amp.autocast if use_cuda and hasattr(torch.cuda, "amp") else nullcontext
    
        try:
            with torch.inference_mode():
                for i, (whisper_batch, latent_batch) in enumerate(tqdm(gen, total=int(np.ceil(video_num / batch_size)), desc="Generating frames")):
                    # Move tensors to device and set dtype for unet
                    whisper_batch = whisper_batch.to(models['device'], non_blocking=True)
                    latent_batch = latent_batch.to(dtype=models['unet'].model.dtype, device=models['device'], non_blocking=True)
    
                    # Use autocast context (works on both older and newer torch)
                    with autocast_ctx():
                        audio_feature_batch = models['pe'](whisper_batch)
    
                        # UNet forward
                        pred = models['unet'].model(
                            latent_batch,
                            torch.tensor([0], device=models['device']),
                            encoder_hidden_states=audio_feature_batch
                        )
                        # some UNet wrappers return .sample; handle both
                        pred_latents = getattr(pred, "sample", pred)
    
                        # VAE decode (ensure correct dtype)
                        recon_frames = models['vae'].decode_latents(
                            pred_latents.to(dtype=models['vae'].vae.dtype)
                        )
    
                    # Process and stream each frame immediately
                    for res_frame in recon_frames:
                        if frame_idx >= video_num:
                            break
    
                        avatar_idx = frame_idx % len(self.frame_list_cycle)
                        ori_frame = self.frame_list_cycle[avatar_idx]
                        bbox = self.coord_list_cycle[avatar_idx]
                        mask = self.mask_list_cycle[avatar_idx]
                        mask_crop_box = self.mask_coords_list_cycle[avatar_idx]
    
                        x1, y1, x2, y2 = bbox
                        try:
                            res_frame_resized = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
                        except Exception:
                            res_frame_resized = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    
                        combined = get_image_blending(ori_frame, res_frame_resized, bbox, mask, mask_crop_box)
    
                        # Ensure combined has expected shape
                        if combined is None or combined.ndim != 3 or combined.shape[2] != 3:
                            combined = np.zeros((H, W, 3), dtype=np.uint8)
    
                        # Resize combined to full canvas if necessary (safety)
                        if (combined.shape[0], combined.shape[1]) != (H, W):
                            combined = cv2.resize(combined, (W, H), interpolation=cv2.INTER_LINEAR)
    
                        # Convert BGR -> RGB
                        combined_rgb = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
    
                        # Write raw bytes to ffmpeg stdin
                        try:
                            ffmpeg_proc.stdin.write(combined_rgb.tobytes())
                        except BrokenPipeError:
                            # ffmpeg died — abort
                            ffmpeg_proc.stdin.close()
                            ffmpeg_proc.wait()
                            raise RuntimeError("FFmpeg pipe closed unexpectedly")
    
                        frame_idx += 1
    
        except Exception as e:
            # Ensure ffmpeg cleanup on error and re-raise
            try:
                if ffmpeg_proc.stdin:
                    ffmpeg_proc.stdin.close()
            except Exception:
                pass
            ffmpeg_proc.wait()
            raise
    
        finally:
            # Close ffmpeg stdin and wait for encoding to finish
            try:
                if ffmpeg_proc.stdin:
                    ffmpeg_proc.stdin.close()
            except Exception:
                pass
            ffmpeg_proc.wait()
    
        # ---------------- Done ----------------
        total_time = time.time() - start_time
        # avoid division by zero
        fps_report = (video_num / total_time) if total_time > 0 else 0.0
        print(f"✅ Done! Time: {total_time:.2f}s ({fps_report:.1f} FPS)")
        print(f"📁 Output saved to: {output_path}")
        return total_time, fps_report



def load_models():
    print("\n🧠 Loading inference models...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load core models
    vae, unet, pe = load_all_model(
        unet_model_path=args.unet_model_path,
        vae_type=args.vae_type,
        unet_config=args.unet_config,
        device=device
    )
    
    # Prepare half precision
    pe = pe.half().to(device)
    vae.vae = vae.vae.half().to(device)
    unet.model = unet.model.half().to(device)  # ← Keep UNet in float32
    # unet.model = torch.compile(unet.model)  # ← Add this line
    weight_dtype = unet.model.dtype
    
    # Load audio models
    audio_processor = AudioProcessor(feature_extractor_path=args.whisper_dir)
    whisper = WhisperModel.from_pretrained(args.whisper_dir)
    whisper = whisper.to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)
    
    return {
        'device': device,
        'weight_dtype': weight_dtype,
        'vae': vae,
        'unet': unet,
        'pe': pe,
        'audio_processor': audio_processor,
        'whisper': whisper
    }

if __name__ == "__main__":
    if not fast_check_ffmpeg():
        print("❌ FFmpeg not found! Please install FFmpeg.")
        sys.exit(1)
    
    print("="*50)
    print("🚀 MUSE TALK REAL-TIME INFERENCE")
    print("="*50)
    
    # User inputs
    video_path = input("🎥 Enter path to avatar video: ").strip()
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        sys.exit(1)
    
    # Create avatar (preprocess once)
    avatar = MuseTalkAvatar(video_path)
    
    # Load inference models (only once)
    models = load_models()
    
    print("\n" + "="*50)
    print("⏯️ READY FOR AUDIO INPUTS")
    print("="*50)
    
    # Process multiple audios
    while True:
        audio_path = input("\n🎤 Enter path to audio file (or 'quit' to exit): ").strip()
        if audio_path.lower() == 'quit':
            break
        
        if not os.path.exists(audio_path):
            print(f"❌ Audio not found: {audio_path}")
            continue
        
        # Generate unique output name
        timestamp = int(time.time())
        output_path = f"./results/output_{timestamp}.mp4"
        
        # Run inference (only model + blending)
        avatar.inference(audio_path, output_path, models, batch_size=args.batch_size)
    
    print("\n👋 Session ended. Total avatars created: 1")
