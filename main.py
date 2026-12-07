import asyncio
import gc
import os
import shutil
import subprocess
import tempfile
import textwrap
import uuid
from pathlib import Path
from typing import Optional

import edge_tts
import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from gtts import gTTS
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from pydantic import BaseModel
from starlette.background import BackgroundTask

app = FastAPI(title="BTC News API - Multiscene Video", version="2.5.1")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FFMPEG_TIMEOUT = 180
TTS_TIMEOUT = 60
FPS = 20
# ตั้งค่าผ่าน environment variable เท่านั้น (ห้ามฝัง key ในโค้ด)
PIXABAY_API_KEY = os.environ.get("PIXABAY_API_KEY", "").strip()

RENDER_SEM = asyncio.Semaphore(1)


class MultisceneRequest(BaseModel):
    topic: Optional[str] = "จับตา BTC & คริปโตรายวัน"
    article_url: Optional[str] = ""
    news_image_url: Optional[str] = ""
    scene1_text: str
    scene1_prompt: Optional[str] = ""
    scene1_image_url: Optional[str] = ""
    scene2_text: str
    scene2_prompt: Optional[str] = ""
    scene2_image_url: Optional[str] = ""
    scene3_text: str
    scene3_prompt: Optional[str] = ""
    scene3_image_url: Optional[str] = ""
    scene4_text: str
    scene4_prompt: Optional[str] = ""
    scene4_image_url: Optional[str] = ""
    voice: Optional[str] = "th-TH-NiwatNeural"
    rate: Optional[str] = "+8%"


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
async def health_check(request: Request):
    if request.method == "HEAD":
        return Response(status_code=200)
    return JSONResponse(
        status_code=200,
        content={"status": "ok", "service": "btc-news-api", "version": "2.5.1"},
    )


# ---------------------------------------------------------------------------
# Font & Top Headline Banner Helpers
# ---------------------------------------------------------------------------
def get_thai_font(size: int = 42) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_paths = [
        "/usr/share/fonts/truetype/tlwg/Laksaman-Bold.ttf",
        "/usr/share/fonts/truetype/tlwg/Waree-Bold.ttf",
        "/usr/share/fonts/truetype/tlwg/Garuda-Bold.ttf",
        "/usr/share/fonts/truetype/tlwg/Kinnari-Bold.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_top_headline_banner(img: Image.Image, topic: str) -> Image.Image:
    """วาดแถบพาดหัวข่าวภาษาไทยตัวใหญ่ด้านบนจอ"""
    clean_topic = (topic or "").strip()
    if not clean_topic:
        return img

    draw = ImageDraw.Draw(img, "RGBA")
    target_w = img.width

    # 1. ป้ายหมวดหมู่ด้านบนสุด
    badge_font = get_thai_font(26)
    badge_text = "CRYPTO DAILY • จับตา BTC & คริปโต"
    badge_w, badge_h = 460, 42
    badge_x = (target_w - badge_w) // 2
    badge_y = 55
    draw.rounded_rectangle(
        [(badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h)],
        radius=12,
        fill=(217, 119, 6, 245),  # สีส้มทองสไตล์ Bitcoin
    )
    draw.text(
        (target_w // 2, badge_y + badge_h // 2),
        badge_text,
        font=badge_font,
        fill=(255, 255, 255, 255),
        anchor="mm",
    )

    # 2. กล่องพาดหัวหลัก (สูงสุด 3 บรรทัด)
    title_font = get_thai_font(42)
    wrapped_lines = textwrap.wrap(clean_topic, width=24)[:3]

    line_height = 54
    box_padding_y = 20
    box_h = len(wrapped_lines) * line_height + box_padding_y * 2
    box_y = badge_y + badge_h + 14
    box_margin_x = 30

    draw.rounded_rectangle(
        [(box_margin_x, box_y), (target_w - box_margin_x, box_y + box_h)],
        radius=18,
        fill=(10, 14, 26, 220),
        outline=(250, 204, 21, 210),
        width=2,
    )

    current_y = box_y + box_padding_y + (line_height // 2)
    for idx, line in enumerate(wrapped_lines):
        text_color = (250, 204, 21, 255) if idx == 0 else (255, 255, 255, 255)
        draw.text(
            (target_w // 2, current_y),
            line,
            font=title_font,
            fill=text_color,
            anchor="mm",
        )
        current_y += line_height

    return img


# ---------------------------------------------------------------------------
# Image Helpers
# ---------------------------------------------------------------------------
async def download_image(client: httpx.AsyncClient, url: str, dest: Path) -> bool:
    if not url or not url.startswith("http"):
        return False
    try:
        resp = await client.get(url, follow_redirects=True, timeout=20.0)
        if resp.status_code == 200 and len(resp.content) > 3000:
            ctype = resp.headers.get("content-type", "").lower()
            if "text/html" not in ctype:
                dest.write_bytes(resp.content)
                with Image.open(dest) as img:
                    img.verify()
                return True
    except Exception:
        pass
    return False


async def download_pixabay_fallback(
    client: httpx.AsyncClient, prompt: str, dest: Path, scene_idx: int
) -> bool:
    if not PIXABAY_API_KEY:
        return False
    keywords = (prompt or "").strip() or "bitcoin cryptocurrency chart"
    try:
        api_url = "https://pixabay.com/api/"
        params = {
            "key": PIXABAY_API_KEY,
            "q": keywords,
            "image_type": "photo",
            "order": "popular",
            "safesearch": "true",
            "per_page": 5,
        }
        res = await client.get(api_url, params=params, timeout=12.0)
        if res.status_code == 200:
            hits = res.json().get("hits", [])
            if hits:
                chosen = hits[(scene_idx - 1) % len(hits)]
                img_url = chosen.get("webformatURL") or chosen.get("largeImageURL")
                return await download_image(client, img_url, dest)
    except Exception:
        pass
    return False


def create_fallback_card(dest: Path):
    img = Image.new("RGB", (720, 1280), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    for y in range(0, 1280, 4):
        shade = int(15 + (y / 1280) * 28)
        draw.rectangle([(0, y), (720, y + 4)], fill=(shade, shade + 10, shade + 28))
    img.save(dest, "JPEG", quality=88)


def format_vertical_9_16(
    raw_path: Path,
    out_path: Path,
    topic: str = "",
    scene_idx: int = 1,
    is_single_image: bool = False,
):
    with Image.open(raw_path) as im:
        im = im.convert("RGB")
        target_w, target_h = 720, 1280

        # 1. พื้นหลังเบลอเต็มจอ + ลดความสว่างให้พาดหัวเด่น
        bg_ratio = max(target_w / im.width, target_h / im.height)
        bg = im.resize(
            (int(im.width * bg_ratio), int(im.height * bg_ratio)),
            Image.Resampling.BILINEAR,
        )
        left = (bg.width - target_w) // 2
        top = (bg.height - target_h) // 2
        bg = bg.crop((left, top, left + target_w, top + target_h)).filter(
            ImageFilter.GaussianBlur(radius=24)
        )
        bg = ImageEnhance.Brightness(bg).enhance(0.60)

        # 2. สลับมุมครอปอัตโนมัติกรณีมีรูปเดียว
        fg_src = im
        w, h = im.size
        if is_single_image and w > 300:
            if scene_idx == 2:
                fg_src = im.crop((0, 0, int(w * 0.68), h))
            elif scene_idx == 3:
                fg_src = im.crop((int(w * 0.32), 0, w, h))
            elif scene_idx == 4:
                fg_src = im.crop(
                    (int(w * 0.15), int(h * 0.1), int(w * 0.85), int(h * 0.9))
                )

        # 3. วางภาพหลักช่วงล่างของแถบพาดหัว (เว้นพื้นที่ด้านบน 310px สำหรับ Banner)
        avail_h = target_h - 310
        fg_ratio = min(target_w / fg_src.width, avail_h / fg_src.height)
        fg = fg_src.resize(
            (int(fg_src.width * fg_ratio), int(fg_src.height * fg_ratio)),
            Image.Resampling.LANCZOS,
        )
        x = (target_w - fg.width) // 2
        y = 310 + ((avail_h - fg.height) // 2)
        bg.paste(fg, (x, y))

        # 4. วาดแถบพาดหัวข่าวภาษาไทยด้านบนจอ
        bg = draw_top_headline_banner(bg, topic)
        bg.save(out_path, "JPEG", quality=88)


# ---------------------------------------------------------------------------
# Audio Helpers
# ---------------------------------------------------------------------------
async def generate_tts_audio(text: str, voice: str, rate: str, out_mp3: Path):
    clean_text = " ".join(text.strip().split())
    if not clean_text:
        clean_text = "ติดตามสรุปข่าวและมุมมองตลาดคริปโตประจำวัน"

    out_mp3.unlink(missing_ok=True)

    try:
        communicate = edge_tts.Communicate(clean_text, voice=voice, rate=rate)
        await asyncio.wait_for(communicate.save(str(out_mp3)), timeout=TTS_TIMEOUT)
        if out_mp3.exists() and out_mp3.stat().st_size > 1024:
            return
        raise RuntimeError("edge_tts output empty")
    except Exception as e:
        print(f"[TTS] edge_tts failed ({e}), falling back to gTTS...")
        out_mp3.unlink(missing_ok=True)

    def _run_gtts():
        tts = gTTS(text=clean_text, lang="th")
        tts.save(str(out_mp3))

    await asyncio.to_thread(_run_gtts)

    if not out_mp3.exists() or out_mp3.stat().st_size == 0:
        raise RuntimeError("ทั้ง edge_tts และ gTTS ไม่สามารถสร้างไฟล์เสียงได้")


def run_cmd(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, check=True, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError:
        raise RuntimeError(f"ไม่พบโปรแกรม '{cmd[0]}' ใน server")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd[0]} timeout หลัง {timeout}s")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"{cmd[0]} failed: {(e.stderr or '')[-800:]}")


def get_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = run_cmd(cmd, timeout=30)
    return max(2.0, float(res.stdout.strip()))


# ---------------------------------------------------------------------------
# Video Helpers
# ---------------------------------------------------------------------------
def render_scene_clip(img_path: Path, audio_path: Path, out_mp4: Path, duration: float):
    total_frames = int(duration * FPS) + 12
    vf = (
        "scale=792:1408,"
        f"zoompan=z='min(zoom+0.0008,1.10)':d={total_frames}"
        ":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":s=720x1280:fps={FPS}"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-threads", "1",
        "-loop", "1",
        "-i", str(img_path),
        "-i", str(audio_path),
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-tune", "stillimage",
        "-c:a", "aac",
        "-b:a", "96k",
        "-pix_fmt", "yuv420p",
        "-shortest",
        str(out_mp4),
    ]
    run_cmd(cmd, timeout=FFMPEG_TIMEOUT)


def cleanup_dir(path_str: str):
    if path_str and os.path.exists(path_str):
        shutil.rmtree(path_str, ignore_errors=True)


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.post("/v1/video/multiscene")
async def create_multiscene_video(req: MultisceneRequest):
    async with RENDER_SEM:
        job_id = str(uuid.uuid4())
        temp_dir = Path(tempfile.mkdtemp(prefix=f"reels_{job_id[:8]}_"))

        raw_urls = [
            u
            for u in [
                req.scene1_image_url,
                req.scene2_image_url,
                req.scene3_image_url,
                req.scene4_image_url,
                req.news_image_url,
            ]
            if u and u.startswith("http")
        ]
        is_single_image = len(set(raw_urls)) == 1

        scenes = [
            (req.scene1_text, req.scene1_image_url, req.scene1_prompt),
            (req.scene2_text, req.scene2_image_url, req.scene2_prompt),
            (req.scene3_text, req.scene3_image_url, req.scene3_prompt),
            (req.scene4_text, req.scene4_image_url, req.scene4_prompt),
        ]

        segment_paths: list[Path] = []
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }

        try:
            async with httpx.AsyncClient(headers=headers) as client:
                for idx, (text, scene_url, prompt) in enumerate(scenes, start=1):
                    if not text or not text.strip():
                        continue

                    audio_mp3 = temp_dir / f"audio_{idx}.mp3"
                    raw_img = temp_dir / f"raw_{idx}.jpg"
                    ready_img = temp_dir / f"ready_{idx}.jpg"
                    seg_mp4 = temp_dir / f"seg_{idx}.mp4"

                    # 1. สร้างเสียงพากย์
                    await generate_tts_audio(
                        text,
                        req.voice or "th-TH-NiwatNeural",
                        req.rate or "+8%",
                        audio_mp3,
                    )
                    duration = get_audio_duration(audio_mp3)

                    # 2. โหลดรูปข่าวจริง -> สำรองรูปข่าวหลัก -> สำรอง Pixabay -> การ์ดสีเข้ม
                    got_img = False
                    for candidate in [scene_url, req.news_image_url]:
                        if await download_image(client, candidate or "", raw_img):
                            got_img = True
                            break

                    if not got_img:
                        got_img = await download_pixabay_fallback(
                            client, prompt or "", raw_img, idx
                        )
                        is_single_image = False

                    if not got_img:
                        create_fallback_card(raw_img)

                    # 3. จัดเฟรม 9:16 + พื้นหลังเบลอ + แถบพาดหัวข่าวภาษาไทยด้านบน
                    format_vertical_9_16(
                        raw_img,
                        ready_img,
                        topic=req.topic or "",
                        scene_idx=idx,
                        is_single_image=is_single_image,
                    )

                    # 4. เรนเดอร์ฉากพร้อมเอฟเฟกต์ซูมช้าๆ
                    await asyncio.to_thread(
                        render_scene_clip, ready_img, audio_mp3, seg_mp4, duration
                    )
                    segment_paths.append(seg_mp4)

                    raw_img.unlink(missing_ok=True)
                    ready_img.unlink(missing_ok=True)
                    audio_mp3.unlink(missing_ok=True)
                    gc.collect()

            if not segment_paths:
                raise HTTPException(status_code=400, detail="ไม่มีข้อความสำหรับสร้างฉาก")

            list_txt = temp_dir / "concat.txt"
            list_txt.write_text(
                "\n".join(f"file '{p}'" for p in segment_paths), encoding="utf-8"
            )

            final_mp4 = temp_dir / "final_reels.mp4"
            concat_cmd = [
                "ffmpeg",
                "-y",
                "-threads", "1",
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_txt),
                "-c", "copy",
                str(final_mp4),
            ]
            await asyncio.to_thread(run_cmd, concat_cmd, FFMPEG_TIMEOUT)

            # ลบ temp dir หลังส่งไฟล์เสร็จ (ผูกกับ response โดยตรง)
            return FileResponse(
                path=str(final_mp4),
                media_type="video/mp4",
                filename=f"btc_reels_{job_id[:8]}.mp4",
                background=BackgroundTask(cleanup_dir, str(temp_dir)),
            )

        except HTTPException:
            cleanup_dir(str(temp_dir))
            raise
        except Exception as e:
            cleanup_dir(str(temp_dir))
            raise HTTPException(status_code=500, detail=str(e))
