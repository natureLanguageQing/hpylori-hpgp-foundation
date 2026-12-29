#!/usr/bin/env python3
"""Automated 1080p technical showcase video + 16:9 / 9:16 cover renderer for 贝能达医养康研究院.

Runs on GitHub Actions (ubuntu-latest with ffmpeg + fonts-noto-cjk + edge-tts + Pillow):
  1. Synthesizes crisp Chinese voiceover per scene via Microsoft Edge TTS (`zh-CN-YunjianNeural`).
  2. Generates sentence-synced SRT subtitles (`subtitles.srt`).
  3. Renders 1920x1080 publication-grade slide frames embedding docs/figures/fig1..fig6.png
     with institutional branding (贝能达医养康研究院), progress bar, and clean burned captions.
  4. Encodes per-scene clips with smooth fade-in/out and concatenates into 1080p H.264/AAC MP4.
  5. Renders 1920x1080 (16:9 with 4:3 safe zone) and 1080x1920 (9:16 with 3:4 safe zone) covers.
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs/figures"
OUT_DIR = REPO_ROOT / "outputs/video"

INSTITUTE = "贝能达医养康研究院"
REPO_URL_SHORT = "github.com/natureLanguageQing/hpylori-hpgp-foundation"

# Candidate Noto CJK font paths on Ubuntu (fonts-noto-cjk) and macOS fallback
FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
FONT_REG_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def pick_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size, index=2)  # SC index in Noto TTC if present
            except Exception:
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


@dataclass
class Scene:
    id: str
    chapter: str
    title: str
    subtitle: str
    bullets: list[str]
    figure: str | None
    highlight_badge: str
    narration: list[str]  # List of sentences for synced per-sentence captions


SCENES: list[Scene] = [
    Scene(
        id="01_hook",
        chapter="01 / 07  问题引入",
        title="0.934 AUROC 的胃癌基因组 AI，为什么跨大洲会崩塌？",
        subtitle="幽门螺杆菌基因组基础模型与跨大洲 OOD 泛化全链路实证",
        bullets=[
            "随机 5 折 AUROC 达 0.934，换一个大洲直接跌至 0.468–0.548",
            "亚洲最差域仅 0.330，甚至低于仅用年龄+性别的 0.655",
            "6 轮云端迭代：ProkBERT-mini → 稀疏机制融合 → ESM-2-35M 破局 0.712",
            "全部代码、数据流程与 6 张高清图 MIT 协议开源，零显卡一键复现",
        ],
        figure="fig1_ood_collapse.png",
        highlight_badge="跨大洲 OOD 崩塌实证",
        narration=[
            "大家好，这里是贝能达医养康研究院。",
            "近两年，用机器学习结合幽门螺杆菌基因组预测胃癌风险，在顶刊上经常能看到零点九三甚至零点九五的 AUROC。",
            "但当我们真正把这套五百三十维特征模型放到跨大洲外推测试时，它的表现直接从零点九三四断崖跌到零点五四八，亚洲测试集甚至跌到零点三三零。",
            "今天我们把研究院开源的六轮实验完整复盘：遇到了什么坑、发现了什么现象、如何从传统表格进化到原核 DNA 基础模型，再用蛋白语言模型 ESM-2 把跨大洲宏平均推破零点七一二。",
        ],
    ),
    Scene(
        id="02_m0_audit",
        chapter="02 / 07  M0 数据审计",
        title="动手前先做标签审计：避免在无标签数据上白干两周",
        subtitle="Zenodo API 与 NCBI PRJNA529500 全量 1,240 BioSample 实测核查",
        bullets=[
            "HpGP Phase 1 压缩包总计 3.34 GB（1,012 完整株 + 255 参考株）",
            "API 审计实测：Phase 1 公开表与对应 NCBI BioSample 疾病标签 = 0 / 1,012",
            "架构解耦：HpGP 负责无监督/毒力亚型基准，外部接入 1,362 株真实胃癌队列",
            "全流程迁移至 GitHub Actions 云端运行，零本机负载、全程可溯源",
        ],
        figure=None,
        highlight_badge="M0 · Phase 1 标签 = 0/1,012",
        narration=[
            "很多生信 AI 项目第一步最容易踩的坑，就是看到大数据集直接下载。",
            "我们一开始瞄准全球幽门螺杆菌基因组计划 HpGP Phase 1，压缩包足足三点三四 GB。",
            "但我们在下载前先写了 API 审计脚本，逐条核查了 NCBI 的全部一千两百四十个 BioSample，结果证实：Phase 1 公开元数据里，胃癌疾病结局标签竟然是零例。",
            "于是我们果断采用双阶段解耦架构，接入公开完整标注的一千三百六十二株真实胃癌队列，核实直接 ID 重叠为零，并把全部实验搬到 GitHub Actions 云端运行。",
        ],
    ),
    Scene(
        id="03_m1_m2",
        chapter="03 / 07  M1 & M2 坍塌诊断",
        title="为什么 5 类域泛化与对抗网络全线失效？",
        subtitle="定位地理谱系“辛普森悖论”捷径，意外发现 8-oxoG 氧化 DNA 损伤信号",
        bullets=[
            "跨库验证（EnteroBase ↔ NCBI）仍达 0.785 → 非数据库批次，而是谱系捷径",
            "RankNorm / 不变特征筛选 / GroupDRO / DANN-GRL 全部 ≤ 0.536，无法救场",
            "捷径真凶：missense_variant 大洲 ANOVA F = 710.8，大洲内效应接近 0",
            "意外金矿：G>T (F=0.9, d=+0.515) 与 C>A (F=1.8, d=+0.467) 四大洲 100% 同向",
        ],
        figure="fig1_ood_collapse.png",
        highlight_badge="M2 · 发现 8-oxoG 氧化损伤谱",
        narration=[
            "在一千三百六十二株真实队列上，跨数据库互测依然能保住零点七八五，说明崩塌并非数据库批次，而是地理谱系捷径。",
            "我们在 M2 尝试了五类主流域泛化和去混淆架构，包括 RankNorm、不变特征筛选、GroupDRO 以及 PyTorch 梯度反转对抗网络，结果全部失效，最高只有零点五三六。",
            "通过大洲间 ANOVA F 检验，我们抓出了典型的辛普森悖论：排名第一的错义变异大洲 F 值高达七百一十点八，大洲内部几乎没有区分力。",
            "但我们意外挖出了两个低混淆、且在四大洲百分之百同向升高的信号：G 到 T 与 C 到 A 颠换——这正是慢性胃炎氧化应激诱导的 8-oxoG DNA 损伤突变谱。",
        ],
    ),
    Scene(
        id="04_m3_mutspec",
        chapter="04 / 07  M3 进化先验",
        title="一行除法反杀 530 维黑盒：归一化突变谱剥离进化距离混淆",
        subtitle="12 类单碱基替换比例 + 8-oxoG 占比 + Ti/Tv + Indel/SNP",
        bullets=[
            "数学物理归一化：将 12 类替换计数除以总替换数，消去参考株进化距离因子",
            "8-oxoG 占比在亚洲、欧洲、拉美、北美 4 个大洲 100% 同向升高",
            "仅 26 维（突变谱 + 11 毒力）纯细菌 Macro AUROC：0.550 → 0.649（+0.099）",
            "17 维（突变谱 + 年龄性别）LOCO 达 0.644 / Macro 0.663 / 最差大洲 0.599",
        ],
        figure="fig3_model_progression_loco.png",
        highlight_badge="M3 · 26 维反超 530 维",
        narration=[
            "这个发现直接指明了 M3 的优化方向：原始特征被地理谱系绑架，是因为绝对变异计数里混进了菌株到参考基因组的进化距离。",
            "我们在 M3 只做了一行物理归一化：把十二类单碱基替换计数除以该菌株的总替换数，构造出十五维谱系不变的氧化突变谱。",
            "结果立竿见影：8-oxoG 占比在四大洲全部一致升高；仅用二十六维特征，不到原表二十分之一的维度，就把纯细菌跨大洲宏平均从零点五五零拉到了零点六四九。",
            "但宏观突变谱仍缺少具体功能基因上的序列语义，下一步必须让基础模型直接读取原始基因序列。",
        ],
    ),
    Scene(
        id="05_m4_m5",
        chapter="05 / 07  M4b & M5 靶向 DNA FM",
        title="原核 DNA 基础模型 ProkBERT-mini 逐基因归因：单基因 hopQII 逆袭",
        subtitle="553 株真实 NCBI 基因组 × 16 个毒力与氧化修复基因（8,173 条序列）",
        bullets=[
            "单基因 LOCO 排名：#1 hopQII (0.592, 四大洲全 >0.575)、#2 hopQI (0.552)、#3 mutY (0.511)",
            "16 位点盲目拼接反而掉至 0.512 —— 13 个谱系噪声基因稀释了真信号",
            "严格嵌套折内 Inner-LOCO 在 4/4 个大洲折 100% 自动选出 hopQII 第一名",
            "稀疏机制融合（HopQ + MutY + 突变谱 + 年龄性别）：LOCO 0.682 / 最差大洲 0.615",
        ],
        figure="fig2_perlocus_prokbert_ranking.png",
        highlight_badge="M4b/M5 · 锁定 HopQ–CEACAM 轴",
        narration=[
            "在 M4b，我们在云端下载了全部五百五十三株真实 NCBI 幽门螺杆菌基因组，用 blastn 提取出十六个毒力与氧化修复基因，共八千一百七十三条真实序列，输入原核 DNA 基础模型 ProkBERT-mini。",
            "我们很快发现，十六个基因直接拼接反而掉点。单基因独立归因瞬间揭开了谜底：排名第一和第二的 hopQII 与 hopQI，正是结合人体 CEACAM 受体、介导 CagA 注入胃上皮细胞的门控钥匙；第三名则是专门修复 8-oxoG 损伤的 mutY 酶。",
            "在 M5，严格嵌套折内交叉验证在四个大洲折百分之百全部自动选出 hopQII 第一名，彻底排除了数据泄漏。",
            "剔除十三个噪声基因后，稀疏机制融合将跨大洲 Overall AUROC 推到零点六八二，最差大洲拉升至零点六一五。",
        ],
    ),
    Scene(
        id="06_m6_esm2",
        chapter="06 / 07  M6 跨范式破局",
        title="蛋白语言模型 ESM-2-35M 6/6 全胜 DNA FM：剥离同义谱系漂移",
        subtitle="DNA 密码子第 3 位同义突变只记录地理迁徙，翻译为氨基酸后跨洲泛化全面跃升",
        bullets=[
            "6/6 基因无一例外全胜 ProkBERT：vacAs1m1 +0.098、cagA +0.079、hopQI +0.034",
            "纯 3 蛋白零人口学（hopQII/hopQI/mutY）：LOCO 0.626 / AUPRC 0.453 / Macro 0.659",
            "esm2_mutspec_demo：Overall 0.681 / AUPRC 0.486 / Macro 0.702 / Worst 0.637 (+0.387)",
            "DNA + 蛋白混合融合（RF）：Macro 突破 0.712，校准误差 ECE 仅 0.085",
        ],
        figure="fig6_m6_dna_vs_protein_fm.png",
        highlight_badge="M6 · Macro 0.712 / Worst 0.637",
        narration=[
            "最后我们追问了一个核心问题：为什么经典基因 cagA 和 vacA 用 DNA 基础模型编码时，跨大洲效果依然不理想？",
            "回到分子生物学第一性原理：DNA 密码子第三位存在大量同义突变，它们不改变蛋白功能，却忠实记录了细菌的地理迁徙史。",
            "于是在 M6，我们把六个核心基因翻译成氨基酸序列，换用蛋白语言模型 ESM-2-35M 重新编码。结果令人震撼：ESM-2 在全部六个基因上六比零全胜 DNA 基础模型，vacA 和 cagA 分别暴涨零点零九八和零点零七九！",
            "仅靠三个蛋白不加任何年龄信息，就拿到零点六二六的跨大洲 AUROC；融合氧化突变谱后，最差大洲跃升至零点六三七，比最初五百三十维表累计提升零点三八七，混合融合宏平均更是突破零点七一二！",
        ],
    ),
    Scene(
        id="07_outro",
        chapter="07 / 07  开源复现与致谢",
        title="MIT 协议全面开源：零显卡一键复现 M1–M6 全链路",
        subtitle="Fork 仓库 → 开启 GitHub Actions → 网页点击 Run workflow 即可复现全部图表",
        bullets=[
            "全套进化图谱：0.468 坍塌 → 0.569 突变谱 → 0.626 纯蛋白 → 0.682/0.712 混合融合",
            "METHODOLOGY_AND_STORY.md：完整 6 轮科研推理闭环与架构演进复盘",
            "TUTORIAL.md：零配置网页复现路线 + 本地/OpenI 命令行排错手册",
            "开源地址：github.com/natureLanguageQing/hpylori-hpgp-foundation",
        ],
        figure="fig4_m5_sparse_fusion_finale.png",
        highlight_badge="贝能达医养康研究院 · MIT 开源",
        narration=[
            "回顾整个过程，从随机划分的零点九三四泡沫，到跨大洲零点四六八坍塌，再到借助进化先验、位点归因与蛋白语言模型把最差大洲拉到零点六三七、宏平均突破零点七一二。",
            "每一步架构升级都没有玄学调参，全部来自对误差的诚实诊断和对生物学机制的回归。",
            "目前本项目已由贝能达医养康研究院以 MIT 协议全面开源，仓库内附完整科研复盘文档、手把手复现教程和全套 GitHub Actions 工作流，零显卡即可在网页一键复现全部结果。",
            "欢迎科研同行与开发者 Star、Fork 并迁移至更多病原体与转化医学课题。这里是贝能达医养康研究院，我们下期技术分享再见。",
        ],
    ),
]


def draw_gradient_bg(w: int, h: int) -> Image.Image:
    """Create a sleek deep-navy gradient background with subtle cyan/indigo accent glow."""
    img = Image.new("RGB", (w, h), (11, 18, 32))
    px = img.load()
    for y in range(h):
        t = y / max(h - 1, 1)
        r = int(11 + 8 * t)
        g = int(18 + 14 * t)
        b = int(32 + 24 * t)
        for x in range(w):
            px[x, y] = (r, g, b)
    # Subtle top accent bar
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 6], fill=(56, 189, 248))
    return img


def wrap_cjk(text: str, max_chars: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    width = 0.0
    for ch in text:
        w = 0.55 if ord(ch) < 128 else 1.0
        if width + w > max_chars and cur:
            lines.append(cur)
            cur = ch
            width = w
        else:
            cur += ch
            width += w
    if cur:
        lines.append(cur)
    return lines


def render_slide_image(
    scene: Scene,
    caption_text: str,
    scene_idx: int,
    total_scenes: int,
    out_path: Path,
) -> None:
    W, H = 1920, 1080
    img = draw_gradient_bg(W, H)
    draw = ImageDraw.Draw(img)

    f_brand = pick_font(FONT_BOLD_CANDIDATES, 26)
    f_chap = pick_font(FONT_REG_CANDIDATES, 24)
    f_title = pick_font(FONT_BOLD_CANDIDATES, 44)
    f_sub = pick_font(FONT_REG_CANDIDATES, 26)
    f_badge = pick_font(FONT_BOLD_CANDIDATES, 22)
    f_bullet = pick_font(FONT_REG_CANDIDATES, 25)
    f_cap = pick_font(FONT_BOLD_CANDIDATES, 30)

    # Top header bar
    draw.rectangle([0, 6, W, 74], fill=(15, 23, 42))
    draw.text((64, 24), f"{INSTITUTE}  |  开源科研技术分享", font=f_brand, fill=(226, 232, 240))
    # Chapter pill on right
    chap_w = int(draw.textlength(scene.chapter, font=f_chap)) + 40
    draw.rounded_rectangle([W - 64 - chap_w, 18, W - 64, 62], radius=18, fill=(30, 58, 138))
    draw.text((W - 64 - chap_w + 20, 26), scene.chapter, font=f_chap, fill=(191, 219, 254))

    # Progress bar under header
    prog_w = int(W * (scene_idx + 1) / total_scenes)
    draw.rectangle([0, 74, W, 79], fill=(30, 41, 59))
    draw.rectangle([0, 74, prog_w, 79], fill=(56, 189, 248))

    # Title & subtitle
    title_lines = wrap_cjk(scene.title, 38)
    y_cur = 104
    for tl in title_lines[:2]:
        draw.text((64, y_cur), tl, font=f_title, fill=(248, 250, 252))
        y_cur += 58
    draw.text((64, y_cur + 2), scene.subtitle, font=f_sub, fill=(148, 163, 184))

    # Highlight badge
    badge_w = int(draw.textlength(scene.highlight_badge, font=f_badge)) + 34
    draw.rounded_rectangle([W - 64 - badge_w, 108, W - 64, 150], radius=12, fill=(16, 185, 129))
    draw.text((W - 64 - badge_w + 17, 116), scene.highlight_badge, font=f_badge, fill=(6, 78, 59))

    content_top = y_cur + 56
    content_bottom = H - 152  # Reserve clean bottom area for burned subtitles

    has_fig = scene.figure is not None and (FIG_DIR / scene.figure).exists()

    if has_fig:
        # Split layout: Left bullets (44%), Right white rounded card with 300 DPI figure (54%)
        left_x, left_w = 64, 780
        draw.rounded_rectangle(
            [left_x, content_top, left_x + left_w, content_bottom],
            radius=20,
            fill=(20, 30, 52),
            outline=(51, 65, 85),
            width=2,
        )
        by = content_top + 36
        for b in scene.bullets:
            draw.ellipse([left_x + 28, by + 11, left_x + 40, by + 23], fill=(56, 189, 248))
            blines = wrap_cjk(b, 26)
            for bl in blines:
                draw.text((left_x + 56, by), bl, font=f_bullet, fill=(226, 232, 240))
                by += 38
            by += 22

        # Right figure card
        right_x = left_x + left_w + 36
        right_w = W - 64 - right_x
        draw.rounded_rectangle(
            [right_x, content_top, right_x + right_w, content_bottom],
            radius=20,
            fill=(255, 255, 255),
        )
        fig_img = Image.open(FIG_DIR / scene.figure).convert("RGB")
        pad = 18
        avail_w = right_w - 2 * pad
        avail_h = (content_bottom - content_top) - 2 * pad
        scale = min(avail_w / fig_img.width, avail_h / fig_img.height)
        nw, nh = int(fig_img.width * scale), int(fig_img.height * scale)
        fig_resized = fig_img.resize((nw, nh), Image.Resampling.LANCZOS)
        fx = right_x + (right_w - nw) // 2
        fy = content_top + ((content_bottom - content_top) - nh) // 2
        img.paste(fig_resized, (fx, fy))
    else:
        # Full-width structured card layout (e.g., M0 audit)
        card_x, card_w = 64, W - 128
        draw.rounded_rectangle(
            [card_x, content_top, card_x + card_w, content_bottom],
            radius=24,
            fill=(20, 30, 52),
            outline=(56, 189, 248),
            width=2,
        )
        # Key KPI strip at top of card
        kpis = [
            ("HpGP Phase 1", "1,012 完整株 / 3.34 GB", (56, 189, 248)),
            ("Phase 1 胃癌标签", "0 / 1,012 (实测缺失)", (251, 113, 133)),
            ("外部标注队列", "1,362 株 (GC 415)", (52, 211, 153)),
            ("云端算力架构", "GitHub Actions 零负载", (167, 139, 250)),
        ]
        kw = (card_w - 120) // 4
        f_kl = pick_font(FONT_REG_CANDIDATES, 22)
        f_kv = pick_font(FONT_BOLD_CANDIDATES, 28)
        for i, (kl, kv, col) in enumerate(kpis):
            kx = card_x + 36 + i * (kw + 16)
            ky = content_top + 32
            draw.rounded_rectangle([kx, ky, kx + kw, ky + 124], radius=16, fill=(15, 23, 42), outline=col, width=2)
            draw.text((kx + 20, ky + 18), kl, font=f_kl, fill=(148, 163, 184))
            draw.text((kx + 20, ky + 62), kv, font=f_kv, fill=col)

        by = content_top + 196
        for b in scene.bullets:
            draw.ellipse([card_x + 48, by + 11, card_x + 62, by + 25], fill=(56, 189, 248))
            draw.text((card_x + 82, by), b, font=pick_font(FONT_REG_CANDIDATES, 28), fill=(226, 232, 240))
            by += 72

    # Bottom caption pill (clean, crisp, never overlaps content)
    cap_lines = wrap_cjk(caption_text, 44)[:2]
    box_h = 46 + len(cap_lines) * 42
    box_y = H - box_h - 24
    draw.rounded_rectangle([120, box_y, W - 120, H - 24], radius=18, fill=(9, 13, 24), outline=(51, 65, 85), width=2)
    cy = box_y + 20
    for cl in cap_lines:
        tw = draw.textlength(cl, font=f_cap)
        draw.text(((W - tw) / 2, cy), cl, font=f_cap, fill=(248, 250, 252))
        cy += 42

    img.save(out_path, "PNG")


def render_covers(out_dir: Path) -> None:
    """Render both 16:9 (1920x1080, 4:3 safe-zone verified) and 9:16 (1080x1920, 3:4 safe-zone verified) covers."""
    # --- 1. 16:9 Cover (1920x1080; keep ALL core text inside x=[260, 1660] for 4:3 Bilibili crop safety!) ---
    W, H = 1920, 1080
    c16 = draw_gradient_bg(W, H)
    d = ImageDraw.Draw(c16)
    safe_l, safe_r = 270, 1650  # 1380px centered safe zone (< 1440px 4:3 width!)

    f_org = pick_font(FONT_BOLD_CANDIDATES, 32)
    f_big = pick_font(FONT_BOLD_CANDIDATES, 96)
    f_h1 = pick_font(FONT_BOLD_CANDIDATES, 60)
    f_h2 = pick_font(FONT_REG_CANDIDATES, 32)
    f_pill = pick_font(FONT_BOLD_CANDIDATES, 26)

    # Top institute badge (centered inside 4:3 safe zone)
    org_txt = f"{INSTITUTE}  ·  开源科研实战"
    ow = int(d.textlength(org_txt, font=f_org)) + 56
    ox = (W - ow) // 2
    d.rounded_rectangle([ox, 56, ox + ow, 118], radius=30, fill=(30, 58, 138), outline=(56, 189, 248), width=2)
    d.text((ox + 28, 68), org_txt, font=f_org, fill=(224, 242, 254))

    # Punchy hero numbers
    num_txt = "0.934  →  0.468  →  0.712"
    nw = d.textlength(num_txt, font=f_big)
    d.text(((W - nw) / 2, 148), num_txt, font=f_big, fill=(56, 189, 248))

    # Main title (fits comfortably inside 4:3 safe zone!)
    t1 = "幽门螺杆菌基因组 AI 跨大洲破局"
    t1w = d.textlength(t1, font=f_h1)
    d.text(((W - t1w) / 2, 276), t1, font=f_h1, fill=(248, 250, 252))

    t2 = "ProkBERT-mini vs 蛋白语言模型 ESM-2  ·  553 株真实基因组"
    t2w = d.textlength(t2, font=f_h2)
    d.text(((W - t2w) / 2, 360), t2, font=f_h2, fill=(148, 163, 184))

    # Two crisp side-by-side figure cards inside 4:3 safe zone
    card_top, card_bot = 430, 920
    gap = 28
    cw = (safe_r - safe_l - gap) // 2
    for idx, (fname, cap) in enumerate([
        ("fig1_ood_collapse.png", "随机划分 0.934 跨大洲崩塌"),
        ("fig6_m6_dna_vs_protein_fm.png", "ESM-2 6/6 全胜 · Macro 0.712"),
    ]):
        cx = safe_l + idx * (cw + gap)
        d.rounded_rectangle([cx, card_top, cx + cw, card_bot], radius=20, fill=(255, 255, 255), outline=(56, 189, 248), width=3)
        fimg = Image.open(FIG_DIR / fname).convert("RGB")
        aw, ah = cw - 24, (card_bot - card_top) - 66
        sc = min(aw / fimg.width, ah / fimg.height)
        rw, rh = int(fimg.width * sc), int(fimg.height * sc)
        c16.paste(fimg.resize((rw, rh), Image.Resampling.LANCZOS), (cx + (cw - rw) // 2, card_top + 12 + (ah - rh) // 2))
        cap_w = d.textlength(cap, font=f_pill)
        d.text((cx + (cw - cap_w) / 2, card_bot - 46), cap, font=f_pill, fill=(15, 23, 42))

    # Bottom CTA pill
    cta = "MIT 全开源  ·  GitHub Actions 零显卡一键复现"
    ctaw = int(d.textlength(cta, font=f_pill)) + 52
    d.rounded_rectangle([(W - ctaw) // 2, 954, (W + ctaw) // 2, 1014], radius=24, fill=(16, 185, 129))
    d.text(((W - ctaw) // 2 + 26, 968), cta, font=f_pill, fill=(6, 78, 59))
    c16.save(out_dir / "cover_16x9.png", "PNG")

    # --- 2. 9:16 Vertical Cover (1080x1920; keep core text inside y=[260, 1660] for 3:4 crop safety!) ---
    VW, VH = 1080, 1920
    c9 = draw_gradient_bg(VW, VH)
    dv = ImageDraw.Draw(c9)

    fv_org = pick_font(FONT_BOLD_CANDIDATES, 34)
    fv_big = pick_font(FONT_BOLD_CANDIDATES, 82)
    fv_h1 = pick_font(FONT_BOLD_CANDIDATES, 62)
    fv_h2 = pick_font(FONT_REG_CANDIDATES, 32)
    fv_pill = pick_font(FONT_BOLD_CANDIDATES, 28)

    v_org = f"{INSTITUTE} · 开源科研"
    vow = int(dv.textlength(v_org, font=fv_org)) + 56
    dv.rounded_rectangle([(VW - vow) // 2, 260, (VW + vow) // 2, 330], radius=32, fill=(30, 58, 138), outline=(56, 189, 248), width=2)
    dv.text(((VW - vow) // 2 + 28, 274), v_org, font=fv_org, fill=(224, 242, 254))

    v_num = "0.934 → 0.712"
    vnw = dv.textlength(v_num, font=fv_big)
    dv.text(((VW - vnw) / 2, 378), v_num, font=fv_big, fill=(56, 189, 248))

    for i, line in enumerate(["幽门螺杆菌基因组 AI", "跨大洲 OOD 破局实录"]):
        lw = dv.textlength(line, font=fv_h1)
        dv.text(((VW - lw) / 2, 496 + i * 82), line, font=fv_h1, fill=(248, 250, 252))

    v_sub = "ProkBERT-mini vs ESM-2 · 553 株真实基因组"
    vsw = dv.textlength(v_sub, font=fv_h2)
    dv.text(((VW - vsw) / 2, 682), v_sub, font=fv_h2, fill=(148, 163, 184))

    # Featured chart card centered in vertical 3:4 safe zone
    vx, vw, vy1, vy2 = 72, VW - 144, 760, 1440
    dv.rounded_rectangle([vx, vy1, vx + vw, vy2], radius=24, fill=(255, 255, 255), outline=(56, 189, 248), width=4)
    f6 = Image.open(FIG_DIR / "fig6_m6_dna_vs_protein_fm.png").convert("RGB")
    aw, ah = vw - 32, (vy2 - vy1) - 86
    sc = min(aw / f6.width, ah / f6.height)
    rw, rh = int(f6.width * sc), int(f6.height * sc)
    c9.paste(f6.resize((rw, rh), Image.Resampling.LANCZOS), (vx + (vw - rw) // 2, vy1 + 16 + (ah - rh) // 2))
    vcap = "蛋白语言模型 ESM-2 6/6 全胜 · 最差大洲 +0.387"
    vcw = dv.textlength(vcap, font=fv_pill)
    dv.text(((VW - vcw) / 2, vy2 - 58), vcap, font=fv_pill, fill=(15, 23, 42))

    vcta = "MIT 协议全开源 · 零显卡 GitHub 一键复现"
    vctaw = int(dv.textlength(vcta, font=fv_pill)) + 56
    dv.rounded_rectangle([(VW - vctaw) // 2, 1500, (VW + vctaw) // 2, 1574], radius=30, fill=(16, 185, 129))
    dv.text(((VW - vctaw) // 2 + 28, 1518), vcta, font=fv_pill, fill=(6, 78, 59))
    c9.save(out_dir / "cover_9x16.png", "PNG")
    print(f"[OK] Saved 16:9 and 9:16 covers in {out_dir}")


def probe_duration(media_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return float(out)


def fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    hh = ms // 3_600_000
    mm = (ms % 3_600_000) // 60_000
    ss = (ms % 60_000) // 1000
    rem = ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{rem:03d}"


async def synth_sentence(text: str, mp3_path: Path, voice: str = "zh-CN-YunjianNeural", rate: str = "+6%") -> None:
    import edge_tts

    for attempt in range(4):
        try:
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
            await comm.save(str(mp3_path))
            if mp3_path.exists() and mp3_path.stat().st_size > 500:
                return
        except Exception as exc:
            print(f"[WARN] edge-tts attempt {attempt + 1} failed ({exc}); retrying ...")
            await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed TTS synthesis for: {text[:40]}")


async def build_all() -> None:
    work = OUT_DIR / "tmp_build"
    work.mkdir(parents=True, exist_ok=True)

    render_covers(OUT_DIR)

    clip_paths: list[Path] = []
    srt_entries: list[str] = []
    srt_idx = 1
    global_t = 0.0

    for si, scene in enumerate(SCENES):
        print(f"\n[SCENE {si + 1}/{len(SCENES)}] {scene.id} ({len(scene.narration)} sentences)")
        for ji, sent in enumerate(scene.narration):
            stem = f"{scene.id}_s{ji:02d}"
            mp3_path = work / f"{stem}.mp3"
            png_path = work / f"{stem}.png"
            clip_path = work / f"{stem}.mp4"

            await synth_sentence(sent, mp3_path)
            dur = probe_duration(mp3_path)
            # Add gentle breathing pause at end of each sentence (0.35s; 0.7s at end of scene)
            pad_s = 0.70 if ji == len(scene.narration) - 1 else 0.35
            total_dur = dur + pad_s

            render_slide_image(scene, sent, si, len(SCENES), png_path)

            # Build video filter with subtle fade-in at scene start & fade-out at scene end
            vf_parts = ["scale=1920:1080", "format=yuv420p"]
            if ji == 0:
                vf_parts.append("fade=t=in:st=0:d=0.35")
            if ji == len(scene.narration) - 1:
                vf_parts.append(f"fade=t=out:st={max(0.1, total_dur - 0.35):.2f}:d=0.35")
            vf = ",".join(vf_parts)

            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-t", f"{total_dur:.3f}", "-i", str(png_path),
                "-i", str(mp3_path),
                "-af", f"apad=pad_dur={pad_s:.3f},aresample=48000",
                "-vf", vf,
                "-r", "30",
                "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-shortest",
                str(clip_path),
            ]
            subprocess.run(cmd, check=True)
            clip_paths.append(clip_path)

            srt_entries.append(
                f"{srt_idx}\n{fmt_srt_time(global_t)} --> {fmt_srt_time(global_t + dur)}\n{sent}\n"
            )
            srt_idx += 1
            global_t += total_dur

    # Concatenate all clips losslessly
    concat_file = work / "concat_list.txt"
    concat_file.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_paths) + "\n", encoding="utf-8")
    final_mp4 = OUT_DIR / "benengda_hpylori_foundation_1080p.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(final_mp4),
        ],
        check=True,
    )

    srt_path = OUT_DIR / "subtitles.srt"
    srt_path.write_text("\n".join(srt_entries), encoding="utf-8")

    final_dur = probe_duration(final_mp4)
    meta = {
        "video": final_mp4.name,
        "duration_sec": round(final_dur, 2),
        "duration_mmss": f"{int(final_dur // 60):02d}:{int(final_dur % 60):02d}",
        "size_mb": round(final_mp4.stat().st_size / 1e6, 2),
        "covers": ["cover_16x9.png", "cover_9x16.png"],
        "subtitles": "subtitles.srt",
        "voice": "zh-CN-YunjianNeural",
        "n_scenes": len(SCENES),
    }
    (OUT_DIR / "render_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Rendered {final_mp4} ({meta['duration_mmss']}, {meta['size_mb']} MB)")


if __name__ == "__main__":
    asyncio.run(build_all())
