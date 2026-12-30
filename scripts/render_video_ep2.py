#!/usr/bin/env python3
"""Automated 1080p Episode 2 (v1.1.0: M7–M10) technical showcase video + 16:9 / 9:16 covers
for 贝能达医养康研究院.

Reuses the slide/TTS/FFmpeg engine from `scripts/render_video.py`, featuring:
  - M7: ESM-2 8M -> 35M -> 150M inverted-U small-sample OOD scaling law (Worst Continent 0.663)
  - M8: Polymorphism-matched heterogeneous-scale fusion (AUPRC 0.497, ECE 0.076) & HopQ saliency (rho=0.677)
  - M9: Zero-shot 3D validation on PDB 6AW2 HopQ-CEACAM1 crystal complex (3.23 A pocket & 2.81 A H-bond motif)
  - M10: 9-page bioRxiv-ready LaTeX preprint PDF & v1.1.0 MIT open-source release
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from render_video import (  # noqa: E402
    FIG_DIR,
    FONT_BOLD_CANDIDATES,
    FONT_REG_CANDIDATES,
    INSTITUTE,
    REPO_URL_SHORT,
    Scene,
    fmt_srt_time,
    draw_gradient_bg,
    pick_font,
    probe_duration,
    render_slide_image,
    synth_sentence,
)

OUT_DIR = REPO_ROOT / "outputs/video_ep2"

EP2_SCENES: list[Scene] = [
    Scene(
        id="01_hook",
        chapter="01 / 05  进阶篇开场",
        title="没看过三维结构，蛋白大模型竟精准锁定 3.23 Å 胃癌结合口袋？",
        subtitle="v1.1.0 进阶实证：ESM-2 倒 U 型缩放定律 × PDB 6AW2 原子级验证",
        bullets=[
            "承接第一期：蛋白语言模型 ESM-2-35M 已实现 6/6 基因全胜 DNA 基础模型",
            "三大进阶追问：参数越大越好吗？异构融合怎么配？模型到底看懂了哪几个残基？",
            "M7–M9 全云端验证：最差大洲升至 0.663、AUPRC 创 0.497、集成 ECE 低至 0.076",
            "M10 同步发布 9 页 bioRxiv 预印本 PDF 与 LaTeX 源码，MIT 协议全开源",
        ],
        figure="fig9_m9_hopq_ceacam1_3d_mapping.png",
        highlight_badge="v1.1.0 · M7–M10 全闭环",
        narration=[
            "大家好，欢迎回到贝能达医养康研究院幽门螺杆菌基因组基础模型系列分享第二期。",
            "在第一期中，我们证明了用蛋白语言模型 ESM-2 剥离同义突变漂移后，能在全部六个核心基因上击败原核 DNA 基础模型。",
            "但科研不会止步于指标提升。今天我们聚焦三个更硬核的问题：第一，在小样本跨大洲场景下，模型参数越大就越好吗？第二，不同蛋白能不能按进化多态性分配不同规模的模型？第三，模型预测胃癌风险时，到底看懂了蛋白质的哪几个氨基酸？",
            "更令人震撼的是，当我们把模型归因结果投射到实验晶体结构 PDB 6AW2 上时，它竟然在零三维结构训练的前提下，直接命中了距人源 CEACAM1 仅三点二三埃的原子级结合口袋。",
        ],
    ),
    Scene(
        id="02_m7_scaling",
        chapter="02 / 05  M7 倒 U 型缩放定律",
        title="ESM-2 8M → 35M → 150M：小样本跨大洲 OOD 的倒 U 型规律",
        subtitle="高多态黏附素吃大模型容量，保守修复酶与多蛋白融合在 35M 达到甜蜜点",
        bullets=[
            "单基因分化：高多态 hopQI 在 150M 创全项目单基因新高 0.630（AUPRC 0.471）",
            "保守氧化修复酶 mutY 与 nth 均在 35M 见顶，升至 150M 反而明显回落",
            "多蛋白 35M 甜蜜点：6 蛋白融合创最差大洲新高 0.663（四大洲全 ≥ 0.663，+0.413）",
            "机制解释：150M 的 640 维在 n≈400 训练折上过拟合大洲内细粒度谱系细节",
        ],
        figure="fig7_m7_esm2_scaling_law.png",
        highlight_badge="M7 · 最差大洲 0.663 (+0.413)",
        narration=[
            "在 M7 实验中，我们在全量五百五十三株 NCBI 基因组的六个核心蛋白上，系统评测了 ESM-2 八兆、三十五兆和一百五十兆三个参数规模。",
            "单基因层面出现了鲜明的生物学分化：高度多态的表面黏附素 hopQI 在一百五十兆规模下持续跃升，创下零点六三零的全项目单基因最高纪录。",
            "但保守的八羟基鸟嘌呤修复酶 mutY 和 nth 却在三十五兆见顶，升到一百五十兆后反而回落。在六蛋白多基因跨大洲融合中，更呈现出清晰的倒 U 型曲线。",
            "三十五兆六蛋白模型创下全项目最高的最差大洲 AUROC 零点六六三，四个大洲历史上首次全部超过零点六六，比五百三十维传统人工表累计提升零点四一三。而均一的一百五十兆模型因为高维表征在小样本上过拟合了谱系细节，反而跌到零点六一四。",
        ],
    ),
    Scene(
        id="03_m8_hetero",
        chapter="03 / 05  M8 异构融合与残基归因",
        title="按蛋白多态性分配模型规模，残基显著性跨四大洲高度一致",
        subtitle="hopQI/vacA 用 150M + 保守酶用 35M + Gradient×Input 氨基酸级可解释性",
        bullets=[
            "纯细菌零人口学新高：poly_matched_3prot_mutspec 达 0.627（四大洲全部 >0.60）",
            "全模型再破两项纪录：AUPRC 刷新至 0.497（北美 0.748）、集成 ECE 压低至 0.076",
            "跨四大洲 48 株均衡残基归因：hopQI (150M) 跨洲 Spearman 相关高达 ρ = 0.677",
            "亚/欧/北美菌株反复独立命中同一保守功能基序 TTINCGGSTN 与 PKNITQPHNL",
        ],
        figure="fig8_m8_hetero_scale_and_residue_saliency.png",
        highlight_badge="M8 · AUPRC 0.497 · ρ = 0.677",
        narration=[
            "既然不同蛋白的最优模型规模不同，我们在 M8 提出了多态性匹配异构融合架构：把一百五十兆大模型专门分配给高多态的 hopQI 和 vacA，把三十五兆分配给保守修复酶和 hopQII。",
            "这一调整立刻刷新三项纪录：不依赖任何年龄性别的纯细菌模型升至零点六二七，四个大洲全部突破零点六零；全模型 AUPRC 创下零点四九七新高，校准软投票集成的校准误差 ECE 压低至零点零七六。",
            "接着，我们将风险探针的权重反传到每一个氨基酸词嵌入上，在跨四大洲均衡抽样的四十八株基因组上计算残基显著性。",
            "结果显示，hopQI 在亚洲、欧洲、北美和拉美四大洲之间的残基显著性 Spearman 相关性高达零点六七七，并在不同大洲的菌株中反复独立锁定了同一段保守基序 TTINCGGSTN。",
        ],
    ),
    Scene(
        id="04_m9_pdb6aw2",
        chapter="04 / 05  M9 三维晶体结构实锤",
        title="PDB 6AW2 三维映射：Top-10 显著残基 8/10 直落 3.23 Å 结合口袋",
        subtitle="零三维结构训练、零宿主蛋白输入，精准复现 HopQ–CEACAM1 原子界面",
        bullets=[
            "比对至实验晶体结构 PDB 6AW2（HopQ-I / 人源 CEACAM1 复合物，90.0% 序列一致）",
            "全蛋白 Top-10 最高显著残基中 8/10（B:237–244, YCPMLIAK）距 CEACAM1 仅 3.23–7.72 Å",
            "较全蛋白 16.9% 的 <8 Å 背景富集 4.7 倍；最高主峰 B:240 M（2.723）距受体仅 3.70 Å",
            "跨洲二硫键环基序 TTINCGGSTN（B:128–137）距人源 CEACAM1 仅 2.81 Å（直接氢键）",
        ],
        figure="fig9_m9_hopq_ceacam1_3d_mapping.png",
        highlight_badge="M9 · 3.23 Å 结合口袋 · 2.81 Å 氢键",
        narration=[
            "为了检验这些高显著氨基酸是不是巧合，我们在 M9 把 hopQI 的残基显著性直接映射到了实验解析的 HopQ 与人源 CEACAM1 晶体复合物 PDB 6AW2 上，局部序列一致性达到百分之九十。",
            "结果令人振奋：全蛋白三百五十三个残基中，距离宿主 CEACAM1 小于八埃的结合界面残基只占百分之十六点九；但模型挑出的前十个最高显著残基中，足足有八个直接落在这个结合口袋内部，富集倍数高达四点七倍。",
            "其中显著性最高的主峰 B:240 甲硫氨酸距离人源 CEACAM1 仅三点七零埃，相邻的 B:243 丙氨酸距离更是近至三点二三埃。而我们在亚欧菌株中反复命中的二硫键环基序 TTINCGGSTN，距离宿主受体只有二点八一埃，属于直接氢键接触。",
            "这意味着，蛋白语言模型全程没有看过任何三维晶体结构，也没有输入宿主蛋白序列，仅凭一维细菌序列与跨大洲临床标签，就零样本精准定位了介导 CagA 致癌注射的原子级结合界面。",
        ],
    ),
    Scene(
        id="05_m10_preprint",
        chapter="05 / 05  M10 预印本与开源发布",
        title="9 页 bioRxiv 预印本 PDF 与 v1.1.0 全开源包正式发布",
        subtitle="贝能达医养康研究院：全流程 GitHub Actions 零显卡复现",
        bullets=[
            "M0–M10 全十轮科研闭环：从 0.934 泡沫揭露到 PDB 6AW2 3.23 Å 原子级结构验证",
            "9 页出版级 bioRxiv 预印本 PDF（含 9 张 300 DPI 图 + 3 张主表 + LaTeX 源码）",
            "GitHub Release v1.1.0 一键直下 PDF、全部高清图集与可复现工作流",
            "欢迎科研同行 Fork、复现与临床队列合作，共同推进转化医学 AI 落地",
        ],
        figure="fig7_m7_esm2_scaling_law.png",
        highlight_badge="MIT 开源 · v1.1.0 预印本直下",
        narration=[
            "目前，我们已将 M0 到 M9 全部十轮实验、九张 300 DPI 高清图与三张主表，自动编译成九页出版级 bioRxiv 预印本 PDF，连同完整 LaTeX 源码与云端工作流，一起发布在 GitHub Release v1.1.0。",
            "所有实验依然严格坚持零本地算力原则，任何研究者只需 Fork 仓库，在 GitHub Actions 里点击运行，就能完整复现从跨大洲 OOD 基准到三维晶体结构映射的全部结果。",
            "感谢收看贝能达医养康研究院的技术分享，预印本 PDF 与仓库链接已放在简介与评论区，欢迎同行交流与合作，我们下期再见。",
        ],
    ),
]


def render_ep2_covers(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 16:9 Cover (1920x1080) with 4:3 center safe zone
    W, H = 1920, 1080
    c16 = draw_gradient_bg(W, H)
    d = ImageDraw.Draw(c16)
    f_badge = pick_font(FONT_BOLD_CANDIDATES, 32)
    f_big = pick_font(FONT_BOLD_CANDIDATES, 70)
    f_med = pick_font(FONT_BOLD_CANDIDATES, 40)
    f_sub = pick_font(FONT_REG_CANDIDATES, 28)

    badge_txt = f"{INSTITUTE}  ·  v1.1.0 进阶篇（M7–M10）"
    bw = int(d.textlength(badge_txt, font=f_badge)) + 64
    d.rounded_rectangle([(W - bw) // 2, 46, (W + bw) // 2, 110], radius=30, fill=(14, 165, 233))
    d.text(((W - bw) // 2 + 32, 58), badge_txt, font=f_badge, fill=(255, 255, 255))

    t1 = "零样本锁定 3.23 Å 胃癌结合口袋！"
    t1w = d.textlength(t1, font=f_big)
    d.text(((W - t1w) / 2, 134), t1, font=f_big, fill=(255, 255, 255))

    t2 = "ESM-2 倒 U 型缩放定律 · 最差大洲 0.663 · PDB 6AW2 实锤"
    t2w = d.textlength(t2, font=f_med)
    d.text(((W - t2w) / 2, 224), t2, font=f_med, fill=(250, 204, 21))

    # Central card inside 4:3 safe zone (x in 260..1660)
    cx1, cy1, cx2, cy2 = 270, 300, 1650, 960
    d.rounded_rectangle([cx1, cy1, cx2, cy2], radius=24, fill=(255, 255, 255), outline=(56, 189, 248), width=4)
    f9 = Image.open(FIG_DIR / "fig9_m9_hopq_ceacam1_3d_mapping.png").convert("RGB")
    aw, ah = (cx2 - cx1) - 40, (cy2 - cy1) - 96
    sc = min(aw / f9.width, ah / f9.height)
    rw, rh = int(f9.width * sc), int(f9.height * sc)
    c16.paste(f9.resize((rw, rh), Image.Resampling.LANCZOS), (cx1 + (cx2 - cx1 - rw) // 2, cy1 + 16 + (ah - rh) // 2))
    cap = "HopQ-I / CEACAM1 晶体复合物 (PDB 6AW2)：Top-10 显著残基 8/10 直落结合界面"
    cw = d.textlength(cap, font=f_sub)
    d.text(((W - cw) / 2, cy2 - 64), cap, font=f_sub, fill=(15, 23, 42))

    foot = f"9 页 bioRxiv 预印本 PDF + MIT 全开源  |  {REPO_URL_SHORT}"
    fw = d.textlength(foot, font=f_sub)
    d.text(((W - fw) / 2, H - 72), foot, font=f_sub, fill=(148, 163, 184))
    c16.save(out_dir / "cover_ep2_16x9.png", "PNG")

    # 2) 9:16 Vertical Cover (1080x1920)
    VW, VH = 1080, 1920
    c9 = draw_gradient_bg(VW, VH)
    dv = ImageDraw.Draw(c9)
    fv_pill = pick_font(FONT_BOLD_CANDIDATES, 32)
    fv_h1 = pick_font(FONT_BOLD_CANDIDATES, 66)
    fv_h2 = pick_font(FONT_BOLD_CANDIDATES, 40)

    vp = f"{INSTITUTE} · v1.1.0 进阶篇"
    vpw = int(dv.textlength(vp, font=fv_pill)) + 56
    dv.rounded_rectangle([(VW - vpw) // 2, 270, (VW + vpw) // 2, 342], radius=32, fill=(14, 165, 233))
    dv.text(((VW - vpw) // 2 + 28, 286), vp, font=fv_pill, fill=(255, 255, 255))

    for yi, (line, col) in enumerate([
        ("零样本锁定 3.23 Å", (255, 255, 255)),
        ("胃癌受体结合口袋", (250, 204, 21)),
    ]):
        lw = dv.textlength(line, font=fv_h1)
        dv.text(((VW - lw) / 2, 388 + yi * 92), line, font=fv_h1, fill=col)

    vsub = "ESM-2 缩放定律 · 最差大洲 0.663 · PDB 6AW2"
    vsw = dv.textlength(vsub, font=fv_h2)
    dv.text(((VW - vsw) / 2, 600), vsub, font=fv_h2, fill=(148, 163, 184))

    vx, vw, vy1, vy2 = 68, VW - 136, 700, 1420
    dv.rounded_rectangle([vx, vy1, vx + vw, vy2], radius=24, fill=(255, 255, 255), outline=(56, 189, 248), width=4)
    aw, ah = vw - 32, (vy2 - vy1) - 86
    sc = min(aw / f9.width, ah / f9.height)
    rw, rh = int(f9.width * sc), int(f9.height * sc)
    c9.paste(f9.resize((rw, rh), Image.Resampling.LANCZOS), (vx + (vw - rw) // 2, vy1 + 16 + (ah - rh) // 2))
    vcap = "Top-10 显著残基 8/10 命中 CEACAM1 界面"
    vcw = dv.textlength(vcap, font=fv_pill)
    dv.text(((VW - vcw) / 2, vy2 - 58), vcap, font=fv_pill, fill=(15, 23, 42))

    vcta = "9 页预印本 PDF + MIT 全开源 · GitHub 直下"
    vctaw = int(dv.textlength(vcta, font=fv_pill)) + 52
    dv.rounded_rectangle([(VW - vctaw) // 2, 1490, (VW + vctaw) // 2, 1564], radius=30, fill=(16, 185, 129))
    dv.text(((VW - vctaw) // 2 + 26, 1508), vcta, font=fv_pill, fill=(6, 78, 59))
    c9.save(out_dir / "cover_ep2_9x16.png", "PNG")
    print(f"[OK] Saved Episode 2 16:9 and 9:16 covers in {out_dir}")


async def build_ep2() -> None:
    work = OUT_DIR / "tmp_build"
    work.mkdir(parents=True, exist_ok=True)
    render_ep2_covers(OUT_DIR)

    clip_paths: list[Path] = []
    srt_entries: list[str] = []
    srt_idx = 1
    global_t = 0.0

    for si, scene in enumerate(EP2_SCENES):
        print(f"\n[EP2 SCENE {si + 1}/{len(EP2_SCENES)}] {scene.id} ({len(scene.narration)} sentences)")
        for ji, sent in enumerate(scene.narration):
            stem = f"{scene.id}_s{ji:02d}"
            mp3_path = work / f"{stem}.mp3"
            png_path = work / f"{stem}.png"
            clip_path = work / f"{stem}.mp4"

            await synth_sentence(sent, mp3_path)
            dur = probe_duration(mp3_path)
            pad_s = 0.70 if ji == len(scene.narration) - 1 else 0.35
            total_dur = dur + pad_s

            render_slide_image(scene, sent, si, len(EP2_SCENES), png_path)

            vf_parts = ["scale=1920:1080", "format=yuv420p"]
            if ji == 0:
                vf_parts.append("fade=t=in:st=0:d=0.35")
            if ji == len(scene.narration) - 1:
                vf_parts.append(f"fade=t=out:st={max(0.1, total_dur - 0.35):.2f}:d=0.35")

            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-t", f"{total_dur:.3f}", "-i", str(png_path),
                "-i", str(mp3_path),
                "-af", f"apad=pad_dur={pad_s:.3f},aresample=48000",
                "-vf", ",".join(vf_parts),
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

    concat_file = work / "concat_list.txt"
    concat_file.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_paths) + "\n", encoding="utf-8")
    final_mp4 = OUT_DIR / "benengda_hpylori_ep2_v110_1080p.mp4"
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

    (OUT_DIR / "subtitles_ep2.srt").write_text("\n".join(srt_entries), encoding="utf-8")
    final_dur = probe_duration(final_mp4)
    meta = {
        "video": final_mp4.name,
        "duration_sec": round(final_dur, 2),
        "duration_mmss": f"{int(final_dur // 60):02d}:{int(final_dur % 60):02d}",
        "size_mb": round(final_mp4.stat().st_size / 1e6, 2),
        "covers": ["cover_ep2_16x9.png", "cover_ep2_9x16.png"],
        "subtitles": "subtitles_ep2.srt",
        "voice": "zh-CN-YunjianNeural",
        "n_scenes": len(EP2_SCENES),
    }
    (OUT_DIR / "render_summary_ep2.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Rendered {final_mp4} ({meta['duration_mmss']}, {meta['size_mb']} MB)")


if __name__ == "__main__":
    asyncio.run(build_ep2())
