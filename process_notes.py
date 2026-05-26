# -*- coding: utf-8 -*-
"""
小红书素材清洗工作流
====================
读取 raw_data.csv，调用 Gemini API 对每行笔记进行分析，
提取 [品类]、[笔记风格]、[核心痛点]、[引流钩子]，
追加四列后另存为 processed_material.csv，完成后弹窗提示。

用法:
  python process_notes.py                          # 处理当前目录下的 raw_data.csv
  python process_notes.py "D:\素材\2025-03"       # 处理指定目录下的 raw_data.csv
"""

import sys
import os
import json
import time
import subprocess

import pandas as pd
from google import genai


# ──────────────────────────────────────────────
# 1. 加载配置
# ──────────────────────────────────────────────
def load_config():
    """从脚本同目录的 config.json 加载配置"""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config


# ──────────────────────────────────────────────
# 2. 初始化 Gemini
# ──────────────────────────────────────────────
def init_gemini(api_key: str, model_name: str):
    """配置并返回 Gemini 客户端实例"""
    client = genai.Client(api_key=api_key)
    return client


# ──────────────────────────────────────────────
# 3. 分析提示词
# ──────────────────────────────────────────────
ANALYSIS_PROMPT = """你是一个小红书内容分析专家。请分析以下小红书笔记内容，严格按 JSON 格式输出，不要输出任何其他内容。

要求提取以下四个字段：
1. "品类"：笔记所属的商品/内容品类（如：女装-吊带、美妆-口红、美食-烘焙等）
2. "笔记风格"：笔记的写作风格（如：种草测评、痛点对比、教程干货、日常分享、情绪共鸣、猎奇盘点等）
3. "核心痛点"：笔记试图解决的受众痛点（用1-2句话概括）
4. "引流钩子"：笔记用于吸引读者互动/关注/购买的钩子手段（如：评论区送福利、限时优惠、免费资料、评论区见等）

请严格按以下 JSON 格式输出（不要加 markdown 代码块标记）：
{{"品类": "...", "笔记风格": "...", "核心痛点": "...", "引流钩子": "..."}}

笔记内容如下：
{note_text}"""


# ──────────────────────────────────────────────
# 4. 调用 Gemini 分析单条笔记（带重试）
# ──────────────────────────────────────────────
def analyze_note(client, model_name: str, note_text: str, max_retries: int = 3) -> dict:
    """调用 Gemini 分析一条笔记，返回解析后的字典，429/500 自动重试"""
    if not note_text or pd.isna(note_text) or str(note_text).strip() == "":
        return {"品类": "", "笔记风格": "", "核心痛点": "", "引流钩子": ""}

    prompt = ANALYSIS_PROMPT.format(note_text=str(note_text)[:3000])
    result = {"品类": "", "笔记风格": "", "核心痛点": "", "引流钩子": ""}

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            text = response.text.strip()

            # 尝试解析 JSON（兼容带或不带 markdown 代码块的情况）
            json_str = text
            if "```json" in text:
                json_str = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                json_str = text.split("```")[1].split("```")[0].strip()

            parsed = json.loads(json_str)
            for key in result:
                if key in parsed:
                    result[key] = str(parsed[key])
            return result  # 成功则直接返回

        except json.JSONDecodeError:
            # JSON 解析失败，记录原始响应供排查（不重试，这是内容问题）
            result["笔记风格"] = f"[解析失败] {text[:50]}"
            return result

        except Exception as e:
            err_msg = str(e)
            is_rate_limit = "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg
            is_server_error = "500" in err_msg or "503" in err_msg

            if (is_rate_limit or is_server_error) and attempt < max_retries:
                wait = 5 * attempt  # 递增等待: 5s, 10s, 15s
                print(f"\r  [限频/服务错误] 第 {attempt} 次重试，等待 {wait}s...    ", end="", flush=True)
                time.sleep(wait)
                continue
            else:
                result["笔记风格"] = f"[错误] {err_msg[:60]}"
                return result

    return result


# ──────────────────────────────────────────────
# 5. 自动检测文本列
# ──────────────────────────────────────────────
def detect_text_column(df: pd.DataFrame, candidates: list) -> str:
    """根据候选列名列表，自动检测 CSV 中的笔记文本列"""
    for col in candidates:
        if col in df.columns:
            return col
    # 兜底：取第一个内容看起来像长文本的列
    for col in df.columns:
        sample = df[col].dropna().head(5)
        if sample.astype(str).str.len().mean() > 20:
            return col
    raise ValueError(f"无法自动检测笔记文本列。CSV 列名: {list(df.columns)}")


# ──────────────────────────────────────────────
# 6. 弹窗提示
# ──────────────────────────────────────────────
def show_popup(title: str, message: str):
    """Windows 弹窗提示"""
    try:
        subprocess.run(
            ["powershell", "-Command",
             "Add-Type -AssemblyName System.Windows.Forms; "
             "[System.Windows.Forms.MessageBox]::Show('" + message.replace("'", "''") + "', '" + title + "')"],
            check=True, capture_output=True, timeout=30
        )
    except Exception:
        print(f"\n{'='*50}")
        print(f"  {title}")
        print(f"  {message}")
        print(f"{'='*50}")


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────
def main():
    # 确定工作目录
    if len(sys.argv) > 1:
        work_dir = sys.argv[1]
    else:
        work_dir = os.path.dirname(os.path.abspath(__file__))

    csv_path = os.path.join(work_dir, "raw_data.csv")
    output_path = os.path.join(work_dir, "processed_material.csv")

    print("=" * 55)
    print("   小红书素材清洗工作流")
    print("=" * 55)

    # 检查文件
    if not os.path.exists(csv_path):
        show_popup("文件未找到", f"在以下路径找不到 raw_data.csv:\n{csv_path}\n\n请确认文件位置后重试。")
        return

    # 加载配置
    config = load_config()
    print(f"[配置] Gemini 模型: {config['model']}")

    # 初始化 Gemini
    print("[初始化] 正在连接 Gemini API...")
    client = init_gemini(config["gemini_api_key"], config["model"])
    print("[初始化] 连接成功!")

    # 读取 CSV（使用 Python 引擎处理中文引号兼容性更好）
    print(f"[读取] {csv_path}")
    try:
        for encoding in ["utf-8", "utf-8-sig", "gbk", "gb18030"]:
            try:
                df = pd.read_csv(csv_path, encoding=encoding, engine="python", on_bad_lines="skip")
                print(f"[读取] 成功，编码: {encoding}，共 {len(df)} 条笔记")
                break
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        else:
            raise ValueError("无法解析 CSV 文件，请检查文件格式")
    except Exception as e:
        show_popup("CSV 读取失败", f"错误: {str(e)}")
        return

    # 检测文本列
    text_col = detect_text_column(df, config.get("text_column_candidates", []))
    print(f"[检测] 笔记文本列: \"{text_col}\"")

    # 新增四列
    new_cols = ["品类", "笔记风格", "核心痛点", "引流钩子"]
    for col in new_cols:
        df[col] = ""

    # 逐行分析
    total = len(df)
    errors = 0
    print(f"\n[分析] 开始处理 {total} 条笔记...")
    print("-" * 55)

    for idx, row in df.iterrows():
        note_text = row[text_col]
        result = analyze_note(client, config["model"], note_text)

        for col in new_cols:
            df.at[idx, col] = result[col]

        # 进度显示
        progress = idx + 1
        if "[错误]" in result.get("笔记风格", "") or "[解析失败]" in result.get("笔记风格", ""):
            errors += 1
            status = "FAIL"
        else:
            status = " OK "

        bar_len = 30
        filled = int(bar_len * progress / total)
        bar = "\u2588" * filled + "\u2591" * (bar_len - filled)
        print(f"\r  [{bar}] {progress}/{total}  {status}  类别: {result['品类'][:15]}", end="", flush=True)

        # 每条间隔 1 秒，降低限频概率
        if progress < total:
            time.sleep(1)

    print("\n" + "-" * 55)

    # 保存结果
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[保存] 已保存到: {output_path}")

    # 汇总
    success_count = total - errors
    summary = (
        f"处理完成!\n\n"
        f"总计: {total} 条笔记\n"
        f"成功: {success_count} 条\n"
        f"失败: {errors} 条\n\n"
        f"输出文件:\n{output_path}"
    )
    print(f"\n[汇总] {summary}")

    # 弹窗提示
    show_popup("小红书素材清洗完成", summary)


if __name__ == "__main__":
    main()
