# -*- coding: utf-8 -*-
"""
小红书素材清洗工作流 — Streamlit 网页版
======================================
支持 Gemini 直连 + 向量引擎中转（OpenAI 兼容格式）
四个维度独立调用，精准提取

启动方式:
  streamlit run app.py
"""

import json
import time
import os
import io

import streamlit as st
import pandas as pd
from openai import OpenAI


# ──────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
NEW_COLS = ["品类", "笔记风格", "核心痛点", "引流钩子"]

# 四个维度各自独立的提示词
PROMPTS = {
    "品类": "你是一位电商类目专家。请读取以下笔记标题和笔记内容，精准识别该产品所属的细分品类（如：数码小风扇、防晒袖套、熬夜修复面霜）。\n要求：输出品类名称，控制在 6 个字以内，不需要输出任何其他解释。\n\n笔记标题：{title}\n笔记内容：{content}",

    "笔记风格": '你是一位资深小红书内容运营。请分析以下笔记内容，判断其最接近以下哪种风格，并仅输出风格名称：\n\n闺蜜安利体（多用\u201c真情实感、亲测、无限回购\u201d）\n打工人吐槽体（多用\u201c无语子、栓Q、避坑、救命\u201d）\n专业评测体（多用数据、成分、红黑榜）\n沉浸式开箱体（强调体验、视觉、过程）\n痛点逆向营销体（开头反常识、先抑后扬）\n若不符合上述风格，请输出\u2018其他\u2019。\n\n笔记内容：{content}',

    "核心痛点": "你是一位敏锐的用户研究员。请阅读以下笔记内容，提炼出博主解决的 1 个最核心的用户痛点或使用场景（例如：办公室没空调、学车防晒需求）。\n要求：精准精炼，字数控制在 15 个字以内，直接输出核心痛点，不要输出解释。\n\n笔记内容：{content}",

    "引流钩子": "你是一位互动增长专家。请阅读以下笔记内容，从文中提取（或根据上下文总结）博主用来引导用户留言、互动或促单的那句最核心的反问/引导文案。\n要求：直接输出这句引流钩子（控制在 20 字以内），如果笔记中没有明显的互动钩子，请输出'无'。\n\n笔记内容：{content}",
}


# ──────────────────────────────────────────────
# 配置管理
# ──────────────────────────────────────────────
def load_config() -> dict:
    """加载默认配置（如果文件存在）"""
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "provider": "proxy",
        "proxy_base_url": "",
        "proxy_api_key": "",
        "gemini_api_key": "",
        "model": "gpt-4o-mini",
        "title_column_candidates": ["笔记标题", "标题", "title", "Title"],
        "content_column_candidates": ["笔记内容", "正文", "text", "Text", "内容", "content"],
    }


def save_config(config: dict):
    """保存配置到文件（仅本地模式可用）"""
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    except Exception:
        pass  # 云端无写权限，静默忽略


def get_secrets_default() -> dict:
    """尝试从 st.secrets 读取预设的 API Key（Streamlit Cloud 用）"""
    try:
        secrets = st.secrets
        return {
            "proxy_base_url": secrets.get("proxy_base_url", "https://api.vectorengine.ai/v1"),
            "proxy_api_key": secrets.get("proxy_api_key", ""),
            "gemini_api_key": secrets.get("gemini_api_key", ""),
            "model": secrets.get("model", "deepseek-chat"),
        }
    except Exception:
        return {}


# ──────────────────────────────────────────────
# API 调用
# ──────────────────────────────────────────────
def create_client(provider: str, base_url: str, api_key: str) -> OpenAI:
    """创建 OpenAI 兼容客户端（向量引擎中转或 Gemini）"""
    if provider == "proxy":
        return OpenAI(base_url=base_url, api_key=api_key)
    else:
        return OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=api_key)


def call_api(client: OpenAI, model: str, prompt: str, max_retries: int = 3) -> str:
    """单次 API 调用，带重试，返回纯文本"""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            err_msg = str(e)
            is_retryable = any(kw in err_msg for kw in ["429", "500", "503", "rate_limit", "timeout"])

            if is_retryable and attempt < max_retries:
                wait = 5 * attempt
                time.sleep(wait)
                continue
            else:
                return f"[错误] {err_msg[:60]}"

    return "[错误] 超过最大重试次数"


def test_connection(provider: str, base_url: str, api_key: str, model: str) -> tuple[bool, str]:
    """测试 API 连通性，返回 (是否成功, 消息)"""
    try:
        client = create_client(provider, base_url, api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "说OK"}],
            max_tokens=5
        )
        return True, f"连接成功! 模型: {resp.model}"
    except Exception as e:
        return False, f"连接失败: {str(e)[:80]}"


def analyze_note(client: OpenAI, model: str, title: str, content: str) -> dict:
    """对一条笔记调用 4 次分析，每个维度独立"""
    result = {col: "" for col in NEW_COLS}

    content_str = str(content).strip() if content and not pd.isna(content) else ""
    title_str = str(title).strip() if title and not pd.isna(title) else ""

    # 内容为空则跳过 API 调用
    if not content_str and not title_str:
        return result

    content_str = content_str[:3000] or "无"
    title_str = title_str[:500] or "无"

    for dim in NEW_COLS:
        prompt = PROMPTS[dim].format(title=title_str, content=content_str)
        result[dim] = call_api(client, model, prompt)

    return result


# ──────────────────────────────────────────────
# 自动检测列
# ──────────────────────────────────────────────
def detect_column(df: pd.DataFrame, candidates: list) -> str:
    """按候选列表优先匹配列名"""
    for col in candidates:
        if col in df.columns:
            return col
    return ""


# ──────────────────────────────────────────────
# 重置 session state
# ──────────────────────────────────────────────
def reset_processing_state():
    """清除处理进度相关的 session state"""
    for key in ["paused", "stop_requested", "results_df", "current_idx", "errors", "current_progress", "duplicates_removed", "uploaded_df", "log_list"]:
        st.session_state.pop(key, None)


# ──────────────────────────────────────────────
# 页面配置
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="小红书素材清洗",
    page_icon="🧹",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ──────────────────────────────────────────────
# 侧边栏：API 配置
# ──────────────────────────────────────────────
with st.sidebar:
    st.title("🧹 小红书素材清洗")

    st.subheader("API 配置")

    default_config = load_config()
    # 合并云端 secrets 预设值
    secrets_defaults = get_secrets_default()
    for k, v in secrets_defaults.items():
        if v and not default_config.get(k):
            default_config[k] = v

    provider = st.radio(
        "API 接入方式",
        ["向量引擎中转", "Gemini 直连"],
        index=0 if default_config.get("provider") == "proxy" else 1,
        help="向量引擎中转走 OpenAI 兼容格式，额度更宽裕"
    )

    # 安全初始化变量（两种模式都定义）
    proxy_base_url = ""
    proxy_api_key = ""
    gemini_api_key = ""
    model_name = ""

    # 向量引擎支持的模型（按推荐指数排序）
    PROXY_MODELS = [
        "deepseek-chat",       # ⭐⭐⭐⭐⭐
        "gemini-2.5-flash",    # ⭐⭐⭐⭐⭐
        "gemini-2.0-flash",    # ⭐⭐⭐⭐
        "qwen-plus",           # ⭐⭐⭐⭐
        "gpt-4o-mini",         # ⭐⭐⭐⭐
        "qwen-turbo",          # ⭐⭐⭐
        "gpt-4o",              # ⭐⭐⭐
        "glm-4-flash",         # ⭐⭐⭐
        "glm-4-plus",          # ⭐⭐⭐
        "deepseek-reasoner",   # ⭐⭐
        "claude-sonnet-4-20250514",  # ⭐⭐
    ]
    # 模型说明卡片
    MODEL_INFO = {
        "deepseek-chat": "DeepSeek-V3 ⭐⭐⭐⭐⭐ | 中文最强，价格极低，速度快，首推",
        "gemini-2.5-flash": "Gemini 2.5 ⭐⭐⭐⭐⭐ | 综合能力强，速度快",
        "gemini-2.0-flash": "Gemini 闪存 ⭐⭐⭐⭐ | 免费额度，性价比高",
        "qwen-plus": "通义千问 Plus ⭐⭐⭐⭐ | 中文好，价格低",
        "gpt-4o-mini": "GPT-4o-mini ⭐⭐⭐⭐ | 老牌稳定，价格适中",
        "qwen-turbo": "通义千问 Turbo ⭐⭐⭐ | 速度快，稍弱",
        "gpt-4o": "GPT-4o ⭐⭐⭐ | 品质高但贵",
        "glm-4-flash": "智谱 Flash ⭐⭐⭐ | 有免费额度",
        "glm-4-plus": "智谱 Plus ⭐⭐⭐ | 国产进阶",
        "deepseek-reasoner": "DeepSeek-R1 ⭐⭐ | 推理强但慢，杀鸡用牛刀",
        "claude-sonnet-4-20250514": "Claude Sonnet 4 ⭐⭐ | 好但贵",
    }
    GEMINI_MODELS = {
        "gemini-2.0-flash": "gemini-2.0-flash",
        "gemini-2.5-flash-preview-05-20": "gemini-2.5-flash-preview-05-20",
    }

    if provider == "向量引擎中转":
        proxy_base_url = st.text_input(
            "中转站地址 (base_url)",
            value=default_config.get("proxy_base_url", ""),
            placeholder="https://your-proxy.com/v1"
        )
        proxy_api_key = st.text_input(
            "中转站 API Key",
            value=default_config.get("proxy_api_key", ""),
            type="password"
        )
        # 模型下拉选择（简洁名称）
        current_model = default_config.get("model", "deepseek-chat")
        default_idx = 0
        for i, v in enumerate(PROXY_MODELS):
            if v == current_model:
                default_idx = i
                break

        model_name = st.selectbox(
            "🤖 选择模型",
            options=PROXY_MODELS,
            index=default_idx,
        )
        # 选中模型后显示说明
        info = MODEL_INFO.get(model_name, "")
        if info:
            st.caption(info)
    else:
        gemini_api_key = st.text_input(
            "Gemini API Key",
            value=default_config.get("gemini_api_key", ""),
            type="password"
        )
        current_gemini = default_config.get("model", "gemini-2.0-flash")
        gemini_labels = list(GEMINI_MODELS.keys())
        gemini_default_idx = gemini_labels.index(current_gemini) if current_gemini in gemini_labels else 0
        model_select = st.selectbox(
            "🤖 选择模型",
            options=gemini_labels,
            index=gemini_default_idx,
        )
        model_name = GEMINI_MODELS[model_select]

    st.divider()

    # 保存配置
    if st.button("💾 保存配置", use_container_width=True):
        config = {
            "provider": "proxy" if provider == "向量引擎中转" else "gemini",
            "proxy_base_url": proxy_base_url,
            "proxy_api_key": proxy_api_key,
            "gemini_api_key": gemini_api_key,
            "model": model_name,
            "title_column_candidates": default_config.get("title_column_candidates", ["笔记标题", "标题", "title"]),
            "content_column_candidates": default_config.get("content_column_candidates", ["笔记内容", "正文", "text", "内容"]),
        }
        save_config(config)
        st.success("配置已保存!")

    # 测试连接
    st.divider()
    cur_api_key = proxy_api_key if provider == "向量引擎中转" else gemini_api_key
    cur_base_url = proxy_base_url if provider == "向量引擎中转" else ""
    if st.button("🔌 测试连接", use_container_width=True):
        if not cur_api_key:
            st.warning("请先填写 API Key")
        elif provider == "向量引擎中转" and not cur_base_url:
            st.warning("请先填写中转站地址")
        elif not model_name:
            st.warning("请先填写模型名称")
        else:
            with st.spinner("正在测试..."):
                ok, msg = test_connection(
                    "proxy" if provider == "向量引擎中转" else "gemini",
                    cur_base_url, cur_api_key, model_name
                )
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.divider()
    st.caption("配置保存在 config.json 中，下次打开自动加载")


# ──────────────────────────────────────────────
# 主区域
# ──────────────────────────────────────────────
st.header("小红书笔记素材清洗")

st.markdown("""
上传包含小红书笔记的 CSV / Excel 文件，AI 将逐条提取 **品类、笔记风格、核心痛点、引流钩子** 四个维度，追加到原表右侧。
""")

# Step 1: 上传文件
uploaded_file = st.file_uploader(
    "📁 上传 CSV / Excel 文件",
    type=["csv", "xlsx"],
    help="支持 .csv (UTF-8/GBK) 和 .xlsx (Excel) 格式",
    key="file_uploader"
)

# 文件变化时重置处理状态
if "last_file_name" not in st.session_state:
    st.session_state["last_file_name"] = None

if uploaded_file is not None:
    if st.session_state["last_file_name"] != uploaded_file.name:
        reset_processing_state()
        st.session_state["last_file_name"] = uploaded_file.name

if uploaded_file is not None:
    # 读取文件（优先使用缓存，删除重复行后不再重新读取）
    try:
        file_name = uploaded_file.name
        if "uploaded_df" not in st.session_state:
            df = None
            if file_name.lower().endswith(".xlsx"):
                df = pd.read_excel(uploaded_file)
            else:
                for encoding in ["utf-8", "utf-8-sig", "gbk", "gb18030"]:
                    try:
                        df = pd.read_csv(uploaded_file, encoding=encoding)
                        break
                    except (UnicodeDecodeError, pd.errors.ParserError):
                        continue
            if df is None:
                st.error("无法解析文件，请检查格式。")
                st.stop()
            st.session_state["uploaded_df"] = df

        df = st.session_state["uploaded_df"]

        # 统计有效行（内容不为空的）
        all_cols = list(df.columns)
        content_candidates = default_config.get("content_column_candidates", ["笔记内容", "正文", "text", "内容"])
        detected_content_auto = detect_column(df, content_candidates)
        valid_count = 0
        if detected_content_auto:
            valid_count = df[detected_content_auto].notna().astype(str).str.strip().ne("").sum()

        # 检测重复行
        dup_count = df.duplicated(keep="first").sum()

        if st.session_state.get("duplicates_removed"):
            # 已删除状态：按钮消失，只显示已处理提示
            st.success(f"✅ 已删除重复行，剩余 **{len(df)}** 条数据，**无重复数据**")
        elif dup_count > 0:
            st.warning(f"⚠️ 检测到 **{dup_count} 条重复数据**（所有列内容完全一致），建议删除以节省 API 调用额度。")
            if st.button(f"🗑️ 一键删除 {dup_count} 条重复行", type="primary"):
                before = len(df)
                df = df.drop_duplicates(keep="first").reset_index(drop=True)
                st.session_state["uploaded_df"] = df
                st.session_state["duplicates_removed"] = True
                st.rerun()
        else:
            st.success(f"成功读取 **{len(df)}** 条笔记，共 **{len(df.columns)}** 个字段（其中 **{valid_count}** 条有内容），**无重复数据**")

        # Step 2: 选择列
        title_candidates = default_config.get("title_column_candidates", ["笔记标题", "标题", "title"])
        detected_title = detect_column(df, title_candidates)
        detected_content = detect_column(df, content_candidates)

        col1, col2 = st.columns(2)
        with col1:
            title_col = st.selectbox(
                "📌 选择笔记标题列",
                options=["（无）"] + all_cols,
                index=all_cols.index(detected_title) + 1 if detected_title in all_cols else 0,
                help="选择包含笔记标题的列，品类分析会参考标题"
            )
            if title_col == "（无）":
                title_col = ""

        with col2:
            content_col = st.selectbox(
                "📝 选择笔记内容列",
                options=all_cols,
                index=all_cols.index(detected_content) if detected_content in all_cols else 0,
                help="选择包含笔记正文的列（必选）"
            )

        if not content_col:
            st.warning("⚠️ 请选择笔记内容列")
            st.stop()

        # 完整展示原始数据
        st.subheader("📊 原始数据")
        st.dataframe(df, use_container_width=True, hide_index=True, height=400)

        # Step 3: 检查 API 配置
        st.divider()
        api_key_val = proxy_api_key if provider == "向量引擎中转" else gemini_api_key
        base_url_val = proxy_base_url

        if not api_key_val:
            st.warning("⚠️ 请先在左侧栏填写 API Key")
            st.stop()

        if provider == "向量引擎中转" and not base_url_val:
            st.warning("⚠️ 请先在左侧栏填写中转站地址")
            st.stop()

        if not model_name:
            st.warning("⚠️ 请先在左侧栏填写模型名称")
            st.stop()

        # Step 4: 控制按钮
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        with btn_col1:
            start_btn = st.button("🚀 开始清洗", type="primary", use_container_width=True)
        with btn_col2:
            pause_btn = st.button("⏸️ 暂停/继续", use_container_width=True)
        with btn_col3:
            reset_btn = st.button("🔄 重新开始", use_container_width=True)

        # 重新开始：清除所有进度
        if reset_btn:
            reset_processing_state()
            st.rerun()

        if start_btn:
            reset_processing_state()
            st.session_state["paused"] = False
            st.session_state["stop_requested"] = False

        # 处理中 or 暂停中
        is_running = (
            start_btn
            or (st.session_state.get("results_df") is not None and not st.session_state.get("stop_requested", True))
        )

        if is_running:
            # 暂停切换
            if pause_btn:
                st.session_state["paused"] = not st.session_state.get("paused", False)

            # 创建客户端
            provider_code = "proxy" if provider == "向量引擎中转" else "gemini"
            client = create_client(provider_code, base_url_val, api_key_val)

            # 进度区域（放在最上面）
            progress_bar = st.progress(st.session_state.get("current_progress", 0))

            total = len(df)

            # 首次启动：初始化结果
            if st.session_state.get("results_df") is None:
                for col in NEW_COLS:
                    df[col] = ""
                st.session_state["results_df"] = df.copy()
                st.session_state["current_idx"] = 0
                st.session_state["errors"] = 0
                st.session_state["current_progress"] = 0
                st.session_state["start_time"] = time.time()

            results_df = st.session_state["results_df"]
            errors = st.session_state["errors"]

            # 统计指标区域（进度条下方）
            stats_placeholder = st.empty()

            # 实时日志区域（用 empty 实现覆写，只显示最近5条）
            log_placeholder = st.empty()

            # 表格区域（最下面）
            result_container = st.empty()

            # 日志存储
            if "log_list" not in st.session_state:
                st.session_state["log_list"] = []

            # 刷新统计指标
            def refresh_stats(done_count, err_count, total_count):
                elapsed = time.time() - st.session_state.get("start_time", time.time())
                remaining = total_count - done_count
                if done_count > 0 and remaining > 0:
                    avg_time = elapsed / done_count
                    eta_seconds = remaining * avg_time
                    if eta_seconds < 60:
                        eta_str = f"{eta_seconds:.0f}秒"
                    elif eta_seconds < 3600:
                        eta_str = f"{eta_seconds / 60:.1f}分钟"
                    else:
                        eta_str = f"{eta_seconds / 3600:.1f}小时"
                else:
                    eta_str = "即将完成"
                with stats_placeholder:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("已完成", f"{done_count}/{total_count}")
                    c2.metric("失败", f"{err_count}")
                    c3.metric("预计剩余", eta_str)

            # 刷新日志（只显示最近5条 + 查看全部按钮）
            def refresh_log(logs):
                recent = logs[-5:] if len(logs) > 5 else logs
                with log_placeholder:
                    for entry in recent:
                        st.markdown(entry)
                    if len(logs) > 5:
                        with st.expander(f"📋 查看全部 {len(logs)} 条日志"):
                            for entry in logs:
                                st.markdown(entry)

            # 暂停状态
            if st.session_state.get("paused"):
                done = st.session_state.get("current_idx", 0)
                progress_bar.progress(
                    done / total if total > 0 else 0,
                    text=f"⏸️ 已暂停 — 已完成 {done}/{total}"
                )
                refresh_stats(done, errors, total)
                refresh_log(st.session_state.get("log_list", []))
                st.warning(f"⏸️ 已暂停在 {done} 条，点击「暂停/继续」恢复处理")
                result_container.dataframe(results_df, use_container_width=True, hide_index=True, height=400)
            else:
                # 运行状态
                for idx in range(st.session_state.get("current_idx", 0), total):
                    # 检查暂停
                    if st.session_state.get("paused"):
                        st.session_state["current_idx"] = idx
                        st.session_state["results_df"] = results_df
                        st.session_state["errors"] = errors
                        st.rerun()
                        break

                    title_val = df.iloc[idx][title_col] if title_col else ""
                    content_val = df.iloc[idx][content_col]

                    # 跳过空内容行
                    content_empty = not content_val or pd.isna(content_val) or str(content_val).strip() == ""
                    title_empty = not title_val or pd.isna(title_val) or str(title_val).strip() == ""

                    if content_empty and title_empty:
                        # 空行直接标记，不调 API
                        for dim in NEW_COLS:
                            results_df.at[results_df.index[idx], dim] = ""
                    else:
                        loop_start = time.time()
                        result = analyze_note(client, model_name, title_val, content_val)

                        # 写入结果
                        for dim in NEW_COLS:
                            results_df.at[results_df.index[idx], dim] = result[dim]

                        failed = any("[错误]" in v for v in result.values())
                        if failed:
                            errors += 1

                    # 更新进度条
                    done_count = idx + 1
                    progress = done_count / total
                    progress_bar.progress(progress, text=f"正在处理: {done_count}/{total}")

                    # 刷新统计指标
                    refresh_stats(done_count, errors, total)

                    # 记录日志（只记录非空行）
                    if not (content_empty and title_empty):
                        err_tag = " ❌" if any("[错误]" in results_df.at[results_df.index[idx], d] for d in NEW_COLS) else ""
                        log_entry = (
                            f"**第 {done_count}/{total} 条**{err_tag}  "
                            f"品类: {results_df.at[results_df.index[idx], '品类']}  |  "
                            f"风格: {results_df.at[results_df.index[idx], '笔记风格']}  |  "
                            f"痛点: {results_df.at[results_df.index[idx], '核心痛点']}  |  "
                            f"钩子: {results_df.at[results_df.index[idx], '引流钩子']}"
                        )
                        st.session_state["log_list"].append(log_entry)

                    # 刷新日志（只显示最近5条）
                    refresh_log(st.session_state["log_list"])

                    # 实时刷新表格
                    result_container.dataframe(
                        results_df,
                        use_container_width=True,
                        hide_index=True,
                        height=400,
                    )

                    # 间隔
                    if idx < total - 1:
                        time.sleep(0.8)

                    # 保存进度到 session
                    st.session_state["current_idx"] = idx + 1
                    st.session_state["results_df"] = results_df
                    st.session_state["errors"] = errors
                    st.session_state["current_progress"] = (idx + 1) / total

                # 检查是否全部完成
                if st.session_state.get("current_idx", 0) >= total and not st.session_state.get("paused"):
                    progress_bar.progress(1.0, text="处理完成!")
                    st.session_state["stop_requested"] = True

                    elapsed_total = time.time() - st.session_state.get("start_time", time.time())
                    if elapsed_total < 60:
                        time_str = f"{elapsed_total:.0f}秒"
                    elif elapsed_total < 3600:
                        time_str = f"{elapsed_total / 60:.1f}分钟"
                    else:
                        time_str = f"{elapsed_total / 3600:.1f}小时"

                    success_count = total - errors
                    skipped = total - valid_count  # 空行数
                    st.balloons()

                    # 统计摘要
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("总计", f"{total} 条")
                    c2.metric("成功", f"{success_count} 条")
                    c3.metric("失败", f"{errors} 条")
                    c4.metric("耗时", time_str)

                    # 最终结果表格
                    st.subheader("📋 完整清洗结果")
                    st.dataframe(results_df, use_container_width=True, hide_index=True, height=400)

                    # 下载区域
                    st.subheader("📥 下载结果")

                    dl_col1, dl_col2 = st.columns(2)
                    orig_name = os.path.splitext(uploaded_file.name)[0]

                    # CSV 下载
                    csv_buffer = io.StringIO()
                    results_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
                    csv_bytes = csv_buffer.getvalue().encode("utf-8-sig")
                    dl_col1.download_button(
                        label="💾 下载 CSV",
                        data=csv_bytes,
                        file_name=f"{orig_name}_已清洗.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                    # Excel 下载
                    excel_buffer = io.BytesIO()
                    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                        results_df.to_excel(writer, index=False, sheet_name="清洗结果")
                        # 自动调整列宽
                        worksheet = writer.sheets["清洗结果"]
                        for col_idx, col_name in enumerate(results_df.columns, 1):
                            max_len = max(
                                results_df[col_name].astype(str).apply(len).max() if len(results_df) > 0 else 0,
                                len(str(col_name))
                            )
                            # 限制最大宽度，超长文本列截断
                            adjusted_width = min(max_len + 2, 50)
                            worksheet.column_dimensions[worksheet.cell(row=1, column=col_idx).column_letter].width = adjusted_width
                    excel_bytes = excel_buffer.getvalue()
                    dl_col2.download_button(
                        label="📊 下载 Excel",
                        data=excel_bytes,
                        file_name=f"{orig_name}_已清洗.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )

    except Exception as e:
        st.error(f"处理出错: {str(e)}")

else:
    st.info("👆 请先上传 CSV / Excel 文件开始清洗")

    with st.expander("📖 文件格式说明"):
        st.markdown("""
        **要求：**
        - 文件格式：`.csv` 或 `.xlsx`
        - 至少有一列包含笔记正文内容（如"笔记内容"、"正文"等）
        - 可选一列笔记标题（品类分析会参考）
        - CSV 编码支持：UTF-8、GBK、GB18030

        **示例列结构：**

        | 笔记标题 | 笔记内容 | 点赞量 | 收藏量 |
        |---------|---------|--------|--------|
        | 这件法式吊带绝了... | 姐妹们！这件法式方领吊带... | 3256 | 1820 |

        **输出新增 4 列：** 品类 | 笔记风格 | 核心痛点 | 引流钩子
        """)
