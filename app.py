"""
한국형 USAS 의미 태거(K-USAS) 데모
============================
Streamlit 기반 웹 데모 앱.
방법 1 (PyTorch 직접 방식) 을 중심으로 한국어 의미 태깅을 시연합니다.

분석 모드:
  - 일반 모드 : 입력 텍스트를 토큰 단위로 분리하여 각 토큰에 태그 부착
  - MWE 모드  : 각 행(line) = 하나의 다단어 표현(MWE) 단위. 행 내 모든
                토큰의 태그를 순서 유지·중복 제거하여 MWE 전체 태그로 통합
                (Hybrid_MWE_tagger.py의 save_results_tsv 로직과 동일)
"""

import streamlit as st
import pandas as pd

# ─────────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="한국형 USAS 의미 태거(K-USAS) 데모",
    page_icon="🏷️",
    layout="wide",
)

# ─────────────────────────────────────────────
# 혐오 표현 관련 USAS 태그 (method3_konlpy.py와 동일 기준)
# ─────────────────────────────────────────────
HATE_RELEVANT_TAGS = {
    "S1.2": "부정적 평가 (Negative evaluation)",
    "E4.2": "분노/폭력적 감정 (Violence/Angry)",
    "S7.1": "사회적 집단 (Social groups)",
    "S7.2": "집단 구성원 (Group membership)",
    "X5.1": "인종/민족 편견",
    "S1.1": "긍정적 평가",
    "E1":   "감정 일반",
    "E3":   "슬픔",
    "E4":   "두려움/분노",
    "E5":   "혐오",
    "E6":   "수치/당혹",
    "S6":   "도덕/윤리",
    "X9.2": "욕설/비속어",
}
HATE_PREFIXES = set(HATE_RELEVANT_TAGS.keys())

# 공통 보충 설명 문구
DISCLAIMER = (
    "⚠️ 주의: 이 데모(demo)는 영어 데이터로 학습되었으며, 한국어 결과는 참고용입니다. "
    "USAS는 영어 기반 의미 분류 체계이므로 아직 한국어에 1:1 대응이 되지 않아 분석 결과가 부정확합니다. "
    "추후 한국어 미세 조정(fine-tuning)을 통해 한국어에 최적화된 K-USAS를 구축할 것입니다."
)


# ─────────────────────────────────────────────
# 공통 유틸리티
# ─────────────────────────────────────────────

def is_hate_relevant(tag_list: list[str]) -> bool:
    """태그 리스트에 혐오 관련 태그가 포함되어 있는지 확인합니다."""
    return any(
        t.startswith(prefix)
        for t in tag_list
        for prefix in HATE_PREFIXES
    )


def merge_tags(token_results: list[dict]) -> list[str]:
    """
    여러 토큰의 태그를 하나의 리스트로 통합합니다.
    순서 유지 + 중복 제거 (Hybrid_MWE_tagger.save_results_tsv 로직과 동일).
    """
    merged: list[str] = []
    seen: set[str] = set()
    for r in token_results:
        for t in r["tags"]:
            if t not in seen:
                merged.append(t)
                seen.add(t)
    return merged if merged else ["Z99"]


def analyze_hate_stats(items: list[dict], tag_key: str = "tags") -> dict:
    """
    혐오 표현 통계를 분석합니다.
    items 각 원소에서 tag_key 필드(list[str])를 읽어 집계합니다.
    """
    total = len(items)
    if total == 0:
        return {}

    hate_items = [r for r in items if r.get("hate_relevant", False)]
    tag_counts: dict[str, int] = {}
    for r in hate_items:
        for t in r[tag_key]:
            for prefix, label in HATE_RELEVANT_TAGS.items():
                if t.startswith(prefix):
                    key = f"{t} — {label}"
                    tag_counts[key] = tag_counts.get(key, 0) + 1

    top_hate_tags = sorted(tag_counts.items(), key=lambda x: -x[1])[:5]
    flagged = [r.get("token") or r.get("mwe", "") for r in hate_items]

    return {
        "total": total,
        "hate_count": len(hate_items),
        "ratio": len(hate_items) / total,
        "top_tags": top_hate_tags,
        "flagged": flagged,
    }


def render_hate_section(stats: dict, unit_label: str = "토큰") -> None:
    """혐오 표현 분석 결과를 렌더링합니다 (일반 모드/MWE 모드 공용)."""
    st.subheader("🔍 혐오 표현 분석")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(f"전체 {unit_label} 수", stats["total"])
    with col2:
        st.metric(f"혐오 관련 {unit_label} 수", stats["hate_count"])
    with col3:
        st.metric("혐오 관련 비율", f"{stats['ratio'] * 100:.1f}%")

    st.markdown("**혐오 표현 비율**")
    st.progress(stats["ratio"])

    if stats["flagged"]:
        st.markdown(f"**🔴 혐오 관련 플래그 {unit_label}**")
        st.markdown("  ".join(f"`{t}`" for t in stats["flagged"]))
    else:
        st.success(f"혐오 관련 {unit_label}이(가) 감지되지 않았습니다.")

    if stats["top_tags"]:
        st.markdown("**주요 혐오 관련 태그 (Top 5)**")
        tag_df = pd.DataFrame(stats["top_tags"], columns=["태그 — 설명", "빈도"])
        st.dataframe(tag_df, width='stretch', hide_index=True)


# ─────────────────────────────────────────────
# 모델 로딩 (캐싱)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """PyMUSAS BEM 모델을 로드합니다 (최초 1회만)."""
    try:
        from method1_wsd_torch import load_model as _load
        model, tokenizer = _load(device="cpu")
        return model, tokenizer, None
    except ImportError as e:
        return None, None, f"패키지 설치 오류: {e}\n\n`pip install -r requirements.txt` 를 실행하세요."
    except Exception as e:
        return None, None, str(e)


def get_model():
    """모델을 가져오고 오류 시 Streamlit 오류를 출력 후 중단합니다."""
    with st.spinner("모델 로딩 중... (첫 실행 시 약 1GB 다운로드가 필요할 수 있습니다)"):
        model, tokenizer, error = load_model()
    if error:
        st.error(f"**모델 로딩 실패**\n\n{error}")
        st.info(
            "💡 해결 방법:\n"
            "1. `pip install -r requirements.txt` 실행\n"
            "2. 인터넷 연결 확인 (HuggingFace 모델 다운로드 필요)\n"
            "3. 첫 실행 시 약 1GB 다운로드가 진행됩니다"
        )
        st.stop()
    return model, tokenizer


# ─────────────────────────────────────────────
# 사이드바
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ 설정")
    st.markdown("---")

    st.subheader("토큰화 방식 선택")
    method = st.radio(
        label="방식",
        options=["공백 토큰화(어절)", "spaCy 기반 토큰화 (추후 개발 예정)", "KoNLPy 기반 토큰화 (추후 개발 예정)"],
        captions=[
            "PyTorch 직접 방식",
            "🚧 추후 개발 예정",
            "🚧 추후 개발 예정",
        ],
        index=0,
    )

    st.markdown("---")
    st.subheader("방식별 안내")

    if method == "공백 토큰화(어절)":
        st.info(
            "**공백 토큰화(어절) — PyTorch 직접 방식**\n\n"
            "- 공백 기준으로 토큰(어절)을 분리합니다\n"
            "- PyMUSAS Neural Multilingual BEM 모델 사용\n"
            "- 모델: `ucrelnlp/PyMUSAS-Neural-Multilingual-Base-BEM`\n"
            "- 첫 실행 시 HuggingFace에서 모델 자동 다운로드 (~1GB)"
        )
    elif method == "spaCy 기반 토큰화 (추후 개발 예정)":
        st.warning("**spaCy 기반 토큰화**\n\n현재 개발 중입니다. 추후 업데이트 예정입니다.")
    elif method == "KoNLPy 기반 토큰화 (추후 개발 예정)":
        st.warning("**KoNLPy 기반 토큰화**\n\n형태소 분석 기반의 한국어 최적화 방식입니다. 추후 업데이트 예정입니다.")

    st.markdown("---")
    st.caption("한국형 Wmatrix 개발 프로젝트\nPowered by PyMUSAS")


# ─────────────────────────────────────────────
# 메인 화면
# ─────────────────────────────────────────────
st.title("🏷️ 한국형 USAS 의미 태거(K-USAS) 데모")
st.markdown(
    "한국어 텍스트에 **USAS(UCREL Semantic Analysis System)** 의미 태그를 부착합니다. "
    "입력 텍스트를 토큰 단위로 분리한 후, 각 토큰에 의미 범주 태그를 할당합니다."
)

# 방법 2/3 선택 시 비활성화
if method in ("spaCy 기반 토큰화 (추후 개발 예정)", "KoNLPy 기반 토큰화 (추후 개발 예정)"):
    st.warning(f"**{method}**는 현재 개발 중입니다. '공백 토큰화(어절)'를 선택해 주세요.", icon="🚧")
    st.stop()

# ─────────────────────────────────────────────
# 분석 모드 탭
# ─────────────────────────────────────────────
tab_normal, tab_mwe = st.tabs([
    "📝 일반 모드 — 토큰별 의미 태깅",
    "🔗 MWE 모드 — 다단어 표현(MWE) 분석",
])


# ═══════════════════════════════════════════════
# 탭 1: 일반 모드
# ═══════════════════════════════════════════════
with tab_normal:
    st.markdown(
        "입력 텍스트를 **공백 기준 토큰**으로 분리하여 각 토큰에 USAS 태그를 개별 부착합니다."
    )

    default_text = "미국 흑인 범죄율 졸라 높음 ㅋㅋ 그리고 흑인이 멍청하다는 걸 증명하는게 사기 범죄는 흑인이 높지 않음"
    input_text = st.text_area(
        label="분석할 한국어 텍스트를 입력하세요",
        value=default_text,
        height=100,
        placeholder="예: 모든 사람은 존엄과 권리에 있어 자유롭고 평등하게 태어났다",
        key="normal_input",
    )

    top_n_normal = st.slider("출력할 태그 수 (Top-N)", min_value=1, max_value=10, value=5, key="top_n_normal")
    run_normal = st.button("▶ 태깅 실행", type="primary", key="run_normal")

    if run_normal:
        if not input_text.strip():
            st.warning("텍스트를 입력해 주세요.")
            st.stop()

        model, tokenizer = get_model()

        from method1_wsd_torch import tag_text
        with st.spinner("태깅 중..."):
            results = tag_text(input_text.strip(), model, tokenizer, top_n=top_n_normal)

        for r in results:
            r["hate_relevant"] = is_hate_relevant(r["tags"])

        if not results:
            st.info("결과가 없습니다. 텍스트를 확인해 주세요.")
            st.stop()

        st.success(f"✅ 태깅 완료 — {len(results)}개 토큰 분석")
        st.markdown("---")

        # 결과 테이블
        st.subheader("📊 태깅 결과")
        table_rows = []
        for r in results:
            top_tag = r["tags"][0] if r["tags"] else "N/A"
            top_def = r["definitions"][0] if r.get("definitions") else ""
            all_tags = " | ".join(r["tags"])
            table_rows.append({
                "토큰": r["token"],
                "USAS 태그 (1위)": top_tag,
                "설명": top_def,
                "혐오관련": "🔴" if r["hate_relevant"] else "",
                "전체 태그": all_tags,
            })

        df = pd.DataFrame(table_rows)

        def highlight_hate(row):
            if row["혐오관련"] == "🔴":
                return ["background-color: #fff0f0"] * len(row)
            return [""] * len(row)

        st.dataframe(df.style.apply(highlight_hate, axis=1), width='stretch', hide_index=True)
        st.caption(DISCLAIMER)
        st.markdown("---")

        # 혐오 표현 분석
        stats = analyze_hate_stats(results, tag_key="tags")
        render_hate_section(stats, unit_label="토큰")


# ═══════════════════════════════════════════════
# 탭 2: MWE 모드
# ═══════════════════════════════════════════════
with tab_mwe:
    st.markdown(
        "**각 행(line) = 하나의 다단어 표현(MWE) 단위**입니다.\n\n"
        "행 내 모든 토큰에 USAS 태깅을 적용한 뒤, "
        "각 토큰의 태그를 **순서 유지·중복 제거**하여 MWE 전체의 통합 태그로 병합합니다."
    )

    st.info(
        "**예시**\n\n"
        "입력 행: `너무 어렵다`\n\n"
        "- `너무` → `N5++ N5.2+ A13.3`\n"
        "- `어렵다` → `A12-`\n\n"
        "통합 결과: **`N5++ N5.2+ A13.3 A12-`** (MWE 전체 태그)",
        icon="💡",
    )

    mwe_default = (
        "너무 어렵다\n"
        "정말 죄송하다\n"
        "비핵화 협상\n"
        "블록체인\n"
        "블랙핑크"
    )
    mwe_input = st.text_area(
        label="MWE 목록을 입력하세요 (한 줄 = 하나의 MWE)",
        value=mwe_default,
        height=180,
        placeholder="한 줄에 하나의 다단어 표현을 입력하세요.",
        key="mwe_input",
    )

    top_n_mwe = st.slider("출력할 태그 수 (Top-N, 토큰별 후보)", min_value=1, max_value=10, value=5, key="top_n_mwe")
    show_token_detail = st.checkbox("토큰별 상세 태그 표시", value=False, key="show_token_detail")
    run_mwe = st.button("▶ MWE 태깅 실행", type="primary", key="run_mwe")

    if run_mwe:
        # 입력 행 파싱
        mwe_lines = [line.strip() for line in mwe_input.splitlines() if line.strip()]
        if not mwe_lines:
            st.warning("MWE를 입력해 주세요.")
            st.stop()

        model, tokenizer = get_model()

        from method1_wsd_torch import tag_text

        # ── MWE별 태깅 + 태그 병합 ──────────────────────────
        # Hybrid_MWE_tagger.save_results_tsv 와 동일한 병합 로직:
        #   각 행의 토큰 태그를 순서 유지·중복 제거하여 MWE 통합 태그로 합산
        mwe_results: list[dict] = []
        progress_bar = st.progress(0, text="MWE 태깅 중...")
        for i, line in enumerate(mwe_lines):
            token_results = tag_text(line, model, tokenizer, top_n=top_n_mwe)
            merged = merge_tags(token_results)
            hate_flag = is_hate_relevant(merged)
            mwe_results.append({
                "mwe":           line,
                "tokens":        [r["token"] for r in token_results],
                "tags":          merged,          # 통합 태그 (hate 분석 공용 키)
                "token_details": token_results,
                "hate_relevant": hate_flag,
            })
            progress_bar.progress((i + 1) / len(mwe_lines), text=f"MWE 태깅 중... ({i+1}/{len(mwe_lines)})")
        progress_bar.empty()

        st.success(f"✅ MWE 태깅 완료 — {len(mwe_results)}개 표현 분석")
        st.markdown("---")

        # ── MWE 통합 결과 테이블 ─────────────────────────────
        st.subheader("📊 MWE 태깅 결과")

        mwe_table = []
        for r in mwe_results:
            mwe_table.append({
                "MWE 표현":     r["mwe"],
                "구성 토큰":    " / ".join(r["tokens"]),
                "토큰 수":      len(r["tokens"]),
                "통합 USAS 태그": " ".join(r["tags"]),
                "혐오관련":     "🔴" if r["hate_relevant"] else "",
            })

        mwe_df = pd.DataFrame(mwe_table)

        def highlight_mwe_hate(row):
            if row["혐오관련"] == "🔴":
                return ["background-color: #fff0f0"] * len(row)
            return [""] * len(row)

        st.dataframe(
            mwe_df.style.apply(highlight_mwe_hate, axis=1),
            width='stretch',
            hide_index=True,
        )
        st.caption(DISCLAIMER)

        # ── 토큰별 상세 보기 (선택) ──────────────────────────
        if show_token_detail:
            st.markdown("---")
            st.subheader("🔎 토큰별 상세 태그")
            for r in mwe_results:
                with st.expander(f"**{r['mwe']}** — 구성 토큰 {len(r['tokens'])}개"):
                    detail_rows = []
                    for td in r["token_details"]:
                        detail_rows.append({
                            "토큰":           td["token"],
                            "USAS 태그 (1위)": td["tags"][0] if td["tags"] else "N/A",
                            "설명":           td["definitions"][0] if td.get("definitions") else "",
                            "혐오관련":       "🔴" if is_hate_relevant(td["tags"]) else "",
                            "전체 태그":      " | ".join(td["tags"]),
                        })
                    detail_df = pd.DataFrame(detail_rows)

                    def hl(row):
                        return (
                            ["background-color: #fff0f0"] * len(row)
                            if row["혐오관련"] == "🔴" else [""] * len(row)
                        )

                    st.dataframe(
                        detail_df.style.apply(hl, axis=1),
                        width='stretch',
                        hide_index=True,
                    )

        st.markdown("---")

        # ── MWE 단위 혐오 표현 분석 ──────────────────────────
        stats = analyze_hate_stats(mwe_results, tag_key="tags")
        render_hate_section(stats, unit_label="MWE 표현")

