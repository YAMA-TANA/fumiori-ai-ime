"""Product settings & quick dictionary workbench for Fumiori AI IME."""

# Hallmark · pre-emit critique: P5 H5 E5 S5 R5 V5
# Hallmark · macrostructure: Workbench · genre: modern-minimal · theme: Cobalt

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Optional

from product_settings import (
    COMPUTE_MODES,
    CONTEXT_LENGTHS,
    DEFAULT_SETTINGS,
    DOMAIN_PRESETS,
    PRODUCT_NAME,
    PRODUCT_VERSION,
    default_settings_path,
    load_settings,
    normalize_settings,
    product_data_dir,
    save_settings,
)
from ranker.custom_rules import describe_custom_instruction_profile
from ranker.persistent_embedding_store import PersistentEmbeddingStore
from ranker.user_dictionary import (
    POS_CHOICES,
    UserDictionaryEntry,
    add_user_dictionary_entry,
    default_user_dictionary_path,
    delete_user_dictionary_entry,
    export_dictionary_tsv,
    import_bulk_dictionary_text,
    load_user_dictionary,
)


if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).parent
else:
    ROOT = Path(__file__).resolve().parent

PIPE_NAME = r"\\.\pipe\ai_ime_ranker"

# Named native-UI tokens. The restrained cobalt signal is used only for the
# selected category, focus/primary action, and the AI state explanation.
TOKENS = {
    "paper": "#F7F9FC",
    "surface": "#FFFFFF",
    "surface_alt": "#EFF3F8",
    "ink": "#172033",
    "muted": "#536078",
    "rule": "#D6DEEA",
    "accent": "#245EEA",
    "accent_active": "#1948BD",
    "accent_ink": "#FFFFFF",
    "success": "#117A45",
    "error": "#B42318",
    "badge_bg": "#EBF2FF",
    "badge_fg": "#1B46B3",
}


class SettingsWindow:
    """A local, keyboard-friendly settings & dictionary workbench."""

    CATEGORIES = (
        ("ai", "AI・モードレス"),
        ("live_lab", "ライブ変換テスト"),
        ("context", "文脈"),
        ("domain", "専門分野・指示"),
        ("dictionary", "辞書・単語登録"),
        ("compute", "演算"),
        ("diagnostics", "診断・性能"),
    )

    def __init__(
        self,
        settings_path: Optional[str | Path] = None,
        *,
        initial_tab: str = "ai",
        quick_register: bool = False,
        user_dict_path: Optional[str | Path] = None,
    ) -> None:
        self.settings_path = Path(settings_path) if settings_path else default_settings_path()
        self.user_dict_path = Path(user_dict_path) if user_dict_path else default_user_dictionary_path()
        self.initial_tab = initial_tab if any(k == initial_tab for k, _ in self.CATEGORIES) else "ai"
        self.quick_register = bool(quick_register)
        self.original = load_settings(self.settings_path)
        self.root = tk.Tk()
        self.root.title(f"{PRODUCT_NAME} {PRODUCT_VERSION} — 設定")
        self.root.geometry("940x700")
        self.root.minsize(860, 620)
        self.root.configure(bg=TOKENS["paper"])

        self.ai_autostart = tk.BooleanVar(value=self.original["ai_autostart"])
        self.live_conversion = tk.BooleanVar(value=self.original["live_conversion"])
        self.katakana_guard = tk.BooleanVar(value=self.original["katakana_guard"])
        self.user_correction_priority = tk.BooleanVar(
            value=self.original["user_correction_priority"]
        )
        self.modeless_halfwidth = tk.BooleanVar(value=self.original["modeless_halfwidth"])
        self.auto_english_phrase = tk.BooleanVar(value=self.original["auto_english_phrase"])
        self.typo_correction = tk.BooleanVar(value=self.original["typo_correction"])
        self.seamless_english = tk.BooleanVar(value=self.original["seamless_english"])
        self.halfwidth_punctuation = tk.BooleanVar(value=self.original["halfwidth_punctuation"])
        self.context_enabled = tk.BooleanVar(value=self.original["context_enabled"])
        self.context_chars = tk.StringVar(value=str(self.original["context_chars"]))
        self.document_domain = tk.StringVar(value=self.original["document_domain"])
        self.lexical_grounding = tk.BooleanVar(value=self.original["lexical_grounding"])
        self.compute_mode = tk.StringVar(value=self.original["compute_mode"])
        self.status_text = tk.StringVar(value="設定はこのPC内だけに保存されます。")
        self.nav_buttons: dict[str, tk.Button] = {}
        self.pages: dict[str, tk.Frame] = {}
        self._live_session: Any = None
        self._live_loading = False
        self._dict_entries: list[UserDictionaryEntry] = []

        self._configure_styles()
        self._build_layout()
        self._show_page(self.initial_tab)
        if self.quick_register and self.initial_tab == "dictionary":
            self.root.after(120, self._prepare_quick_register)
        else:
            self.root.after(100, lambda: self.nav_buttons[self.initial_tab].focus_set())

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass
        for style_name, _widget in (
            ("Yamatana.TCheckbutton", "TCheckbutton"),
            ("Yamatana.TRadiobutton", "TRadiobutton"),
        ):
            style.configure(
                style_name,
                background=TOKENS["surface"],
                foreground=TOKENS["ink"],
                font=("Segoe UI", 10),
                padding=(0, 5),
            )
            style.map(style_name, background=[("active", TOKENS["surface"])])
        style.configure("Yamatana.TCombobox", padding=6)
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=24)
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 9))

    def _build_layout(self) -> None:
        header = tk.Frame(self.root, bg=TOKENS["paper"], height=76)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(
            header, text=PRODUCT_NAME, bg=TOKENS["paper"], fg=TOKENS["ink"],
            font=("Segoe UI Semibold", 19),
        ).pack(anchor=tk.W, padx=28, pady=(14, 0))
        tk.Label(
            header,
            text=f"MOZC Ver {PRODUCT_VERSION}  ·  モードレス全角/半角フリー・ローカルAI設定",
            bg=TOKENS["paper"], fg=TOKENS["muted"], font=("Segoe UI", 9),
        ).pack(anchor=tk.W, padx=30, pady=(1, 0))
        tk.Frame(self.root, bg=TOKENS["rule"], height=1).pack(fill=tk.X)

        content = tk.Frame(self.root, bg=TOKENS["paper"])
        content.pack(fill=tk.BOTH, expand=True)
        nav = tk.Frame(content, bg=TOKENS["surface_alt"], width=196)
        nav.pack(side=tk.LEFT, fill=tk.Y)
        nav.pack_propagate(False)
        for key, label in self.CATEGORIES:
            button = tk.Button(
                nav, text=label, anchor=tk.W, relief=tk.FLAT, bd=0, padx=20, pady=12,
                bg=TOKENS["surface_alt"], fg=TOKENS["ink"],
                activebackground=TOKENS["surface"], activeforeground=TOKENS["accent"],
                font=("Segoe UI", 10), cursor="hand2",
                command=lambda page=key: self._show_page(page),
            )
            button.pack(fill=tk.X, padx=10, pady=(8 if key == "ai" else 0, 0))
            self.nav_buttons[key] = button

        self.page_host = tk.Frame(content, bg=TOKENS["surface"])
        self.page_host.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        for key, _label in self.CATEGORIES:
            page = tk.Frame(self.page_host, bg=TOKENS["surface"])
            page.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.pages[key] = page

        self._build_ai_page()
        self._build_live_lab_page()
        self._build_context_page()
        self._build_domain_page()
        self._build_dictionary_page()
        self._build_compute_page()
        self._build_diagnostics_page()

        footer = tk.Frame(self.root, bg=TOKENS["paper"], height=66)
        footer.pack(fill=tk.X)
        footer.pack_propagate(False)
        tk.Label(
            footer, textvariable=self.status_text, bg=TOKENS["paper"],
            fg=TOKENS["muted"], font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=24)
        self._button(footer, "キャンセル", self.root.destroy, False).pack(
            side=tk.RIGHT, padx=(0, 16), pady=12
        )
        self._button(footer, "保存", self._save, True).pack(
            side=tk.RIGHT, padx=(0, 8), pady=12
        )
        self._button(footer, "既定値に戻す", self._restore_defaults, False).pack(
            side=tk.RIGHT, padx=(0, 8), pady=12
        )

    def _page_heading(self, page: tk.Frame, title: str, description: str) -> tk.Frame:
        tk.Label(
            page, text=title, bg=TOKENS["surface"], fg=TOKENS["ink"],
            font=("Segoe UI Semibold", 16),
        ).pack(anchor=tk.W, padx=30, pady=(22, 3))
        tk.Label(
            page, text=description, bg=TOKENS["surface"], fg=TOKENS["muted"],
            font=("Segoe UI", 9), justify=tk.LEFT, wraplength=600,
        ).pack(anchor=tk.W, padx=30, pady=(0, 14))
        body = tk.Frame(page, bg=TOKENS["surface"])
        body.pack(fill=tk.BOTH, expand=True, padx=30)
        return body

    def _card(self, parent: tk.Widget, title: str, detail: str = "") -> tk.Frame:
        card = tk.Frame(
            parent, bg=TOKENS["surface"], highlightbackground=TOKENS["rule"],
            highlightthickness=1, padx=16, pady=12,
        )
        card.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            card, text=title, bg=TOKENS["surface"], fg=TOKENS["ink"],
            font=("Segoe UI Semibold", 10),
        ).pack(anchor=tk.W)
        if detail:
            tk.Label(
                card, text=detail, bg=TOKENS["surface"], fg=TOKENS["muted"],
                font=("Segoe UI", 9), justify=tk.LEFT, wraplength=580,
            ).pack(anchor=tk.W, pady=(3, 6))
        return card

    # --- Page 1: AI & Modeless ---
    def _build_ai_page(self) -> None:
        body = self._page_heading(
            self.pages["ai"],
            "AI・モードレス入力",
            "全角/半角を意識しない入力、Spaceなしライブ変換、人間の訂正優先を設定します。",
        )
        card = self._card(
            body, "AIモデルの常駐",
            "サインイン時にDual-Encoder 70Mモデルを読み込み、Keep-Aliveパイプ＋キャッシュ内積で超低遅延変換します。",
        )
        ttk.Checkbutton(
            card, text="Windowsへのサインイン後、自動的にAIも有効にする",
            variable=self.ai_autostart, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)

        modeless_card = self._card(
            body, "全角・半角を区別しないモードレス入力（v2.3 新機能）",
            "半角/全角キーの切り替えストレスをなくし、日本語と英語・数字・URLを自然に入力できます。",
        )
        ttk.Checkbutton(
            modeless_card,
            text="全角英数・全角スペースを自動排除し、英数字・記号・スペースを半角に統一する（Shift+Spaceで全角空白）",
            variable=self.modeless_halfwidth, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)
        ttk.Checkbutton(
            modeless_card,
            text="ひらがな入力のまま英単語・URL・コード・Shift英字をシームレスに半角変換する",
            variable=self.seamless_english, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)
        ttk.Checkbutton(
            modeless_card,
            text="ひらがな入力のままスペースで区切った英語フレーズを入力する",
            variable=self.auto_english_phrase, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)
        ttk.Checkbutton(
            modeless_card,
            text="ローマ字と英語の入力ミスを補正する",
            variable=self.typo_correction, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)
        ttk.Checkbutton(
            modeless_card,
            text="句読点も半角カンマ・ピリオド（, .）にする（エンジニア向け）",
            variable=self.halfwidth_punctuation, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)

        ux_card = self._card(
            body, "変換UXと安全ガード",
            "打鍵を止めないライブ変換と、人間の意図を守る3つの保護機能です。",
        )
        ttk.Checkbutton(
            ux_card, text="Spaceキーを押さずに入力中からリアルタイムAI変換する（キャッシュ専用・0.1ms）",
            variable=self.live_conversion, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)
        ttk.Checkbutton(
            ux_card, text="通常変換で全面カタカナに化ける誤変換をブロックする（外来語は維持）",
            variable=self.katakana_guard, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)
        ttk.Checkbutton(
            ux_card, text="人間が訂正した候補・文節区切りを記憶し、AIより常に最優先する",
            variable=self.user_correction_priority, style="Yamatana.TCheckbutton",
        ).pack(anchor=tk.W)

    # --- Page 2: Live Lab ---
    def _build_live_lab_page(self) -> None:
        body = self._page_heading(
            self.pages["live_lab"],
            "ライブ変換テスト",
            "Spaceキーなしで文脈変換を体験し、文節伸縮（Shift+←/→）と候補訂正の即時学習を確認できます。",
        )
        ctx_card = self._card(
            body, "確定済み文脈（先読み済み）",
            "入力欄に文脈と読みを入れるだけで、Spaceを押さずにリアルタイムで変換されます。",
        )
        self.live_context_var = tk.StringVar(value="役員が稟議書を")
        ctx_entry = tk.Entry(
            ctx_card, textvariable=self.live_context_var, font=("Segoe UI", 10),
            bg=TOKENS["paper"], fg=TOKENS["ink"], relief=tk.FLAT,
            highlightbackground=TOKENS["rule"], highlightthickness=1,
        )
        ctx_entry.pack(fill=tk.X, ipady=5)
        ctx_entry.bind("<KeyRelease>", self._on_live_context_change)

        tk.Label(
            ctx_card, text="読み（ひらがな入力・Space不要）", bg=TOKENS["surface"],
            fg=TOKENS["ink"], font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(10, 3))
        self.live_reading_var = tk.StringVar(value="けっさいされたしりょうをかくにんした")
        reading_entry = tk.Entry(
            ctx_card, textvariable=self.live_reading_var, font=("Segoe UI", 11),
            bg=TOKENS["paper"], fg=TOKENS["ink"], relief=tk.FLAT,
            highlightbackground=TOKENS["accent"], highlightthickness=1,
        )
        reading_entry.pack(fill=tk.X, ipady=6)
        reading_entry.bind("<KeyRelease>", self._on_live_reading_change)
        reading_entry.bind("<Shift-Left>", lambda _e: self._live_resize(-1))
        reading_entry.bind("<Shift-Right>", lambda _e: self._live_resize(1))
        reading_entry.bind("<Return>", lambda _e: self._live_commit())

        preview_card = self._card(body, "ライブ変換結果（文節クリック・伸縮・候補訂正）")
        self.live_preview_var = tk.StringVar(value="「エンジンを読み込む」または入力で開始")
        tk.Label(
            preview_card, textvariable=self.live_preview_var,
            bg=TOKENS["surface_alt"], fg=TOKENS["ink"],
            font=("Segoe UI Semibold", 14), anchor=tk.W, padx=12, pady=10,
        ).pack(fill=tk.X, pady=(4, 8))

        self.live_segments_frame = tk.Frame(preview_card, bg=TOKENS["surface"])
        self.live_segments_frame.pack(fill=tk.X, pady=(0, 6))

        self.live_candidates_frame = tk.Frame(preview_card, bg=TOKENS["surface"])
        self.live_candidates_frame.pack(fill=tk.X, pady=(0, 8))

        controls = tk.Frame(preview_card, bg=TOKENS["surface"])
        controls.pack(fill=tk.X)
        self._button(controls, "◀ 文節を縮める", lambda: self._live_resize(-1), False).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._button(controls, "文節を伸ばす ▶", lambda: self._live_resize(1), False).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._button(controls, "確定＆訂正学習 (Enter)", self._live_commit, True).pack(
            side=tk.RIGHT
        )

        self.live_telemetry_var = tk.StringVar(
            value="待機中（タブを開くとDual-Encoder 70Mをローカル読込します）"
        )
        tk.Label(
            body, textvariable=self.live_telemetry_var, bg=TOKENS["surface"],
            fg=TOKENS["muted"], font=("Consolas", 9), anchor=tk.W, justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(2, 0))

    def _ensure_live_session(self) -> Any:
        if self._live_session is not None:
            return self._live_session
        if self._live_loading:
            return None
        self._live_loading = True
        self.live_telemetry_var.set("Dual-Encoder 70M をローカル読込中...")
        self.root.update_idletasks()
        try:
            from ranker.live_conversion import LiveConversionSession
            from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker

            ranker = OnnxDualEncoderIMEReranker(
                settings=self._collect(), candidate_warmup_limit=0
            )
            self._live_session = LiveConversionSession(
                ranker, committed_text=self.live_context_var.get()
            )
            self._live_session.update_reading(
                self.live_reading_var.get(), allow_sync_warmup=True
            )
            self._render_live_lab()
        except Exception as exc:
            self.live_telemetry_var.set(f"ライブ変換エンジンを初期化できませんでした: {exc}")
        finally:
            self._live_loading = False
        return self._live_session

    def _on_live_context_change(self, _event: Any = None) -> None:
        session = self._ensure_live_session()
        if session is None:
            return
        session.set_committed_text(self.live_context_var.get())
        session.update_reading(self.live_reading_var.get(), allow_sync_warmup=True)
        self._render_live_lab()

    def _on_live_reading_change(self, _event: Any = None) -> None:
        session = self._ensure_live_session()
        if session is None:
            return
        session.update_reading(self.live_reading_var.get(), allow_sync_warmup=True)
        self._render_live_lab()

    def _live_focus_segment(self, index: int) -> None:
        if self._live_session is None:
            return
        self._live_session.focused_index = index
        self._render_live_lab()

    def _live_resize(self, delta: int) -> str:
        session = self._ensure_live_session()
        if session is not None:
            session.resize_segment(session.focused_index, delta)
            self._render_live_lab()
        return "break"

    def _live_select_candidate(self, seg_idx: int, cand_idx: int) -> None:
        session = self._ensure_live_session()
        if session is None:
            return
        session.select_candidate(seg_idx, cand_idx)
        self._render_live_lab()

    def _live_commit(self) -> str:
        session = self._ensure_live_session()
        if session is not None:
            committed = session.commit()
            if committed:
                self.live_context_var.set(session.committed_text)
                self.live_reading_var.set("")
                self.status_text.set(f"確定しました: 「{committed}」（訂正は即座に学習済み）")
            self._render_live_lab()
        return "break"

    def _render_live_lab(self) -> None:
        session = self._live_session
        if session is None:
            return
        self.live_preview_var.set(session.preview_text or "（読みを入力してください）")
        for child in self.live_segments_frame.winfo_children():
            child.destroy()
        for child in self.live_candidates_frame.winfo_children():
            child.destroy()

        for idx, seg in enumerate(session.segments):
            focused = idx == session.focused_index
            badge = " [固定]" if seg.boundary_resized or seg.user_locked else ""
            btn = tk.Button(
                self.live_segments_frame,
                text=f"{seg.surface}{badge}",
                command=lambda i=idx: self._live_focus_segment(i),
                relief=tk.FLAT,
                bg=TOKENS["accent"] if focused else TOKENS["surface_alt"],
                fg=TOKENS["accent_ink"] if focused else TOKENS["ink"],
                font=("Segoe UI Semibold" if focused else "Segoe UI", 9),
                padx=10, pady=4, cursor="hand2",
            )
            btn.pack(side=tk.LEFT, padx=(0, 6))

        if session.segments:
            f_idx = min(session.focused_index, len(session.segments) - 1)
            seg = session.segments[f_idx]
            tk.Label(
                self.live_candidates_frame, text="候補:", bg=TOKENS["surface"],
                fg=TOKENS["muted"], font=("Segoe UI", 9),
            ).pack(side=tk.LEFT, padx=(0, 6))
            for c_idx, cand in enumerate(seg.candidates[:6]):
                active = c_idx == seg.selected_index
                c_btn = tk.Button(
                    self.live_candidates_frame,
                    text=cand,
                    command=lambda s=f_idx, c=c_idx: self._live_select_candidate(s, c),
                    relief=tk.FLAT,
                    highlightbackground=TOKENS["rule"], highlightthickness=1,
                    bg=TOKENS["surface_alt"] if active else TOKENS["surface"],
                    fg=TOKENS["accent"] if active else TOKENS["ink"],
                    font=("Segoe UI Semibold" if active else "Segoe UI", 9),
                    padx=8, pady=3, cursor="hand2",
                )
                c_btn.pack(side=tk.LEFT, padx=(0, 5))

        m = session.last_metrics
        stats = session.ranker.cache_stats() if hasattr(session.ranker, "cache_stats") else {}
        hit_rate = stats.get("candidate_hit_rate", 1.0) * 100.0
        blocks = stats.get("katakana_blocks", 0)
        corrs = stats.get("user_corrections_count", 0)
        self.live_telemetry_var.set(
            f"遅延: {m.latency_ms:.2f} ms | キャッシュ: {'HIT' if m.cache_hit else 'WARMING'} "
            f"(候補ヒット率 {hit_rate:.0f}%) | カタカナ防止: {blocks}回 | 訂正学習: {corrs}件"
        )

    # --- Page 3: Context ---
    def _build_context_page(self) -> None:
        body = self._page_heading(
            self.pages["context"], "文脈", "直前の文章を候補順位の判断に使う範囲を指定します。",
        )
        card = self._card(
            body, "文章の文脈を使う",
            "文脈は推論中だけメモリで処理され、本文としてログや設定ファイルには保存されません。",
        )
        ttk.Checkbutton(
            card, text="直前文脈をAI変換に使用する", variable=self.context_enabled,
            style="Yamatana.TCheckbutton", command=self._sync_context_state,
        ).pack(anchor=tk.W)
        tk.Label(
            card, text="保持する最大文字数", bg=TOKENS["surface"], fg=TOKENS["ink"],
            font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(12, 4))
        self.context_combo = ttk.Combobox(
            card, textvariable=self.context_chars,
            values=[str(value) for value in CONTEXT_LENGTHS if value > 0],
            state="readonly", width=18, style="Yamatana.TCombobox",
        )
        self.context_combo.pack(anchor=tk.W)
        tk.Label(
            card, text="推奨: 128文字。長くすると判断材料が増えますが、処理時間も増えます。",
            bg=TOKENS["surface"], fg=TOKENS["muted"], font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(5, 0))
        self._sync_context_state()

    # --- Page 4: Domain & Custom Instruction ---
    def _build_domain_page(self) -> None:
        body = self._page_heading(
            self.pages["domain"],
            "専門分野・カスタム指示",
            "文書の種類と表記ルールを自然な日本語で指示できます（表記置換・禁止語・文体・数字幅・JIS長音など対応）。",
        )
        card = self._card(
            body, "文書の分野と追加指示",
            "入力した指示はリアルタイムで解析され、どのルールが反映されるかを下のプレビューで確認できます。",
        )
        self.domain_by_label = {label: key for key, (label, _prompt) in DOMAIN_PRESETS.items()}
        self.domain_label = tk.StringVar(value=DOMAIN_PRESETS[self.document_domain.get()][0])
        domain_combo = ttk.Combobox(
            card, textvariable=self.domain_label, values=list(self.domain_by_label),
            state="readonly", width=28, style="Yamatana.TCombobox",
        )
        domain_combo.pack(anchor=tk.W)
        domain_combo.bind("<<ComboboxSelected>>", self._domain_changed)

        tk.Label(
            card, text="追加の指示（任意、最大500文字）", bg=TOKENS["surface"],
            fg=TOKENS["ink"], font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(12, 4))
        self.custom_instruction = tk.Text(
            card, height=5, wrap=tk.WORD, undo=True, relief=tk.FLAT, bd=0,
            highlightbackground=TOKENS["rule"], highlightcolor=TOKENS["accent"],
            highlightthickness=1, bg=TOKENS["paper"], fg=TOKENS["ink"],
            insertbackground=TOKENS["ink"], font=("Segoe UI", 10), padx=10, pady=8,
        )
        self.custom_instruction.pack(fill=tk.X)
        self.custom_instruction.insert("1.0", self.original["custom_instruction"])
        self.custom_instruction.bind("<KeyRelease>", self._refresh_custom_rule_preview)

        tk.Label(
            card,
            text="例: コト ことは全て事表記です。「出来る」は使わず「できる」。ひらがな多め。数字は半角統一。",
            bg=TOKENS["surface"], fg=TOKENS["muted"], font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(5, 0))

        preview_card = self._card(
            body, "認識されたルール（リアルタイム解析プレビュー）",
            "ここに出たルールは保存した瞬間にAI変換へ即時反映されます。",
        )
        self.custom_rule_badges_var = tk.StringVar(value="")
        tk.Label(
            preview_card, textvariable=self.custom_rule_badges_var,
            bg=TOKENS["badge_bg"], fg=TOKENS["badge_fg"],
            font=("Segoe UI", 9), justify=tk.LEFT, anchor=tk.W,
            wraplength=580, padx=10, pady=8,
        ).pack(fill=tk.X, pady=(2, 0))
        self._refresh_custom_rule_preview()

    def _refresh_custom_rule_preview(self, _event: Any = None) -> None:
        text = self.custom_instruction.get("1.0", tk.END).strip()
        if not text:
            self.custom_rule_badges_var.set("カスタム指示は未入力です（専門分野プリセットのみ適用されます）。")
            return
        badges = describe_custom_instruction_profile(text)
        if not badges:
            self.custom_rule_badges_var.set("自由文脈ヒントとしてDual-Encoderへ渡されます。")
        else:
            self.custom_rule_badges_var.set("  ✓ " + "\n  ✓ ".join(badges))

    # --- Page 5: Modern Dictionary & Quick Register ---
    def _build_dictionary_page(self) -> None:
        body = self._page_heading(
            self.pages["dictionary"],
            "辞書・単語登録",
            "最速3秒で単語を登録・一括取り込みでき、再起動不要でMozcとAI変換の両方に即時反映されます。",
        )
        top_bar = tk.Frame(body, bg=TOKENS["surface"])
        top_bar.pack(fill=tk.X, pady=(0, 8))
        ttk.Checkbutton(
            top_bar, text="内蔵ローカル辞書に基づく表記チェックを有効にする",
            variable=self.lexical_grounding, style="Yamatana.TCheckbutton",
        ).pack(side=tk.LEFT)
        db_candidates = [
            ROOT / "data" / "massive_homophone_database.json",
            Path(getattr(sys, "_MEIPASS", ROOT)) / "data" / "massive_homophone_database.json",
        ]
        db_path = next((path for path in db_candidates if path.exists()), None)
        state = f"認識済み · {db_path.stat().st_size / (1024 * 1024):.1f} MB" if db_path else "辞書ファイル未検出"
        tk.Label(
            top_bar, text=state, bg=TOKENS["surface"],
            fg=TOKENS["success"] if db_path else TOKENS["error"],
            font=("Segoe UI Semibold", 9),
        ).pack(side=tk.RIGHT)

        self.dict_notebook = ttk.Notebook(body)
        self.dict_notebook.pack(fill=tk.BOTH, expand=True)

        # Sub-tab 1: Quick Register & Search List
        tab_quick = tk.Frame(self.dict_notebook, bg=TOKENS["surface"], padx=10, pady=10)
        self.dict_notebook.add(tab_quick, text="  クイック登録・一覧  ")

        form = tk.Frame(tab_quick, bg=TOKENS["paper"], highlightbackground=TOKENS["rule"], highlightthickness=1, padx=10, pady=10)
        form.pack(fill=tk.X, pady=(0, 10))
        row1 = tk.Frame(form, bg=TOKENS["paper"])
        row1.pack(fill=tk.X)

        self.dict_reading_var = tk.StringVar()
        self.dict_word_var = tk.StringVar()
        self.dict_pos_var = tk.StringVar(value=POS_CHOICES[0])
        self.dict_comment_var = tk.StringVar()

        tk.Label(row1, text="よみ", bg=TOKENS["paper"], fg=TOKENS["ink"], font=("Segoe UI Semibold", 9)).pack(side=tk.LEFT)
        self.dict_reading_entry = tk.Entry(
            row1, textvariable=self.dict_reading_var, width=16, font=("Segoe UI", 10),
            bg=TOKENS["surface"], relief=tk.FLAT, highlightbackground=TOKENS["rule"], highlightthickness=1,
        )
        self.dict_reading_entry.pack(side=tk.LEFT, padx=(6, 10), ipady=4)

        tk.Label(row1, text="単語", bg=TOKENS["paper"], fg=TOKENS["ink"], font=("Segoe UI Semibold", 9)).pack(side=tk.LEFT)
        self.dict_word_entry = tk.Entry(
            row1, textvariable=self.dict_word_var, width=20, font=("Segoe UI", 10),
            bg=TOKENS["surface"], relief=tk.FLAT, highlightbackground=TOKENS["rule"], highlightthickness=1,
        )
        self.dict_word_entry.pack(side=tk.LEFT, padx=(6, 10), ipady=4)

        tk.Label(row1, text="品詞", bg=TOKENS["paper"], fg=TOKENS["ink"], font=("Segoe UI Semibold", 9)).pack(side=tk.LEFT)
        ttk.Combobox(
            row1, textvariable=self.dict_pos_var, values=list(POS_CHOICES),
            state="readonly", width=10,
        ).pack(side=tk.LEFT, padx=(6, 10))

        self._button(row1, "登録 (Enter)", self._on_dict_add, True).pack(side=tk.RIGHT)

        row2 = tk.Frame(form, bg=TOKENS["paper"])
        row2.pack(fill=tk.X, pady=(8, 0))
        tk.Label(row2, text="メモ（任意）", bg=TOKENS["paper"], fg=TOKENS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        comment_entry = tk.Entry(
            row2, textvariable=self.dict_comment_var, font=("Segoe UI", 9),
            bg=TOKENS["surface"], relief=tk.FLAT, highlightbackground=TOKENS["rule"], highlightthickness=1,
        )
        comment_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 10), ipady=3)
        self._button(row2, "クリップボードから貼付", self._fill_word_from_clipboard, False).pack(side=tk.RIGHT)

        for entry_w in (self.dict_reading_entry, self.dict_word_entry, comment_entry):
            entry_w.bind("<Return>", lambda _e: self._on_dict_add())

        search_row = tk.Frame(tab_quick, bg=TOKENS["surface"])
        search_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(search_row, text="検索:", bg=TOKENS["surface"], fg=TOKENS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.dict_search_var = tk.StringVar()
        search_entry = tk.Entry(
            search_row, textvariable=self.dict_search_var, width=26, font=("Segoe UI", 9),
            bg=TOKENS["paper"], relief=tk.FLAT, highlightbackground=TOKENS["rule"], highlightthickness=1,
        )
        search_entry.pack(side=tk.LEFT, padx=(6, 10), ipady=3)
        search_entry.bind("<KeyRelease>", lambda _e: self._refresh_dict_tree())
        self.dict_count_var = tk.StringVar(value="0件")
        tk.Label(search_row, textvariable=self.dict_count_var, bg=TOKENS["surface"], fg=TOKENS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self._button(search_row, "選択を削除", self._on_dict_delete, False).pack(side=tk.RIGHT)

        tree_frame = tk.Frame(tab_quick, bg=TOKENS["surface"])
        tree_frame.pack(fill=tk.BOTH, expand=True)
        self.dict_tree = ttk.Treeview(
            tree_frame, columns=("reading", "word", "pos", "comment"), show="headings", selectmode="extended",
        )
        self.dict_tree.heading("reading", text="よみ")
        self.dict_tree.heading("word", text="単語")
        self.dict_tree.heading("pos", text="品詞")
        self.dict_tree.heading("comment", text="メモ")
        self.dict_tree.column("reading", width=130)
        self.dict_tree.column("word", width=180)
        self.dict_tree.column("pos", width=90)
        self.dict_tree.column("comment", width=180)
        scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.dict_tree.yview)
        self.dict_tree.configure(yscrollcommand=scroll.set)
        self.dict_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Sub-tab 2: Bulk Import / Export
        tab_bulk = tk.Frame(self.dict_notebook, bg=TOKENS["surface"], padx=10, pady=10)
        self.dict_notebook.add(tab_bulk, text="  一括インポート / TSV  ")
        tk.Label(
            tab_bulk,
            text="TSV / CSV / スペース区切り（例: ふみおり<Tab>Fumiori<Tab>固有名詞）を貼り付けて一括登録できます。",
            bg=TOKENS["surface"], fg=TOKENS["muted"], font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(0, 6))
        self.bulk_text = tk.Text(
            tab_bulk, height=11, wrap=tk.NONE, font=("Consolas", 10),
            bg=TOKENS["paper"], fg=TOKENS["ink"], relief=tk.FLAT,
            highlightbackground=TOKENS["rule"], highlightthickness=1, padx=8, pady=6,
        )
        self.bulk_text.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        bulk_btns = tk.Frame(tab_bulk, bg=TOKENS["surface"])
        bulk_btns.pack(fill=tk.X)
        self._button(bulk_btns, "ファイル読込 (.tsv/.txt)", self._on_bulk_load_file, False).pack(side=tk.LEFT, padx=(0, 8))
        self._button(bulk_btns, "TSVエクスポート", self._on_bulk_export, False).pack(side=tk.LEFT)
        self._button(bulk_btns, "一括登録を実行", self._on_bulk_import, True).pack(side=tk.RIGHT)

        # Sub-tab 3: AI Learned Corrections (user_corrections)
        tab_corr = tk.Frame(self.dict_notebook, bg=TOKENS["surface"], padx=10, pady=10)
        self.dict_notebook.add(tab_corr, text="  AI訂正学習（自動記憶）  ")
        corr_top = tk.Frame(tab_corr, bg=TOKENS["surface"])
        corr_top.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            corr_top,
            text="変換時に人間が直した履歴です。よく使う語は「永続辞書へ昇格」できます。",
            bg=TOKENS["surface"], fg=TOKENS["muted"], font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)
        self._button(corr_top, "再読込", self._refresh_corrections_tree, False).pack(side=tk.RIGHT)
        self._button(corr_top, "削除", self._on_correction_delete, False).pack(side=tk.RIGHT, padx=(0, 6))
        self._button(corr_top, "永続辞書へ昇格", self._on_correction_promote, True).pack(side=tk.RIGHT, padx=(0, 6))

        corr_frame = tk.Frame(tab_corr, bg=TOKENS["surface"])
        corr_frame.pack(fill=tk.BOTH, expand=True)
        self.corr_tree = ttk.Treeview(
            corr_frame, columns=("reading", "context", "preferred", "hits"), show="headings",
        )
        self.corr_tree.heading("reading", text="よみ")
        self.corr_tree.heading("context", text="直前文脈")
        self.corr_tree.heading("preferred", text="優先表記")
        self.corr_tree.heading("hits", text="回数")
        self.corr_tree.column("reading", width=110)
        self.corr_tree.column("context", width=220)
        self.corr_tree.column("preferred", width=150)
        self.corr_tree.column("hits", width=55, anchor=tk.CENTER)
        cscroll = ttk.Scrollbar(corr_frame, orient=tk.VERTICAL, command=self.corr_tree.yview)
        self.corr_tree.configure(yscrollcommand=cscroll.set)
        self.corr_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        cscroll.pack(side=tk.RIGHT, fill=tk.Y)

        self._reload_dictionary_entries()
        self._refresh_corrections_tree()

    def _prepare_quick_register(self) -> None:
        self._fill_word_from_clipboard(silent=True)
        if self.dict_word_var.get().strip():
            self.dict_reading_entry.focus_set()
        else:
            self.dict_reading_entry.focus_set()

    def _fill_word_from_clipboard(self, silent: bool = False) -> None:
        try:
            clip = self.root.clipboard_get().strip()
        except tk.TclError:
            if not silent:
                self.status_text.set("クリップボードにテキストがありません。")
            return
        if clip and "\n" not in clip and "\r" not in clip and len(clip) <= 32:
            self.dict_word_var.set(clip)
            self.dict_reading_entry.focus_set()
            if not silent:
                self.status_text.set(f"クリップボードから「{clip}」を貼り付けました。よみを入力してEnterで登録できます。")
        elif not silent:
            self.status_text.set("クリップボードの内容が長すぎるか複数行です（32文字以内の単語を推奨）。")

    def _sync_ranker_async(self, command: str) -> None:
        def _worker() -> None:
            try:
                from client.windows_pipe import send_control_command
                send_control_command(PIPE_NAME, command, timeout_ms=1500)
            except Exception:
                pass
        threading.Thread(target=_worker, daemon=True).start()

    def _reload_dictionary_entries(self) -> None:
        self._dict_entries = load_user_dictionary(self.user_dict_path)
        self._refresh_dict_tree()

    def _refresh_dict_tree(self) -> None:
        query = self.dict_search_var.get().strip().lower()
        for item in self.dict_tree.get_children():
            self.dict_tree.delete(item)
        shown = 0
        for entry in self._dict_entries:
            if query and query not in entry.reading.lower() and query not in entry.word.lower() and query not in entry.comment.lower():
                continue
            self.dict_tree.insert("", tk.END, values=(entry.reading, entry.word, entry.pos, entry.comment))
            shown += 1
        self.dict_count_var.set(f"{shown} / {len(self._dict_entries)}件")

    def _on_dict_add(self) -> None:
        try:
            entry, entries = add_user_dictionary_entry(
                self.dict_reading_var.get(),
                self.dict_word_var.get(),
                self.dict_pos_var.get(),
                self.dict_comment_var.get(),
                path=self.user_dict_path,
            )
        except ValueError as exc:
            messagebox.showwarning(PRODUCT_NAME, str(exc), parent=self.root)
            return
        self._dict_entries = entries
        self.dict_reading_var.set("")
        self.dict_word_var.set("")
        self.dict_comment_var.set("")
        self._refresh_dict_tree()
        self.dict_reading_entry.focus_set()
        self._sync_ranker_async("sync_user_dictionary")
        self.status_text.set(f"登録しました: 「{entry.reading}」→「{entry.word}」（再起動不要・即時反映済み）")

    def _on_dict_delete(self) -> None:
        selected = self.dict_tree.selection()
        if not selected:
            return
        for item_id in selected:
            values = self.dict_tree.item(item_id, "values")
            if len(values) >= 2:
                self._dict_entries = delete_user_dictionary_entry(
                    values[0], values[1], path=self.user_dict_path
                )
        self._refresh_dict_tree()
        self._sync_ranker_async("sync_user_dictionary")
        self.status_text.set(f"{len(selected)}件を削除しました（即時反映済み）。")

    def _on_bulk_load_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="辞書ファイルを選択",
            filetypes=[("TSV/テキスト", "*.tsv *.txt *.csv"), ("すべて", "*.*")],
        )
        if not path:
            return
        try:
            content = Path(path).read_text(encoding="utf-8-sig")
        except OSError as exc:
            messagebox.showerror(PRODUCT_NAME, f"ファイルを読み込めませんでした:\n{exc}", parent=self.root)
            return
        self.bulk_text.delete("1.0", tk.END)
        self.bulk_text.insert("1.0", content)

    def _on_bulk_import(self) -> None:
        raw = self.bulk_text.get("1.0", tk.END)
        added, errors, entries = import_bulk_dictionary_text(raw, path=self.user_dict_path)
        self._dict_entries = entries
        self._refresh_dict_tree()
        if added:
            self._sync_ranker_async("sync_user_dictionary")
        msg = f"{added}件を一括登録しました（即時反映済み）。"
        if errors:
            msg += f"\n\nスキップされた行 ({len(errors)}件):\n" + "\n".join(errors[:6])
            messagebox.showwarning(PRODUCT_NAME, msg, parent=self.root)
        else:
            messagebox.showinfo(PRODUCT_NAME, msg, parent=self.root)
        self.status_text.set(f"一括登録: {added}件追加しました。")

    def _on_bulk_export(self) -> None:
        if not self._dict_entries:
            messagebox.showinfo(PRODUCT_NAME, "エクスポートする単語がありません。", parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="TSV形式でエクスポート",
            defaultextension=".tsv",
            initialfile="fumiori_user_dictionary.tsv",
            filetypes=[("TSVファイル (Mozc/Google互換)", "*.tsv"), ("テキスト", "*.txt")],
        )
        if not path:
            return
        try:
            Path(path).write_text(export_dictionary_tsv(self._dict_entries), encoding="utf-8")
            self.status_text.set(f"{len(self._dict_entries)}件をエクスポートしました: {Path(path).name}")
        except OSError as exc:
            messagebox.showerror(PRODUCT_NAME, f"保存できませんでした:\n{exc}", parent=self.root)

    def _open_correction_store(self) -> PersistentEmbeddingStore:
        store_path = product_data_dir() / "candidate_embeddings.sqlite3"
        return PersistentEmbeddingStore(store_path, model_key="ui-reader")

    def _refresh_corrections_tree(self) -> None:
        for item in self.corr_tree.get_children():
            self.corr_tree.delete(item)
        store = self._open_correction_store()
        try:
            rows = store.list_user_corrections_detailed(limit=300)
        finally:
            store.close()
        for row in rows:
            self.corr_tree.insert(
                "", tk.END,
                values=(row["reading"], row["context_key"] or "（文脈なし）", row["preferred_surface"], row["hits"]),
            )

    def _on_correction_promote(self) -> None:
        selected = self.corr_tree.selection()
        if not selected:
            return
        promoted = 0
        for item_id in selected:
            values = self.corr_tree.item(item_id, "values")
            if len(values) >= 3:
                try:
                    _, self._dict_entries = add_user_dictionary_entry(
                        values[0], values[2], "名詞", "訂正学習から昇格", path=self.user_dict_path
                    )
                    promoted += 1
                except ValueError:
                    pass
        if promoted:
            self._refresh_dict_tree()
            self._sync_ranker_async("sync_user_dictionary")
            self.status_text.set(f"{promoted}件を永続ユーザー辞書へ昇格しました（即時反映済み）。")

    def _on_correction_delete(self) -> None:
        selected = self.corr_tree.selection()
        if not selected:
            return
        store = self._open_correction_store()
        try:
            for item_id in selected:
                values = self.corr_tree.item(item_id, "values")
                if len(values) >= 2:
                    ctx = "" if values[1] == "（文脈なし）" else values[1]
                    store.delete_user_correction(values[0], ctx)
        finally:
            store.close()
        self._refresh_corrections_tree()
        self.status_text.set(f"訂正学習を{len(selected)}件削除しました。")

    # --- Page 6: Compute ---
    def _build_compute_page(self) -> None:
        body = self._page_heading(
            self.pages["compute"], "演算", "AIモデルをどのデバイスで実行するか選択します。",
        )
        card = self._card(
            body, "実行デバイス",
            "自動選択が推奨です。CUDA GPUが無い環境では高速・高精度なCPU FP16（約7ms）を使用します。",
        )
        for value, label in COMPUTE_MODES.items():
            ttk.Radiobutton(
                card, text=label, value=value, variable=self.compute_mode,
                style="Yamatana.TRadiobutton",
            ).pack(anchor=tk.W)
        tk.Label(
            card, text="設定変更時、AIがONならモデルを一度再起動します。IMEはその間も通常変換できます。",
            bg=TOKENS["surface"], fg=TOKENS["muted"], font=("Segoe UI", 9),
            wraplength=560, justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(8, 0))

    # --- Page 7: Diagnostics & Live Performance Monitor ---
    def _build_diagnostics_page(self) -> None:
        body = self._page_heading(
            self.pages["diagnostics"],
            "診断・性能・プライバシー",
            "すべてのAI処理はこのPCの中で完結し、ライブ変換の応答性能をリアルタイムに確認できます。",
        )
        perf = self._card(body, "ライブ性能モニター（Keep-Alive IPC & キャッシュ統計）")
        self.diag_metrics_var = tk.StringVar(value="読み込み中...")
        tk.Label(
            perf, textvariable=self.diag_metrics_var,
            bg=TOKENS["surface_alt"], fg=TOKENS["ink"],
            font=("Consolas", 9), justify=tk.LEFT, anchor=tk.W, padx=12, pady=10,
        ).pack(fill=tk.X, pady=(4, 8))
        self._button(perf, "最新状態に更新", self._refresh_diagnostics, False).pack(anchor=tk.W)

        if sys.platform == "win32":
            strip = self._card(
                body, "入力補助バー",
                "サンプルの入力補助バーをマウスポインターの近くに5秒間表示します。",
            )
            self._button(strip, "入力補助バーをテスト表示", self._preview_input_strip, False).pack(
                anchor=tk.W
            )

        card = self._card(
            body, "収集しない設計",
            "入力内容、前後の文脈、変換候補、利用統計、端末情報を外部へ送信・収集しません。ネット接続なしでもAI変換できます。",
        )
        self._button(card, "プライバシーポリシーを開く", self._open_privacy, False).pack(
            anchor=tk.W, pady=(2, 0)
        )
        paths = self._card(body, "ローカル保存先")
        tk.Label(
            paths, text=f"設定・辞書・ログ: {product_data_dir()}", bg=TOKENS["surface"],
            fg=TOKENS["muted"], font=("Consolas", 9), wraplength=560, justify=tk.LEFT,
        ).pack(anchor=tk.W)
        self._button(paths, "フォルダーを開く", self._open_data_dir, False).pack(
            anchor=tk.W, pady=(8, 0)
        )
        self._refresh_diagnostics()

    def _preview_input_strip(self) -> None:
        renderer = ROOT.parent / "mozc_renderer.exe"
        if not getattr(sys, "frozen", False):
            outputs = ROOT / "build" / "mozc-src" / "src" / "bazel-out"
            renderer = max(
                outputs.glob("*/bin/renderer/win32/win32_renderer_main.exe"),
                key=lambda path: path.stat().st_mtime_ns,
                default=renderer,
            )
        try:
            preview = subprocess.Popen([str(renderer), "--fumiori-input-strip-preview"])
        except OSError:
            self.status_text.set("入力補助バーの描画プログラムを起動できませんでした。")
            return

        def check_preview() -> None:
            result = preview.poll()
            if result is None:
                self.root.after(250, check_preview)
            elif result == 0:
                self.status_text.set("入力補助バーのテスト表示が終了しました。")
            else:
                self.status_text.set("入力補助バーを表示できませんでした。")

        self.status_text.set("入力補助バーのテスト表示を実行中です。")
        self.root.after(250, check_preview)

    def _refresh_diagnostics(self) -> None:
        status_path = product_data_dir() / "ai_ime_status.json"
        if not status_path.exists():
            self.diag_metrics_var.set("AIサーバーは現在停止中です（トレイアイコンからONにしてください）。")
            return
        try:
            data = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.diag_metrics_var.set("ステータスファイルを読み込めませんでした。")
            return
        state = data.get("state", "unknown")
        p50 = data.get("ipc_p50_ms")
        p95 = data.get("ipc_p95_ms")
        reqs = data.get("requests", 0)
        ime_reqs = data.get("ime_requests", 0)
        cs = data.get("cache_stats") or {}
        hit_rate = float(cs.get("candidate_hit_rate", 1.0)) * 100.0
        ram_words = cs.get("candidate_cache_size", 0)
        kb = cs.get("katakana_blocks", 0)
        cr = cs.get("custom_rule_hits", 0)
        ml = cs.get("modeless_hits", 0)
        ud = cs.get("user_dict_hits", 0)
        uc = cs.get("user_corrections_count", 0)
        arch = cs.get("model_architecture", "v1")
        english = cs.get("english_auto_hits", 0)
        corrections = cs.get("typo_correction_hits", 0)
        p50_str = f"{p50:.3f} ms" if isinstance(p50, (int, float)) else "計測待ち"
        p95_str = f"{p95:.3f} ms" if isinstance(p95, (int, float)) else "計測待ち"
        self.diag_metrics_var.set(
            f"状態: {state.upper()}  |  総リクエスト: {reqs} (明示変換: {ime_reqs})\n"
            f"IPC 応答速度: p50 = {p50_str}  /  p95 = {p95_str}\n"
            f"候補キャッシュ: ヒット率 {hit_rate:.1f}%  (RAM常駐: {ram_words:,}語)\n"
            f"安全・拡張発動: カタカナ防止 {kb}回 | カスタム指示 {cr}回 | モードレス英数 {ml}回 | 辞書 {ud}回 | 訂正学習 {uc}件\n"
            f"モデル: {arch} | AIの英語継続判定: {english}回 | AIの誤字補正: {corrections}回"
        )

    def _button(self, parent: tk.Widget, label: str, command: Any, primary: bool) -> tk.Button:
        background = TOKENS["accent"] if primary else TOKENS["surface"]
        foreground = TOKENS["accent_ink"] if primary else TOKENS["ink"]
        active = TOKENS["accent_active"] if primary else TOKENS["surface_alt"]
        return tk.Button(
            parent, text=label, command=command, relief=tk.FLAT, bd=0,
            highlightbackground=TOKENS["rule"], highlightthickness=1,
            bg=background, fg=foreground, activebackground=active,
            activeforeground=foreground, font=("Segoe UI Semibold", 9),
            padx=14, pady=7, cursor="hand2", takefocus=True,
        )

    def _show_page(self, key: str) -> None:
        self.pages[key].tkraise()
        for page, button in self.nav_buttons.items():
            selected = page == key
            button.configure(
                bg=TOKENS["surface"] if selected else TOKENS["surface_alt"],
                fg=TOKENS["accent"] if selected else TOKENS["ink"],
                font=("Segoe UI Semibold" if selected else "Segoe UI", 10),
            )
        if key == "live_lab":
            self.root.after(40, self._ensure_live_session)
        elif key == "diagnostics":
            self._refresh_diagnostics()
        elif key == "dictionary":
            self._reload_dictionary_entries()

    def _sync_context_state(self) -> None:
        self.context_combo.configure(state="readonly" if self.context_enabled.get() else "disabled")

    def _domain_changed(self, _event: Any = None) -> None:
        self.document_domain.set(self.domain_by_label.get(self.domain_label.get(), "general"))

    def _collect(self) -> dict[str, Any]:
        self._domain_changed()
        data = {
            "ai_autostart": self.ai_autostart.get(),
            "live_conversion": self.live_conversion.get(),
            "katakana_guard": self.katakana_guard.get(),
            "user_correction_priority": self.user_correction_priority.get(),
            "modeless_halfwidth": self.modeless_halfwidth.get(),
            "auto_english_phrase": self.auto_english_phrase.get(),
            "typo_correction": self.typo_correction.get(),
            "typo_auto_commit_live": self.original["typo_auto_commit_live"],
            "seamless_english": self.seamless_english.get(),
            "halfwidth_punctuation": self.halfwidth_punctuation.get(),
            "context_enabled": self.context_enabled.get(),
            "context_chars": int(self.context_chars.get()) if self.context_enabled.get() else 0,
            "document_domain": self.document_domain.get(),
            "custom_instruction": self.custom_instruction.get("1.0", tk.END).strip(),
            "lexical_grounding": self.lexical_grounding.get(),
            "compute_mode": self.compute_mode.get(),
        }
        return normalize_settings(data)

    def _save(self) -> None:
        try:
            settings = self._collect()
            if settings["document_domain"] == "custom" and not settings["custom_instruction"]:
                self._show_page("domain")
                self.custom_instruction.focus_set()
                messagebox.showerror(
                    PRODUCT_NAME, "カスタム分野を使う場合は、追加の指示を入力してください。",
                    parent=self.root,
                )
                return
            save_settings(settings, self.settings_path)
            self._sync_ranker_async("reload_settings")
            self.status_text.set("保存しました。AIがONの場合は自動的に反映されます。")
            self.root.after(650, self.root.destroy)
        except (OSError, ValueError) as exc:
            self.status_text.set("保存できませんでした。")
            messagebox.showerror(PRODUCT_NAME, f"設定を保存できませんでした。\n\n{exc}", parent=self.root)

    def _restore_defaults(self) -> None:
        defaults = dict(DEFAULT_SETTINGS)
        self.ai_autostart.set(defaults["ai_autostart"])
        self.live_conversion.set(defaults["live_conversion"])
        self.katakana_guard.set(defaults["katakana_guard"])
        self.user_correction_priority.set(defaults["user_correction_priority"])
        self.modeless_halfwidth.set(defaults["modeless_halfwidth"])
        self.auto_english_phrase.set(defaults["auto_english_phrase"])
        self.typo_correction.set(defaults["typo_correction"])
        self.seamless_english.set(defaults["seamless_english"])
        self.halfwidth_punctuation.set(defaults["halfwidth_punctuation"])
        self.context_enabled.set(defaults["context_enabled"])
        self.context_chars.set(str(defaults["context_chars"]))
        self.document_domain.set(defaults["document_domain"])
        self.domain_label.set(DOMAIN_PRESETS[defaults["document_domain"]][0])
        self.lexical_grounding.set(defaults["lexical_grounding"])
        self.compute_mode.set(defaults["compute_mode"])
        self.custom_instruction.delete("1.0", tk.END)
        self._refresh_custom_rule_preview()
        self._sync_context_state()
        self.status_text.set("既定値に戻しました。保存すると反映されます。")

    def _open_privacy(self) -> None:
        bundle_root = Path(getattr(sys, "_MEIPASS", ROOT))
        candidates = [
            bundle_root / "documents" / "PRIVACY_POLICY_JA.txt",
            ROOT / "documents" / "PRIVACY_POLICY_JA.txt",
            ROOT / "docs" / "PRIVACY_POLICY_JA.txt",
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            messagebox.showinfo(
                PRODUCT_NAME,
                "本製品は入力内容、文脈、候補、利用統計、端末情報を外部へ送信・収集しません。",
                parent=self.root,
            )
            return
        os.startfile(path)  # type: ignore[attr-defined]

    def _open_data_dir(self) -> None:
        directory = product_data_dir()
        directory.mkdir(parents=True, exist_ok=True)
        os.startfile(directory)  # type: ignore[attr-defined]

    def run(self) -> int:
        self.root.mainloop()
        return 0


def main(
    settings_path: Optional[str | Path] = None,
    *,
    initial_tab: str = "ai",
    quick_register: bool = False,
) -> int:
    return SettingsWindow(
        settings_path=settings_path,
        initial_tab=initial_tab,
        quick_register=quick_register,
    ).run()


if __name__ == "__main__":
    raise SystemExit(main())
