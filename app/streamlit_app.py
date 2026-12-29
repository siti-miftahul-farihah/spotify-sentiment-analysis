

from __future__ import annotations

import csv
import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from html import escape
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.common import LABELS, PredictionResult  # noqa: E402
from src.inference.registry import ModelRegistry  # noqa: E402

BILSTM_MODEL = "bilstm_attention"
INDOBERT_MODEL = "indobert"
MODEL_ORDER: tuple[str, str] = (BILSTM_MODEL, INDOBERT_MODEL)
SELECTOR_ORDER: tuple[str, str] = (INDOBERT_MODEL, BILSTM_MODEL)
SPLITS: tuple[str, str] = ("validation", "test")
SPLIT_LABELS: dict[str, str] = {"validation": "Validation", "test": "Test"}
SPLIT_SHORT: dict[str, str] = {"validation": "Val", "test": "Test"}

MANIFEST_PATH = "data/processed/audit/preprocessing_manifest.json"
LABEL_DISPLAY: dict[str, str] = {
    "negative": "Negatif",
    "neutral": "Netral",
    "positive": "Positif",
}
LABEL_COLORS: dict[str, str] = {
    "negative": "#914D59",
    "neutral": "#C49A42",
    "positive": "#18734D",
}
LABEL_DESCRIPTIONS: dict[str, str] = {
    "negative": "Keluhan atau penilaian negatif terhadap aplikasi.",
    "neutral": "Tidak condong ke arah positif maupun negatif.",
    "positive": "Pujian atau penilaian positif terhadap aplikasi.",
}

MODEL_META: dict[str, dict[str, str]] = {
    BILSTM_MODEL: {
        "name": "BiLSTM-Attention",
        "monogram": "BL",
        "color_class": "bilstm",
        "color": "#66899A",
        "framework": "TensorFlow/Keras",
    },
    INDOBERT_MODEL: {
        "name": "IndoBERT",
        "monogram": "IB",
        "color_class": "indobert",
        "color": "#18734D",
        "framework": "PyTorch/Transformers",
    },
}

PAGE_OVERVIEW = "Ringkasan"
PAGE_PREDICT = "Prediksi Sentimen"
PAGE_BATCH = "Prediksi Batch"
PAGE_EVAL = "Evaluasi Model"
PAGES: tuple[str, ...] = (PAGE_OVERVIEW, PAGE_PREDICT, PAGE_BATCH, PAGE_EVAL)
NAV_DISPLAY: dict[str, str] = {
    PAGE_OVERVIEW: "Ringkasan",
    PAGE_PREDICT: "Prediksi Sentimen",
    PAGE_BATCH: "Prediksi Batch",
    PAGE_EVAL: "Evaluasi Model",
}

NAV_KEY = "nav_page"
SINGLE_RESULT_KEY = "single_prediction_result"
SINGLE_ERROR_KEY = "single_prediction_error"
BATCH_RESULT_KEY = "batch_prediction_result"
BATCH_ERROR_KEY = "batch_prediction_error"

PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}

_CSS = """
<style>
:root {
  --bg: #F3EBDD;
  --panel: #FFFFFF;
  --panel-warm: #FBF7F0;
  --ink: #292F2B;
  --muted: #55615A;
  --dim: #6F7A72;
  --line: rgba(40, 89, 67, 0.14);
  --line-strong: rgba(40, 89, 67, 0.26);
  --green: #285943;
  --green-deep: #1E4433;
  --olive: #456B45;
  --emerald: #18734D;
  --green-soft: #456B45;
  --blue: #66899A;
  --burgundy: #914D59;
  --terracotta: #B96F50;
  --mustard: #C49A42;
  --sand: #D9B99B;
  --negative: #914D59;
  --neutral: #C49A42;
  --neutral-ink: #7A5A1E;
  --positive: #18734D;
  --mono: "Cascadia Code", "JetBrains Mono", Consolas, monospace;
  --sans: "Segoe UI Variable Display", "Segoe UI", system-ui, -apple-system, sans-serif;
}

html { scroll-behavior: smooth; }
body { margin: 0; }
.stApp {
  background:
    radial-gradient(ellipse 60% 42% at 100% -6%, rgba(40, 89, 67, 0.10), transparent 64%),
    radial-gradient(ellipse 46% 34% at -4% 4%, rgba(217, 185, 155, 0.30), transparent 62%),
    var(--bg);
  background-attachment: fixed;
  color: var(--ink);
  font-family: var(--sans);
}

[data-testid="stHeader"] { background: transparent; height: 2.3rem; }
[data-testid="stToolbar"] { right: 0.7rem; top: 0.4rem; }
[data-testid="stDecoration"] {
  background: linear-gradient(90deg, var(--green), var(--olive), var(--emerald));
  height: 3px;
}
#MainMenu, footer, [data-testid="stStatusWidget"],
[data-testid="stMainMenu"], [data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"], .stAppDeployButton { display: none !important; }

.block-container {
  max-width: 1440px;
  padding: 1.7rem 2.4rem 4.5rem;
}
@media (max-width: 900px) {
  .block-container { padding: 1.1rem 1.05rem 3rem; }
}

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
  background: rgba(40, 89, 67, 0.26);
  border-radius: 999px;
  border: 3px solid transparent;
  background-clip: padding-box;
}

/* Sidebar */
[data-testid="stSidebar"] {
  min-width: 280px !important;
  background: linear-gradient(180deg, #FFFFFF 0%, var(--panel-warm) 100%);
  border-right: 1px solid var(--line);
  box-shadow: 20px 0 50px -38px rgba(41, 47, 43, 0.35);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0.6rem; }
[data-testid="stSidebarUserContent"] { padding: 1.2rem 1rem 1.3rem; }
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button { color: var(--muted); }

.sidebar-brand { display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.65rem; }
.brand-mark {
  width: 44px; height: 44px; border-radius: 14px; flex: 0 0 44px;
  display: flex; align-items: center; justify-content: center; gap: 2.5px;
  background: linear-gradient(145deg, var(--green), var(--olive));
  border: 1px solid rgba(30, 66, 49, 0.45);
  box-shadow: 0 12px 22px -14px rgba(40, 89, 67, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.18);
}
.brand-bars { display: flex; align-items: center; gap: 2.5px; height: 22px; }
.brand-bars i { display: block; width: 3px; border-radius: 99px; background: var(--bg); }
.brand-bars i:nth-child(1) { height: 8px; }
.brand-bars i:nth-child(2) { height: 15px; }
.brand-bars i:nth-child(3) { height: 21px; background: #FFFFFF; }
.brand-bars i:nth-child(4) { height: 12px; }
.brand-bars i:nth-child(5) { height: 7px; background: var(--sand); }
.brand-name { font-size: 1.15rem; font-weight: 750; letter-spacing: -0.035em; line-height: 1.1; color: var(--ink); }
.brand-name span { color: var(--green); }
.brand-sub { margin-top: 0.2rem; font-family: var(--mono); font-size: 0.62rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--dim); }

.side-caption { margin: 0 0 0.55rem 0.2rem; font-family: var(--mono); font-size: 0.62rem; font-weight: 600; letter-spacing: 0.15em; text-transform: uppercase; color: var(--dim); }
.side-rule { height: 1px; background: var(--line); margin: 1.2rem 0 1.1rem; }
.side-model-list { display: flex; flex-direction: column; gap: 0.45rem; }
.side-model {
  display: flex; align-items: center; gap: 0.65rem; padding: 0.62rem 0.65rem;
  border-radius: 13px; border: 1px solid var(--line);
  background: var(--panel-warm);
}
.side-model-mark {
  width: 30px; height: 30px; border-radius: 9px; flex: 0 0 30px;
  display: grid; place-items: center; font-family: var(--mono); font-size: 0.62rem; font-weight: 700;
  letter-spacing: -0.02em;
}
.side-model-mark.bilstm { color: #FFFFFF; background: linear-gradient(145deg, #7093A4, #557A8C); }
.side-model-mark.indobert { color: #FFFFFF; background: linear-gradient(145deg, #2B7B5A, var(--emerald)); }
.side-model-text { display: flex; flex-direction: column; min-width: 0; line-height: 1.25; }
.side-model-text strong { font-size: 0.82rem; font-weight: 650; color: var(--ink); }
.side-model-text span { font-size: 0.68rem; color: var(--dim); margin-top: 0.12rem; }
.side-lazy-dot { width: 6px; height: 6px; border-radius: 50%; margin-left: auto; background: #B9C6BD; box-shadow: 0 0 0 3px rgba(40, 89, 67, 0.08); }
.side-note {
  margin-top: 1rem; padding: 0.85rem 0.9rem; border-radius: 14px;
  border: 1px solid rgba(102, 137, 154, 0.24);
  background: rgba(102, 137, 154, 0.08);
}
.side-note strong { display: flex; align-items: center; gap: 0.4rem; font-size: 0.75rem; color: var(--green); letter-spacing: 0.01em; }
.side-note p { margin: 0.4rem 0 0; font-size: 0.72rem; line-height: 1.55; color: var(--muted); }
.side-footer { margin-top: 1.4rem; padding-top: 0.95rem; border-top: 1px solid var(--line); font-family: var(--mono); font-size: 0.6rem; line-height: 1.75; letter-spacing: 0.06em; color: var(--dim); text-transform: uppercase; }

/* Sidebar navigation */
[data-testid="stSidebar"] .stRadio [role="radiogroup"] { gap: 0.32rem; flex-direction: column; }
[data-testid="stSidebar"] .stRadio [role="radiogroup"] > div { width: 100%; margin: 0; }
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-testid="stRadioOption"] {
  width: 100%; margin: 0; padding: 0.66rem 0.72rem; border-radius: 12px;
  border: 1px solid transparent; background: transparent;
  transition: background 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:hover { background: rgba(40, 89, 67, 0.07); }
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked),
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] {
  background: var(--green);
  border-color: var(--green);
  box-shadow: 0 10px 22px -14px rgba(40, 89, 67, 0.75);
}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-testid="stRadioOption"] p { margin: 0; font-size: 0.86rem; font-weight: 600; color: #3E4A43; letter-spacing: 0.005em; }
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:hover p { color: var(--green); }
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked) p,
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] p { color: #FFFFFF; }

/* Radio options use their label surface as the selected indicator */
label[data-testid="stRadioOption"] > div > div:first-child { display: none !important; }

/* Typography */
.eyebrow, .section-kicker, .micro-caption {
  display: inline-flex; align-items: center; gap: 0.5rem;
  font-family: var(--mono); font-size: 0.68rem; font-weight: 600;
  letter-spacing: 0.15em; text-transform: uppercase; color: var(--green-soft);
}
.pulse-dot, .live-dot {
  display: inline-block; width: 6px; height: 6px; border-radius: 50%;
  background: var(--emerald); box-shadow: 0 0 0 4px rgba(24, 115, 77, 0.14);
}
.live-dot { animation: pulse 2.2s ease-in-out infinite; }
.page-intro { max-width: 880px; margin: 0.35rem 0 1.6rem; }
.page-intro h1 {
  margin: 0.55rem 0 0.65rem; font-size: clamp(2.15rem, 4.1vw, 3.65rem); line-height: 1.01;
  letter-spacing: -0.05em; font-weight: 760; color: var(--ink);
}
.page-intro p { margin: 0; max-width: 760px; font-size: 1rem; line-height: 1.7; color: var(--muted); }
.grad-text {
  background: none; -webkit-background-clip: border-box; background-clip: border-box;
  color: var(--green);
}
.hero-title .grad-text { color: #E8CDA6; }
.section-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 1.5rem; margin: 2.2rem 0 1rem; }
.section-head h2 { margin: 0.38rem 0 0; font-size: clamp(1.45rem, 2.4vw, 2.05rem); font-weight: 730; letter-spacing: -0.04em; color: var(--ink); line-height: 1.12; }
.section-head p { margin: 0; max-width: 470px; font-size: 0.86rem; line-height: 1.65; color: var(--muted); text-align: right; }
@media (max-width: 800px) {
  .section-head { flex-direction: column; align-items: flex-start; gap: 0.45rem; margin-top: 1.7rem; }
  .section-head p { text-align: left; }
}

/* Hero */
.st-key-hero_card {
  position: relative; overflow: hidden;
  padding: 2.35rem 2.35rem 2rem; border-radius: 30px; margin-bottom: 1.15rem;
  border: 1px solid rgba(30, 66, 49, 0.55);
  background:
    radial-gradient(ellipse 52% 95% at 92% 48%, rgba(24, 115, 77, 0.50), transparent 68%),
    radial-gradient(ellipse 38% 58% at 72% -12%, rgba(196, 154, 66, 0.20), transparent 66%),
    linear-gradient(140deg, #1F4635 0%, var(--green) 55%, #234E3B 100%);
  box-shadow: 0 30px 60px -42px rgba(40, 89, 67, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.12);
}
.hero-eyebrow { display: inline-flex; align-items: center; gap: 0.55rem; font-family: var(--mono); font-size: 0.66rem; letter-spacing: 0.15em; text-transform: uppercase; color: #D9C5A8; }
.hero-title { margin: 1.05rem 0 1rem; max-width: 760px; font-size: clamp(2.55rem, 4.7vw, 4.55rem); line-height: 0.97; letter-spacing: -0.058em; font-weight: 770; color: #F7F2E8; }
.hero-lead { max-width: 620px; margin: 0 0 1.15rem; font-size: 1rem; line-height: 1.72; color: #D5E2D9; }
.hero-tags { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 1.35rem; }
.hero-tags span {
  display: inline-flex; align-items: center; gap: 0.45rem;
  padding: 0.38rem 0.68rem; border-radius: 999px;
  border: 1px solid rgba(243, 235, 221, 0.22); background: rgba(255, 255, 255, 0.08);
  font-size: 0.74rem; font-weight: 550; color: #EDE7DC;
}
.feature-strip span {
  display: inline-flex; align-items: center; gap: 0.45rem;
  padding: 0.38rem 0.68rem; border-radius: 999px;
  border: 1px solid var(--line); background: var(--panel);
  font-size: 0.74rem; font-weight: 550; color: var(--green);
}
.hero-visual { position: relative; height: 370px; min-width: 0; display: flex; align-items: center; justify-content: center; }
.orbit { position: absolute; border-radius: 50%; pointer-events: none; }
.orbit-1 { width: 320px; height: 320px; border: 1px dashed rgba(243, 235, 221, 0.26); animation: spin 36s linear infinite; }
.orbit-2 { width: 386px; height: 386px; border: 1px solid rgba(217, 185, 155, 0.22); }
.orbit-1::before, .orbit-2::before {
  content: ""; position: absolute; width: 7px; height: 7px; border-radius: 50%;
  background: var(--sand); box-shadow: 0 0 14px rgba(217, 185, 155, 0.55); top: 14%; left: 12%;
}
.orbit-2::before { background: var(--mustard); box-shadow: 0 0 14px rgba(196, 154, 66, 0.55); top: auto; bottom: 10%; left: auto; right: 16%; }
.signal-disc {
  position: relative; z-index: 2; width: 236px; height: 236px; border-radius: 50%;
  display: grid; place-items: center; text-align: center;
  background: radial-gradient(circle at 35% 25%, rgba(69, 107, 69, 0.92), rgba(22, 55, 41, 0.98) 68%);
  border: 1px solid rgba(243, 235, 221, 0.22);
  box-shadow: 0 26px 55px -28px rgba(0, 0, 0, 0.6), inset 0 0 42px rgba(255, 255, 255, 0.05), 0 0 0 10px rgba(243, 235, 221, 0.04);
}
.signal-content { display: flex; flex-direction: column; align-items: center; }
.signal-kicker { font-family: var(--mono); font-size: 0.59rem; letter-spacing: 0.17em; color: #C7DCCD; }
.signal-number { margin-top: 0.3rem; font-size: 2.45rem; font-weight: 760; letter-spacing: -0.055em; line-height: 1; color: #FFFFFF; }
.signal-caption { margin-top: 0.28rem; font-size: 0.75rem; color: #D3E1D7; }
.eq-bars { display: flex; align-items: flex-end; gap: 3px; height: 24px; margin-top: 0.85rem; }
.eq-bars i { display: block; width: 3px; border-radius: 99px; background: linear-gradient(180deg, #EAD0AA, var(--mustard)); animation: eq 1.8s ease-in-out infinite alternate; }
.eq-bars i:nth-child(1) { height: 9px; animation-delay: -0.2s; }
.eq-bars i:nth-child(2) { height: 17px; animation-delay: -0.7s; }
.eq-bars i:nth-child(3) { height: 23px; animation-delay: -0.4s; }
.eq-bars i:nth-child(4) { height: 13px; animation-delay: -1.1s; }
.eq-bars i:nth-child(5) { height: 19px; animation-delay: -0.9s; }
.eq-bars i:nth-child(6) { height: 10px; animation-delay: -0.5s; }
.eq-bars i:nth-child(7) { height: 15px; animation-delay: -1.3s; }
.float-stat {
  position: absolute; z-index: 3; min-width: 142px; padding: 0.68rem 0.8rem;
  border-radius: 15px; border: 1px solid rgba(40, 89, 67, 0.16);
  background: #FFFDF9; backdrop-filter: blur(10px);
  box-shadow: 0 20px 42px -22px rgba(10, 30, 20, 0.55);
}
.float-stat strong { display: block; margin: 0.14rem 0 0.05rem; font-size: 1.25rem; letter-spacing: -0.035em; color: var(--ink); }
.float-stat span { display: block; font-size: 0.64rem; color: var(--muted); }
.float-head { display: flex; align-items: center; gap: 0.38rem; font-family: var(--mono); font-size: 0.61rem; letter-spacing: 0.04em; color: var(--olive); }
.stat-bert { top: 20px; right: 0; }
.stat-bilstm { bottom: 22px; left: 0; }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; flex: 0 0 7px; }
.dot.negative { background: var(--negative); }
.dot.neutral { background: var(--neutral); }
.dot.positive { background: var(--positive); }
.dot.bilstm-dot { background: var(--blue); }
.dot.indobert-dot { background: var(--emerald); }
@media (max-width: 1100px) {
  .hero-visual { height: 330px; transform: scale(0.9); }
}
@media (max-width: 700px) {
  .st-key-hero_card { padding: 1.4rem 1.2rem 1.2rem; border-radius: 22px; }
  .hero-visual { height: 300px; transform: scale(0.82); margin-top: -10px; }
  .float-stat { min-width: 126px; }
}

/* Generic panels & KPI cards */
.glass-panel {
  border-radius: 22px; padding: 1.35rem 1.4rem;
  border: 1px solid var(--line);
  background: var(--panel);
  box-shadow: 0 18px 42px -34px rgba(41, 47, 43, 0.35);
}
.st-key-single_input_card, .st-key-single_result_card,
.st-key-batch_input_card, .st-key-batch_result_card,
.st-key-eval_controls, .st-key-eval_report_card, .st-key-eval_confusion_card,
.st-key-eval_curves_card, .st-key-overview_distribution_card,
.st-key-overview_split_card, .st-key-eval_chart_validation, .st-key-eval_chart_test {
  border-radius: 22px; padding: 1.35rem 1.4rem;
  border: 1px solid var(--line);
  background: var(--panel);
  box-shadow: 0 18px 42px -34px rgba(41, 47, 43, 0.35);
}
.st-key-overview_distribution_card, .st-key-overview_split_card { min-height: 540px; }
@media (max-width: 900px) {
  .st-key-overview_distribution_card, .st-key-overview_split_card { min-height: 0; }
  .st-key-single_input_card, .st-key-single_result_card,
  .st-key-batch_input_card, .st-key-batch_result_card,
  .st-key-eval_controls, .st-key-eval_report_card, .st-key-eval_confusion_card,
  .st-key-eval_curves_card, .st-key-overview_distribution_card,
  .st-key-overview_split_card, .st-key-eval_chart_validation, .st-key-eval_chart_test { padding: 1.05rem 1rem; border-radius: 18px; }
}
.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.85rem; margin: 0.25rem 0 0.5rem; }
.kpi-card {
  position: relative; overflow: hidden; padding: 1.05rem 1.1rem 1.1rem; border-radius: 20px;
  border: 1px solid var(--line); background: var(--panel);
  box-shadow: 0 14px 30px -26px rgba(41, 47, 43, 0.35);
}
.kpi-card::after { content: ""; position: absolute; right: -28px; top: -34px; width: 90px; height: 90px; border-radius: 50%; background: radial-gradient(circle, rgba(40, 89, 67, 0.12), transparent 68%); }
.kpi-card:nth-child(2)::after { background: radial-gradient(circle, rgba(196, 154, 66, 0.20), transparent 68%); }
.kpi-card:nth-child(3)::after { background: radial-gradient(circle, rgba(185, 111, 80, 0.17), transparent 68%); }
.kpi-card:nth-child(4)::after { background: radial-gradient(circle, rgba(102, 137, 154, 0.18), transparent 68%); }
.kpi-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.8rem; }
.kpi-index { font-family: var(--mono); font-size: 0.62rem; color: var(--green); letter-spacing: 0.08em; }
.kpi-tag { font-family: var(--mono); font-size: 0.56rem; letter-spacing: 0.13em; color: var(--dim); }
.kpi-value { font-size: clamp(1.65rem, 2.7vw, 2.25rem); font-weight: 750; letter-spacing: -0.05em; line-height: 1; color: var(--ink); }
.kpi-label { margin-top: 0.35rem; font-size: 0.86rem; font-weight: 600; color: #3A443E; }
.kpi-sub { margin-top: 0.2rem; font-size: 0.72rem; line-height: 1.45; color: var(--muted); }
@media (max-width: 1000px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 520px) { .kpi-grid { grid-template-columns: 1fr; } }

.panel-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.9rem; margin-bottom: 0.85rem; }
.panel-head.compact { margin-bottom: 0.65rem; }
.panel-head h3 { margin: 0.32rem 0 0; font-size: 1.16rem; font-weight: 690; letter-spacing: -0.025em; color: var(--ink); line-height: 1.2; }
.panel-badge, .model-chip {
  display: inline-flex; align-items: center; gap: 0.4rem; flex: 0 0 auto;
  padding: 0.36rem 0.62rem; border-radius: 999px;
  border: 1px solid var(--line); background: var(--panel-warm);
  font-family: var(--mono); font-size: 0.62rem; letter-spacing: 0.04em; color: var(--green); white-space: nowrap;
}
.model-chip.bilstm { border-color: rgba(102, 137, 154, 0.42); color: #3F5A69; background: rgba(102, 137, 154, 0.10); }
.model-chip.indobert { border-color: rgba(24, 115, 77, 0.34); color: var(--emerald); background: rgba(24, 115, 77, 0.08); }
.panel-note { margin-top: 0.85rem; font-size: 0.72rem; line-height: 1.6; color: var(--muted); }
.chart-title { margin: 0.1rem 0 0.35rem; font-size: 0.78rem; font-weight: 650; color: #3A443E; letter-spacing: 0.01em; }

/* Donut legend & split composition */
.donut-legend { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.5rem; margin-top: 0.1rem; }
.donut-legend-item { padding: 0.65rem 0.7rem; border-radius: 13px; border: 1px solid rgba(40, 89, 67, 0.10); background: var(--panel-warm); }
.legend-label { display: flex; align-items: center; gap: 0.38rem; font-size: 0.73rem; font-weight: 600; color: #3A443E; }
.donut-legend-item strong { display: block; margin-top: 0.35rem; font-size: 1.05rem; letter-spacing: -0.025em; color: var(--ink); }
.donut-legend-item > span { display: block; margin-top: 0.08rem; font-size: 0.68rem; color: var(--muted); }
@media (max-width: 500px) { .donut-legend { grid-template-columns: 1fr; } }

.split-list { display: flex; flex-direction: column; gap: 0.72rem; }
.split-row { padding: 0.78rem 0.82rem; border-radius: 14px; border: 1px solid rgba(40, 89, 67, 0.10); background: var(--panel-warm); }
.split-head { display: flex; align-items: baseline; justify-content: space-between; gap: 0.8rem; margin-bottom: 0.5rem; }
.split-name { font-size: 0.86rem; font-weight: 650; color: var(--ink); }
.split-total { font-family: var(--mono); font-size: 0.68rem; color: var(--muted); }
.stack-bar { display: flex; width: 100%; height: 9px; border-radius: 99px; overflow: hidden; gap: 2px; background: rgba(41, 47, 43, 0.08); }
.stack-seg { display: block; height: 100%; min-width: 2px; }
.stack-seg.negative { background: var(--negative); }
.stack-seg.neutral { background: var(--neutral); }
.stack-seg.positive { background: var(--positive); }
.split-counts { display: flex; flex-wrap: wrap; gap: 0.65rem; margin-top: 0.5rem; font-size: 0.67rem; color: var(--muted); }
.split-counts span { display: inline-flex; align-items: center; gap: 0.3rem; }
.split-counts i { width: 5px; height: 5px; flex-basis: 5px; }
.split-counts strong { color: var(--ink); font-weight: 600; }

/* Model cards */
.model-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.9rem; }
.model-card {
  position: relative; overflow: hidden; display: flex; flex-direction: column;
  padding: 1.35rem 1.4rem 1.2rem; border-radius: 22px;
  border: 1px solid var(--line);
  background: var(--panel);
  box-shadow: 0 18px 42px -34px rgba(41, 47, 43, 0.35);
}
.model-card::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; }
.model-card.bilstm::before { background: linear-gradient(180deg, var(--blue), rgba(102, 137, 154, 0.22)); }
.model-card.indobert::before { background: linear-gradient(180deg, var(--emerald), rgba(24, 115, 77, 0.20)); }
.model-card-top { display: flex; align-items: center; justify-content: space-between; gap: 0.8rem; margin-bottom: 0.95rem; }
.model-mark {
  width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center;
  font-family: var(--mono); font-size: 0.7rem; font-weight: 750; letter-spacing: -0.02em;
}
.model-mark.bilstm { color: #FFFFFF; background: linear-gradient(145deg, #7295A6, #567B8D); }
.model-mark.indobert { color: #FFFFFF; background: linear-gradient(145deg, #2A795A, var(--emerald)); }
.model-mark.small { width: 30px; height: 30px; border-radius: 9px; flex: 0 0 30px; font-size: 0.6rem; }
.micro-label { font-family: var(--mono); font-size: 0.6rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--dim); text-align: right; }
.model-card h3 { margin: 0 0 0.45rem; font-size: 1.55rem; font-weight: 740; letter-spacing: -0.04em; color: var(--ink); }
.model-card p { margin: 0; font-size: 0.86rem; line-height: 1.68; color: var(--muted); }
.tag-row { display: flex; flex-wrap: wrap; gap: 0.38rem; margin: 1rem 0 1.05rem; }
.tag-row span { padding: 0.3rem 0.55rem; border-radius: 8px; border: 1px solid rgba(40, 89, 67, 0.12); background: var(--panel-warm); font-family: var(--mono); font-size: 0.61rem; color: var(--olive); }
.model-metrics { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.5rem; margin-top: auto; padding-top: 0.9rem; border-top: 1px solid var(--line); }
.model-metrics span { display: block; font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--dim); }
.model-metrics strong { display: block; margin-top: 0.18rem; font-size: 1.3rem; font-weight: 700; letter-spacing: -0.035em; color: var(--ink); }
.model-card-foot { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.35rem; margin-top: 0.8rem; padding-top: 0.65rem; border-top: 1px solid var(--line); font-family: var(--mono); font-size: 0.59rem; color: var(--dim); }
@media (max-width: 800px) { .model-grid { grid-template-columns: 1fr; } }

/* Tables */
.table-scroll { width: 100%; overflow-x: auto; border-radius: 14px; border: 1px solid var(--line); background: var(--panel); }
.data-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.data-table th {
  padding: 0.74rem 0.82rem; text-align: left; white-space: nowrap;
  font-family: var(--mono); font-size: 0.58rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--muted); background: var(--panel-warm); border-bottom: 1px solid var(--line-strong);
}
.data-table td { padding: 0.7rem 0.82rem; border-bottom: 1px solid rgba(40, 89, 67, 0.08); color: #3A443E; vertical-align: middle; }
.data-table tr:last-child td { border-bottom: none; }
.data-table tbody tr:hover td { background: rgba(40, 89, 67, 0.045); }
.data-table .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.data-table .model-name-cell { display: flex; align-items: center; gap: 0.45rem; font-weight: 650; color: var(--ink); white-space: nowrap; }
.split-pill { display: inline-flex; padding: 0.24rem 0.48rem; border-radius: 999px; border: 1px solid var(--line); font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.05em; text-transform: uppercase; color: var(--olive); background: var(--panel-warm); }
.best-cell { background: rgba(24, 115, 77, 0.07) !important; }
.best-cell .metric-value { color: var(--emerald); }
.best-cell .metric-value::after { content: " ↑"; font-size: 0.62rem; color: var(--green); }
.metric-bar-cell { display: flex; flex-direction: column; gap: 0.3rem; min-width: 82px; }
.metric-value { font-weight: 650; font-size: 0.82rem; font-variant-numeric: tabular-nums; color: #3A443E; }
.micro-track { display: block; width: 100%; height: 4px; border-radius: 99px; background: rgba(41, 47, 43, 0.09); overflow: hidden; }
.micro-fill { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, rgba(69, 107, 69, 0.45), var(--olive)); }
.micro-fill.bilstm { background: linear-gradient(90deg, rgba(102, 137, 154, 0.45), var(--blue)); }
.micro-fill.indobert { background: linear-gradient(90deg, rgba(24, 115, 77, 0.42), var(--emerald)); }
.micro-fill.neutral { background: linear-gradient(90deg, rgba(196, 154, 66, 0.42), var(--mustard)); }
.micro-fill.negative { background: linear-gradient(90deg, rgba(145, 77, 89, 0.42), var(--burgundy)); }
.micro-fill.positive { background: linear-gradient(90deg, rgba(24, 115, 77, 0.42), var(--positive)); }
.f1-cell { display: flex; flex-direction: column; gap: 0.3rem; min-width: 86px; }
.f1-cell strong { font-size: 0.82rem; font-weight: 650; color: var(--ink); font-variant-numeric: tabular-nums; }
.row-group-start td { border-top: 1px solid var(--line-strong); }
.avg-row td { color: var(--muted); background: rgba(243, 235, 221, 0.45); }
.csv-table td:not(:first-child), .csv-table th:not(:first-child) { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.csv-table td { font-family: var(--mono); font-size: 0.7rem; padding: 0.52rem 0.65rem; }

/* Info strip & insight cards */
.feature-strip { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: -0.55rem 0 1.35rem; }
.info-banner {
  display: flex; align-items: flex-start; gap: 0.75rem; margin-top: 1.05rem; padding: 0.95rem 1.05rem;
  border-radius: 16px; border: 1px solid rgba(102, 137, 154, 0.26);
  background: rgba(102, 137, 154, 0.09);
  font-size: 0.8rem; line-height: 1.65; color: #46534C;
}
.info-banner strong { color: var(--green); font-weight: 650; }
.info-banner .dot { margin-top: 0.42rem; }
.insight-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.85rem; margin: 1.05rem 0 0.35rem; }
.insight-card {
  position: relative; overflow: hidden; padding: 1.1rem 1.15rem 1.05rem; border-radius: 20px;
  border: 1px solid var(--line); background: var(--panel);
  box-shadow: 0 16px 36px -30px rgba(41, 47, 43, 0.35);
}
.insight-card::after { content: ""; position: absolute; right: -34px; bottom: -46px; width: 120px; height: 120px; border-radius: 50%; background: radial-gradient(circle, rgba(40, 89, 67, 0.12), transparent 68%); }
.insight-card.amber::after { background: radial-gradient(circle, rgba(196, 154, 66, 0.20), transparent 68%); }
.insight-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.85rem; }
.insight-label { font-family: var(--mono); font-size: 0.6rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; color: var(--dim); }
.insight-index { font-family: var(--mono); font-size: 0.62rem; color: var(--dim); }
.insight-model { display: flex; align-items: center; gap: 0.42rem; font-size: 0.78rem; font-weight: 600; color: #3A443E; }
.insight-value { margin-top: 0.35rem; font-size: clamp(1.8rem, 3vw, 2.35rem); font-weight: 760; letter-spacing: -0.05em; line-height: 1; color: var(--ink); }
.insight-sub { margin-top: 0.5rem; font-size: 0.72rem; line-height: 1.5; color: var(--muted); }
@media (max-width: 900px) { .insight-grid { grid-template-columns: 1fr; } }

/* Controls & inputs */
[data-testid="stWidgetLabel"] p { margin-bottom: 0.15rem; font-size: 0.8rem; font-weight: 600; color: var(--ink); letter-spacing: 0.01em; }
[data-testid="stForm"] { border: none !important; padding: 0 !important; background: transparent !important; }
.stRadio [role="radiogroup"] { gap: 0.5rem; }
.st-key-single_input_card .stRadio [role="radiogroup"],
.st-key-batch_input_card .stRadio [role="radiogroup"],
.st-key-eval_controls .stRadio [role="radiogroup"] { flex-direction: row; flex-wrap: wrap; gap: 0.5rem; }
.st-key-single_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"],
.st-key-batch_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"],
.st-key-eval_controls .stRadio [role="radiogroup"] label[data-testid="stRadioOption"] {
  width: auto; margin: 0; padding: 0.52rem 0.85rem; border-radius: 999px;
  border: 1px solid rgba(40, 89, 67, 0.22); background: var(--panel);
  transition: border-color 0.16s ease, background 0.16s ease, box-shadow 0.16s ease;
}
.st-key-single_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:hover,
.st-key-batch_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:hover,
.st-key-eval_controls .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:hover { border-color: rgba(40, 89, 67, 0.48); background: rgba(40, 89, 67, 0.05); }
.st-key-single_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked),
.st-key-batch_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked),
.st-key-eval_controls .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked),
.st-key-single_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"],
.st-key-batch_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"],
.st-key-eval_controls .stRadio [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] {
  border-color: var(--green); background: var(--green);
  box-shadow: 0 10px 20px -14px rgba(40, 89, 67, 0.8);
}
.st-key-single_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"] p,
.st-key-batch_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"] p,
.st-key-eval_controls .stRadio [role="radiogroup"] label[data-testid="stRadioOption"] p { margin: 0; font-size: 0.84rem; font-weight: 600; color: #3E4A43; }
.st-key-single_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:hover p,
.st-key-batch_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:hover p,
.st-key-eval_controls .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:hover p { color: var(--green); }
.st-key-single_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked) p,
.st-key-batch_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked) p,
.st-key-eval_controls .stRadio [role="radiogroup"] label[data-testid="stRadioOption"]:has(input:checked) p,
.st-key-single_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] p,
.st-key-batch_input_card .stRadio [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] p,
.st-key-eval_controls .stRadio [role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] p { color: #FFFFFF; }

.stTextArea > div > div, .stTextArea [data-testid="stTextAreaRootElement"] {
  background: transparent !important; border: none !important;
  box-shadow: none !important; padding: 0 !important;
}
.stTextArea textarea {
  background: var(--panel) !important; color: var(--ink) !important;
  border: 1px solid rgba(40, 89, 67, 0.22) !important; border-radius: 16px !important;
  padding: 0.95rem 1rem !important; font-family: var(--sans) !important;
  font-size: 0.95rem !important; line-height: 1.65 !important; caret-color: var(--green) !important;
  box-shadow: inset 0 1px 2px rgba(41, 47, 43, 0.04) !important;
  transition: border-color 0.16s ease, box-shadow 0.16s ease;
}
.stTextArea textarea:focus {
  border-color: var(--green) !important;
  box-shadow: 0 0 0 4px rgba(40, 89, 67, 0.12) !important; outline: none !important;
}
.stTextArea textarea::placeholder { color: #8A938C !important; opacity: 1 !important; }

.stButton button, .stFormSubmitButton button {
  min-height: 2.85rem; border-radius: 13px !important;
  font-family: var(--sans) !important; font-size: 0.88rem !important; font-weight: 650 !important;
  transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease, border-color 0.15s ease !important;
}
.stButton button p, .stFormSubmitButton button p { font-size: inherit !important; font-weight: inherit !important; color: inherit !important; }
.stButton button[data-testid^="stBaseButton-secondary"], .stFormSubmitButton button[data-testid^="stBaseButton-secondary"],
.stButton button[kind="secondary"], .stButton button[kind="secondaryFormSubmit"] {
  color: var(--green) !important; background: var(--panel) !important;
  border: 1px solid rgba(40, 89, 67, 0.28) !important;
}
.stButton button[data-testid^="stBaseButton-secondary"]:hover, .stFormSubmitButton button[data-testid^="stBaseButton-secondary"]:hover,
.stButton button[kind="secondary"]:hover {
  border-color: var(--green) !important; background: rgba(40, 89, 67, 0.06) !important; transform: translateY(-1px);
}
.stButton button[data-testid^="stBaseButton-primary"], .stFormSubmitButton button[data-testid^="stBaseButton-primary"],
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primaryFormSubmit"] {
  color: #FFFFFF !important; background: var(--green) !important;
  border: 1px solid var(--green-deep) !important;
  box-shadow: 0 12px 24px -14px rgba(40, 89, 67, 0.75) !important;
}
.stButton button[data-testid^="stBaseButton-primary"]:hover, .stFormSubmitButton button[data-testid^="stBaseButton-primary"]:hover,
.stButton button[kind="primary"]:hover, .stFormSubmitButton button[kind="primaryFormSubmit"]:hover {
  transform: translateY(-1px); background: var(--green-deep) !important;
  box-shadow: 0 16px 30px -14px rgba(40, 89, 67, 0.8) !important;
}
.stButton button:focus-visible, .stFormSubmitButton button:focus-visible { box-shadow: 0 0 0 3px rgba(40, 89, 67, 0.25) !important; }

.st-key-hero_card .stButton button[data-testid^="stBaseButton-primary"],
.st-key-hero_card .stFormSubmitButton button[data-testid^="stBaseButton-primary"],
.st-key-hero_card .stButton button[kind="primary"],
.st-key-hero_card .stFormSubmitButton button[kind="primaryFormSubmit"] {
  color: #1F3A2C !important; background: var(--bg) !important;
  border: 1px solid rgba(255, 255, 255, 0.35) !important;
  box-shadow: 0 14px 28px -16px rgba(0, 0, 0, 0.45) !important;
}
.st-key-hero_card .stButton button[data-testid^="stBaseButton-primary"]:hover,
.st-key-hero_card .stFormSubmitButton button[data-testid^="stBaseButton-primary"]:hover,
.st-key-hero_card .stButton button[kind="primary"]:hover,
.st-key-hero_card .stFormSubmitButton button[kind="primaryFormSubmit"]:hover {
  background: #FFFFFF !important; box-shadow: 0 18px 32px -16px rgba(0, 0, 0, 0.5) !important;
}
.st-key-hero_card .stButton button[data-testid^="stBaseButton-secondary"],
.st-key-hero_card .stButton button[kind="secondary"] {
  color: #F7F2E8 !important; background: rgba(255, 255, 255, 0.08) !important;
  border: 1px solid rgba(243, 235, 221, 0.38) !important; box-shadow: none !important;
}
.st-key-hero_card .stButton button[data-testid^="stBaseButton-secondary"]:hover,
.st-key-hero_card .stButton button[kind="secondary"]:hover {
  background: rgba(255, 255, 255, 0.16) !important;
  border-color: rgba(243, 235, 221, 0.65) !important;
}

.field-hint { margin: 0.55rem 0 0.8rem; font-size: 0.72rem; line-height: 1.55; color: var(--muted); }
.field-hint code, .result-copy code { font-family: var(--mono); font-size: 0.68rem; color: var(--green); }
.controls-hint { margin-top: 0.65rem; font-size: 0.72rem; line-height: 1.55; color: var(--muted); }
.model-context {
  display: flex; align-items: center; flex-wrap: wrap; gap: 0.65rem;
  margin: 0.65rem 0 1rem; padding: 0.65rem 0.75rem; border-radius: 14px;
  border: 1px solid var(--line); background: var(--panel-warm);
}
.model-context-copy { min-width: 0; flex: 1 1 180px; display: flex; flex-direction: column; line-height: 1.3; }
.model-context-copy strong { font-size: 0.82rem; font-weight: 650; color: var(--ink); }
.model-context-copy span { margin-top: 0.14rem; font-size: 0.69rem; color: var(--muted); }
.model-context-metric { display: flex; flex-direction: column; align-items: flex-end; line-height: 1.2; padding-left: 0.65rem; border-left: 1px solid var(--line); }
.model-context-metric span { font-family: var(--mono); font-size: 0.56rem; letter-spacing: 0.07em; text-transform: uppercase; color: var(--dim); }
.model-context-metric strong { margin-top: 0.15rem; font-size: 0.9rem; letter-spacing: -0.02em; color: var(--green); }

/* Single result */
.result-hero { display: flex; align-items: center; flex-wrap: wrap; gap: 1.15rem; margin-top: 0.25rem; padding: 1rem 0 1.05rem; border-bottom: 1px solid var(--line); }
.result-hero.negative { --tone-color: var(--burgundy); --tone-soft: rgba(145, 77, 89, 0.10); --tone-border: rgba(145, 77, 89, 0.26); }
.result-hero.neutral { --tone-color: var(--neutral-ink); --tone-soft: rgba(196, 154, 66, 0.12); --tone-border: rgba(196, 154, 66, 0.34); }
.result-hero.positive { --tone-color: var(--positive); --tone-soft: rgba(24, 115, 77, 0.10); --tone-border: rgba(24, 115, 77, 0.24); }
.prob-ring {
  width: 142px; height: 142px; flex: 0 0 142px; border-radius: 50%; position: relative;
  display: grid; place-items: center; background: var(--ring-bg);
  box-shadow: 0 16px 32px -20px var(--tone-color);
}
.prob-ring::after { content: ""; position: absolute; inset: -5px; border-radius: 50%; border: 1px solid var(--tone-border); opacity: 0.85; }
.prob-ring-inner {
  width: 110px; height: 110px; border-radius: 50%; display: flex; flex-direction: column; align-items: center; justify-content: center;
  background: var(--panel);
  border: 1px solid rgba(40, 89, 67, 0.10);
  box-shadow: inset 0 1px 2px rgba(41, 47, 43, 0.04);
}
.prob-ring-inner span { font-family: var(--mono); font-size: 0.52rem; letter-spacing: 0.1em; color: var(--dim); }
.prob-ring-inner strong { margin-top: 0.18rem; font-size: 1.46rem; font-weight: 750; letter-spacing: -0.04em; color: var(--ink); }
.result-copy { min-width: 0; flex: 1 1 180px; }
.result-caption { font-family: var(--mono); font-size: 0.62rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--dim); }
.result-main-label { display: flex; align-items: center; gap: 0.55rem; margin: 0.3rem 0 0.35rem; }
.result-main-label h2 { margin: 0; font-size: clamp(2rem, 3.4vw, 2.65rem); line-height: 1; font-weight: 760; letter-spacing: -0.045em; color: var(--tone-color); }
.sentiment-orb { width: 13px; height: 13px; border-radius: 50%; flex: 0 0 13px; background: var(--tone-color); box-shadow: 0 0 14px var(--tone-border); }
.result-copy p { margin: 0; max-width: 430px; font-size: 0.82rem; line-height: 1.58; color: var(--muted); }
.result-excerpt-block { padding: 0.85rem 0 0.85rem; border-bottom: 1px solid var(--line); }
.result-excerpt { margin: 0.35rem 0 0; font-size: 0.86rem; line-height: 1.6; color: #3A443E; }
.prob-block { padding-top: 0.95rem; }
.prob-block-head { display: flex; align-items: baseline; justify-content: space-between; gap: 0.7rem; margin-bottom: 0.7rem; font-size: 0.78rem; font-weight: 650; color: #3A443E; }
.prob-row { margin-bottom: 0.68rem; }
.prob-row:last-child { margin-bottom: 0; }
.prob-row-head { display: flex; align-items: baseline; justify-content: space-between; gap: 0.7rem; margin-bottom: 0.3rem; }
.prob-label { display: inline-flex; align-items: baseline; gap: 0.4rem; font-size: 0.78rem; font-weight: 600; color: #3A443E; }
.prob-label code { font-family: var(--mono); font-size: 0.6rem; font-weight: 500; color: var(--dim); }
.prob-row-head strong { font-size: 0.8rem; font-weight: 650; font-variant-numeric: tabular-nums; color: var(--ink); }
.prob-track { width: 100%; height: 7px; border-radius: 99px; background: rgba(41, 47, 43, 0.09); overflow: hidden; }
.prob-fill { display: block; height: 100%; border-radius: inherit; min-width: 2px; }
.prob-fill.negative { background: linear-gradient(90deg, rgba(145, 77, 89, 0.45), var(--negative)); }
.prob-fill.neutral { background: linear-gradient(90deg, rgba(196, 154, 66, 0.45), var(--neutral)); }
.prob-fill.positive { background: linear-gradient(90deg, rgba(24, 115, 77, 0.42), var(--positive)); }

.empty-state { display: flex; flex-direction: column; align-items: center; text-align: center; padding: 1.5rem 0.8rem 1.25rem; min-height: 420px; justify-content: center; }
.empty-art { position: relative; width: 132px; height: 132px; display: grid; place-items: center; margin-bottom: 1.1rem; }
.empty-ring { position: absolute; inset: 0; border-radius: 50%; border: 1px dashed rgba(40, 89, 67, 0.30); animation: spin 28s linear infinite; }
.empty-ring::after { content: ""; position: absolute; left: 14px; top: 16px; width: 7px; height: 7px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 14px rgba(24, 115, 77, 0.35); }
.empty-bars { display: flex; align-items: center; gap: 4px; height: 38px; padding: 0 0.9rem; border-radius: 14px; border: 1px solid var(--line); background: var(--panel); }
.empty-bars i { display: block; width: 3px; border-radius: 99px; background: linear-gradient(180deg, var(--olive), var(--emerald)); opacity: 0.85; }
.empty-bars i:nth-child(1) { height: 8px; } .empty-bars i:nth-child(2) { height: 18px; } .empty-bars i:nth-child(3) { height: 28px; }
.empty-bars i:nth-child(4) { height: 14px; } .empty-bars i:nth-child(5) { height: 22px; } .empty-bars i:nth-child(6) { height: 9px; }
.empty-state h3 { margin: 0 0 0.45rem; font-size: 1.15rem; font-weight: 690; letter-spacing: -0.025em; color: var(--ink); }
.empty-state p { margin: 0; max-width: 390px; font-size: 0.82rem; line-height: 1.65; color: var(--muted); }
.empty-pills { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.35rem; margin-top: 0.95rem; }
.empty-pills span { padding: 0.28rem 0.52rem; border-radius: 999px; border: 1px solid var(--line); font-size: 0.65rem; color: var(--muted); background: var(--panel-warm); }

/* Batch */
.batch-summary { display: flex; flex-wrap: wrap; align-items: center; gap: 0.42rem; margin: 0.1rem 0 0.7rem; }
.summary-chip { display: inline-flex; align-items: center; gap: 0.34rem; padding: 0.3rem 0.55rem; border-radius: 999px; border: 1px solid var(--line); background: var(--panel); font-size: 0.69rem; color: var(--olive); }
.summary-chip strong { color: var(--ink); font-weight: 650; }
.batch-table td { vertical-align: top; }
.batch-table .col-index { width: 46px; font-family: var(--mono); font-size: 0.64rem; color: var(--dim); white-space: nowrap; }
.batch-table .col-review { min-width: 260px; max-width: 520px; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.55; color: #3A443E; }
.batch-table .col-sentiment { white-space: nowrap; }
.batch-table .col-prob { white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); }
.batch-table th.col-prob { text-align: right; }
.sentiment-badge { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.28rem 0.55rem; border-radius: 999px; border: 1px solid; font-size: 0.72rem; font-weight: 650; white-space: nowrap; }
.sentiment-badge.negative { color: #7C3D49; border-color: rgba(145, 77, 89, 0.32); background: rgba(145, 77, 89, 0.10); }
.sentiment-badge.neutral { color: #7A5A1E; border-color: rgba(196, 154, 66, 0.40); background: rgba(196, 154, 66, 0.13); }
.sentiment-badge.positive { color: #14603F; border-color: rgba(24, 115, 77, 0.30); background: rgba(24, 115, 77, 0.09); }
.conf-cell { display: flex; align-items: center; gap: 0.45rem; min-width: 112px; }
.conf-cell .micro-track { min-width: 48px; }
.conf-cell strong { font-size: 0.75rem; font-weight: 650; white-space: nowrap; color: var(--ink); font-variant-numeric: tabular-nums; }

/* Evaluation extras & artifacts */
.artifact-tabs { margin-top: 0.2rem; }
[data-testid="stExpander"], [data-testid="stExpander"] details,
[data-testid="stExpander"] summary, [data-testid="stExpanderDetails"] {
  background: var(--panel) !important;
}
[data-testid="stExpander"] {
  border: 1px solid var(--line) !important; border-radius: 16px !important;
  overflow: hidden;
}
[data-testid="stExpander"] summary { font-size: 0.82rem; font-weight: 600; color: var(--ink) !important; }
[data-testid="stExpander"] summary p { color: inherit !important; }
[data-testid="stExpander"] summary:hover { color: var(--green) !important; background: var(--panel-warm) !important; }
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"] { gap: 0.25rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"], .stTabs [data-testid="stTab"] {
  height: auto; padding: 0.55rem 0.72rem; border-radius: 10px 10px 0 0; background: transparent;
  color: var(--muted) !important; font-size: 0.78rem; font-weight: 600;
}
.stTabs [data-baseweb="tab"] p, .stTabs [data-testid="stTab"] p { color: inherit !important; font-size: inherit !important; font-weight: inherit !important; }
.stTabs [data-baseweb="tab"][aria-selected="true"], .stTabs [data-testid="stTab"][aria-selected="true"] { color: var(--green) !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs .react-aria-SelectionIndicator { background: var(--green) !important; height: 2px !important; }
.stTabs [data-baseweb="tab-border"] { background: var(--line); }
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid var(--line); background: #FFFFFF; box-shadow: 0 14px 30px -26px rgba(41, 47, 43, 0.4); }
[data-testid="stCaptionContainer"] p { font-size: 0.72rem !important; color: var(--dim) !important; }
[data-testid="stAlert"] { border-radius: 14px !important; border: 1px solid rgba(145, 77, 89, 0.32) !important; background: rgba(145, 77, 89, 0.08) !important; }
[data-testid="stAlert"] p { font-size: 0.82rem !important; line-height: 1.55 !important; color: #763744 !important; }
[data-testid="stSpinner"] { color: var(--muted); font-size: 0.82rem; }
[data-testid="stSpinner"] i { border-color: rgba(40, 89, 67, 0.22) !important; border-top-color: var(--green) !important; }
[data-testid="stPlotlyChart"] { border-radius: 12px; overflow: hidden; }
.artifact-placeholder { padding: 1rem; border-radius: 13px; border: 1px dashed var(--line-strong); font-size: 0.78rem; color: var(--muted); text-align: center; background: var(--panel-warm); }

@keyframes spin { to { transform: rotate(360deg); } }
@keyframes pulse { 0%, 100% { box-shadow: 0 0 0 3px rgba(24, 115, 77, 0.14); opacity: 1; } 50% { box-shadow: 0 0 0 6px rgba(24, 115, 77, 0.05); opacity: 0.72; } }
@keyframes eq { from { transform: scaleY(0.55); opacity: 0.65; } to { transform: scaleY(1); opacity: 1; } }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.001ms !important; animation-iteration-count: 1 !important; scroll-behavior: auto !important; }
}
</style>
"""

class ArtifactError(RuntimeError):
    """Kesalahan ramah pengguna saat artefak tidak tersedia atau rusak."""


def _artifact_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path


def _artifact_size(relative_path: str) -> int | None:
    try:
        return _artifact_path(relative_path).stat().st_size
    except OSError:
        return None


def _format_bytes(size: int | None) -> str:
    if size is None:
        return "—"
    if size >= 1024**3:
        return f"{size / (1024**3):.2f}".replace(".", ",") + " GB"
    if size >= 1024**2:
        return f"{size / (1024**2):.1f}".replace(".", ",") + " MB"
    if size >= 1024:
        return f"{size / 1024:.1f}".replace(".", ",") + " KB"
    return f"{size} B"


@st.cache_data(show_spinner=False)
def _read_json(relative_path: str) -> Any:
    path = _artifact_path(relative_path)
    if not path.is_file():
        raise ArtifactError(f"File tidak ditemukan: {relative_path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ArtifactError(f"File JSON tidak dapat dibaca: {relative_path}") from exc


@st.cache_data(show_spinner=False)
def _read_csv_rows(relative_path: str) -> tuple[list[str], list[list[str]]]:
    path = _artifact_path(relative_path)
    if not path.is_file():
        raise ArtifactError(f"File tidak ditemukan: {relative_path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        raise ArtifactError(f"File CSV tidak dapat dibaca: {relative_path}") from exc
    if not rows:
        raise ArtifactError(f"File CSV kosong: {relative_path}")
    return rows[0], rows[1:]


@st.cache_resource(show_spinner=False)
def _get_registry() -> ModelRegistry:
    """Satu instance registry untuk seluruh siklus hidup sesi Streamlit."""
    return ModelRegistry()


def _init_session_state() -> None:
    for key in (SINGLE_RESULT_KEY, SINGLE_ERROR_KEY, BATCH_RESULT_KEY, BATCH_ERROR_KEY):
        st.session_state.setdefault(key, None)


def _render_html(markup: str) -> None:
    """Render trusted HTML as real DOM elements, not as Markdown text.

    ``st.markdown(..., unsafe_allow_html=True)`` still runs the CommonMark
    parser first. Indented multi-line HTML fragments (4+ spaces) separated by
    blank lines are then treated as indented code blocks and shown as raw
    markup. ``st.html`` inserts the string directly as HTML, so indentasi dan
    baris kosong tidak lagi mengubah markup menjadi teks.
    """
    if not isinstance(markup, str) or not markup.strip():
        return
    st.html(markup)


def _go_to_page(page: str) -> None:
    st.session_state[NAV_KEY] = page


def _model_options(registry: ModelRegistry) -> list[str]:
    available = set(registry.available_models())
    return [model for model in SELECTOR_ORDER if model in available]


def _model_name(model_name: str) -> str:
    return MODEL_META.get(model_name, {}).get("name", model_name)


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _pct(value: Any, digits: int = 2) -> str:
    number = _safe_float(value)
    if number is None:
        return "—"
    return f"{number * 100:.{digits}f}".replace(".", ",") + "%"


def _fmt_int(value: Any) -> str:
    number = _safe_float(value)
    if number is None:
        return "—"
    return f"{int(round(number)):,}".replace(",", ".")


def _metric(metrics: Mapping[str, Any], model_name: str, split: str, key: str) -> float | None:
    return _safe_float(
        metrics.get(model_name, {}).get(split, {}).get(key)
    )


def _neutral_f1(metrics: Mapping[str, Any], model_name: str, split: str) -> float | None:
    return _safe_float(
        metrics.get(model_name, {})
        .get(split, {})
        .get("per_class", {})
        .get("neutral", {})
        .get("f1_score")
    )


def _sum_distribution(distribution: Any) -> int:
    if not isinstance(distribution, Mapping):
        return 0
    total = 0
    for label in LABELS:
        number = _safe_float(distribution.get(label))
        if number is not None and number > 0:
            total += int(round(number))
    return total


def _truncate_for_display(text: str, limit: int = 180) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _style_figure(
    figure: go.Figure,
    *,
    height: int,
    showlegend: bool = True,
    margin: Mapping[str, int] | None = None,
) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, system-ui, sans-serif", color="#3A443E", size=12),
        margin=dict(margin or {"l": 8, "r": 8, "t": 38, "b": 8}),
        showlegend=showlegend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#55615A"),
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="rgba(40,89,67,.35)",
            font=dict(color="#292F2B", size=12),
            align="left",
        ),
        hovermode="closest",
    )
    figure.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=False,
        tickfont=dict(color="#55615A", size=11),
        title_font=dict(color="#55615A", size=11),
        automargin=True,
    )
    figure.update_yaxes(
        gridcolor="rgba(41,47,43,.09)",
        zeroline=False,
        showline=False,
        tickfont=dict(color="#55615A", size=11),
        title_font=dict(color="#55615A", size=11),
        automargin=True,
    )
    return figure


def _section_head_html(kicker: str, title: str, description: str = "") -> str:
    kicker_html = f'<span class="section-kicker">{escape(kicker)}</span>' if kicker else ""
    description_html = f"<p>{escape(description)}</p>" if description else ""
    return f"""
    <div class="section-head">
      <div>{kicker_html}<h2>{escape(title)}</h2></div>
      {description_html}
    </div>
    """


def _render_page_intro(kicker: str, title: str, description: str = "") -> None:
    kicker_html = f'<span class="section-kicker">{escape(kicker)}</span>' if kicker else ""
    description_html = f"<p>{escape(description)}</p>" if description else ""
    _render_html(
        f"""
        <div class="page-intro">
          {kicker_html}
          <h1>{escape(title)}</h1>
          {description_html}
        </div>
        """,
    )


def _model_context_html(
    model_name: str,
    test_metrics: Mapping[str, Any] | None = None,
) -> str:
    meta = MODEL_META[model_name]
    metric_html = ""
    if test_metrics:
        macro_f1 = _safe_float(test_metrics.get("macro_f1"))
        metric_html = f"""
        <div class="model-context-metric">
          <span>Test Macro-F1</span>
          <strong>{_pct(macro_f1, 2)}</strong>
        </div>
        """
    return f"""
    <div class="model-context">
      <div class="model-mark small {meta['color_class']}">{meta['monogram']}</div>
      <div class="model-context-copy">
        <strong>{meta['name']}</strong>
      </div>
      {metric_html}
    </div>
    """


def _render_sidebar(registry: ModelRegistry) -> str:
    available = set(registry.available_models())
    rows: list[str] = []
    for model_name in MODEL_ORDER:
        if model_name not in available:
            continue
        meta = MODEL_META[model_name]
        rows.append(
            f"""
            <div class="side-model">
              <div class="side-model-mark {meta['color_class']}">{meta['monogram']}</div>
              <div class="side-model-text">
                <strong>{meta['name']}</strong>
              </div>
            </div>
            """
        )
    with st.sidebar:
        _render_html(
            """
            <div class="sidebar-brand">
              <div class="brand-mark">
                <div class="brand-bars"><i></i><i></i><i></i><i></i><i></i></div>
              </div>
              <div>
                <div class="brand-name">Spotify<span>Pulse</span></div>
              </div>
            </div>
            """,
        )
        page = st.radio(
            "Navigasi halaman",
            options=list(PAGES),
            format_func=lambda item: NAV_DISPLAY[item],
            key=NAV_KEY,
            label_visibility="collapsed",
        )
        _render_html(
            f"""
            <div class="side-rule"></div>
            <div class="side-caption">Model</div>
            <div class="side-model-list">{''.join(rows)}</div>
            """,
        )
    return str(page)


def _friendly_inference_error(exc: Exception, model_name: str) -> str:
    label = _model_name(model_name)
    detail = " ".join(str(exc).split())
    if len(detail) > 200:
        detail = detail[:197].rstrip() + "…"
    if isinstance(exc, (ValueError, TypeError)):
        return f"Input tidak dapat diproses: {detail}" if detail else "Input tidak valid."
    if isinstance(exc, FileNotFoundError):
        return f"Model {label} belum tersedia. Pastikan folder models/ lengkap."
    if isinstance(exc, ImportError):
        return f"Model {label} tidak dapat dijalankan karena komponen pendukungnya belum terpasang."
    if isinstance(exc, MemoryError):
        return f"Memori tidak cukup untuk memuat {label}. Coba model lain."
    if isinstance(exc, OSError):
        return f"Model {label} gagal dimuat."
    return f"Terjadi kendala saat menjalankan {label}. Coba lagi."


def _spinner_message(model_name: str, was_loaded: bool) -> str:
    label = _model_name(model_name)
    if was_loaded:
        return f"Menjalankan prediksi dengan {label}…"
    return f"Memuat model {label} untuk pertama kali…"


def _dataset_totals(manifest: Mapping[str, Any]) -> tuple[int, int, int]:
    counts = manifest.get("counts", {})
    if not isinstance(counts, Mapping):
        counts = {}
    raw = _safe_float(counts.get("raw_rows"))
    selected = _safe_float(counts.get("selected_rows"))
    dropped = _safe_float(counts.get("dropped_rows"))
    raw_int = int(round(raw)) if raw is not None else _sum_distribution(manifest.get("raw_label_distribution"))
    selected_int = (
        int(round(selected))
        if selected is not None
        else _sum_distribution(manifest.get("selected_label_distribution"))
    )
    dropped_int = int(round(dropped)) if dropped is not None else max(raw_int - selected_int, 0)
    return raw_int, selected_int, dropped_int


def _render_hero(manifest: Mapping[str, Any], metrics: Mapping[str, Any]) -> None:
    _, selected_total, _ = _dataset_totals(manifest)
    indo_f1 = _metric(metrics, INDOBERT_MODEL, "test", "macro_f1")
    bilstm_f1 = _metric(metrics, BILSTM_MODEL, "test", "macro_f1")

    with st.container(key="hero_card"):
        copy_col, visual_col = st.columns([1.28, 0.9], gap="large", vertical_alignment="center")
        with copy_col:
            _render_html(
                """
                <h1 class="hero-title">Analisis sentimen <span class="grad-text">ulasan Spotify</span> Indonesia.</h1>
                <p class="hero-lead">
                  Klasifikasi ulasan ke dalam sentimen negatif, netral, dan positif
                  menggunakan BiLSTM-Attention dan IndoBERT.
                </p>
                """,
            )
            button_predict, button_eval = st.columns([1.05, 1.0], gap="small")
            with button_predict:
                st.button(
                    "Mulai prediksi",
                    key="hero_predict_button",
                    type="primary",
                    width="stretch",
                    on_click=_go_to_page,
                    args=(PAGE_PREDICT,),
                )
            with button_eval:
                st.button(
                    "Lihat evaluasi",
                    key="hero_eval_button",
                    width="stretch",
                    on_click=_go_to_page,
                    args=(PAGE_EVAL,),
                )
        with visual_col:
            _render_html(
                f"""
                <div class="hero-visual" aria-hidden="true">
                  <div class="orbit orbit-1"></div>
                  <div class="orbit orbit-2"></div>
                  <div class="signal-disc">
                    <div class="signal-content">
                      <strong class="signal-number">{_fmt_int(selected_total)}</strong>
                      <span class="signal-caption">ulasan terpilih</span>
                      <div class="eq-bars"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
                    </div>
                  </div>
                  <div class="float-stat stat-bert">
                    <div class="float-head"><i class="dot indobert-dot"></i>IndoBERT</div>
                    <strong>{_pct(indo_f1, 2)}</strong>
                    <span>Test Macro-F1</span>
                  </div>
                  <div class="float-stat stat-bilstm">
                    <div class="float-head"><i class="dot bilstm-dot"></i>BiLSTM-Attention</div>
                    <strong>{_pct(bilstm_f1, 2)}</strong>
                    <span>Test Macro-F1</span>
                  </div>
                </div>
                """,
            )


def _kpi_grid_html(manifest: Mapping[str, Any]) -> str:
    raw_total, selected_total, dropped_total = _dataset_totals(manifest)
    retention = (selected_total / raw_total) if raw_total else None
    selected_distribution = manifest.get("selected_label_distribution", {})
    class_count = sum(1 for label in LABELS if _safe_float(selected_distribution.get(label)) is not None)
    cards = [
        ("Ulasan mentah", _fmt_int(raw_total), "Data awal sebelum pembersihan"),
        (
            "Ulasan terpilih",
            _fmt_int(selected_total),
            f"{_pct(retention, 1)} dari data mentah · {_fmt_int(dropped_total)} dieliminasi",
        ),
        ("Kelas sentimen", str(class_count), "Negatif · Netral · Positif"),
        ("Model", str(len(MODEL_ORDER)), "BiLSTM-Attention · IndoBERT"),
    ]
    return (
        '<div class="kpi-grid">'
        + "".join(
            f"""
            <div class="kpi-card">
              <div class="kpi-value">{value}</div>
              <div class="kpi-label">{label}</div>
              <div class="kpi-sub">{sub}</div>
            </div>
            """
            for label, value, sub in cards
        )
        + "</div>"
    )


def _sentiment_donut_figure(distribution: Mapping[str, Any]) -> go.Figure:
    counts = [max(0, int(round(_safe_float(distribution.get(label)) or 0))) for label in LABELS]
    total = sum(counts)
    figure = go.Figure(
        go.Pie(
            labels=[LABEL_DISPLAY[label] for label in LABELS],
            values=counts,
            hole=0.72,
            sort=False,
            direction="clockwise",
            textinfo="none",
            marker=dict(
                colors=[LABEL_COLORS[label] for label in LABELS],
                line=dict(color="#FFFFFF", width=5),
            ),
            hovertemplate="<b>%{label}</b><br>%{value:,} ulasan<extra></extra>",
            showlegend=False,
        )
    )
    _style_figure(figure, height=300, showlegend=False, margin={"l": 4, "r": 4, "t": 4, "b": 4})
    figure.add_annotation(
        x=0.5,
        y=0.54,
        text=f"<b>{_fmt_int(total)}</b>",
        showarrow=False,
        font=dict(family="Segoe UI, sans-serif", size=28, color="#292F2B"),
    )
    figure.add_annotation(
        x=0.5,
        y=0.405,
        text="ulasan terpilih",
        showarrow=False,
        font=dict(family="Segoe UI, sans-serif", size=11, color="#6F7A72"),
    )
    return figure


def _donut_legend_html(distribution: Mapping[str, Any]) -> str:
    total = _sum_distribution(distribution)
    items = []
    for label in LABELS:
        count = max(0, int(round(_safe_float(distribution.get(label)) or 0)))
        share = (count / total) if total else None
        items.append(
            f"""
            <div class="donut-legend-item">
              <div class="legend-label"><i class="dot {label}"></i>{LABEL_DISPLAY[label]}</div>
              <strong>{_fmt_int(count)}</strong>
              <span>{_pct(share, 1)}</span>
            </div>
            """
        )
    return f'<div class="donut-legend">{"".join(items)}</div>'


def _split_composition_html(manifest: Mapping[str, Any]) -> str:
    split_summary = manifest.get("split_summary", {})
    if not isinstance(split_summary, Mapping):
        split_summary = {}
    rows: list[str] = []
    for split_key, split_name in (("train", "Train"), ("validation", "Validation"), ("test", "Test")):
        info = split_summary.get(split_key, {})
        if not isinstance(info, Mapping):
            info = {}
        counts = info.get("selected_label_counts", {})
        if not isinstance(counts, Mapping):
            counts = {}
        values = {label: max(0, int(round(_safe_float(counts.get(label)) or 0))) for label in LABELS}
        total = sum(values.values())
        if total == 0:
            total = max(0, int(round(_safe_float(info.get("selected_rows")) or 0)))
        segments = []
        count_items = []
        for label in LABELS:
            count = values[label]
            width = (count / total * 100.0) if total else 0.0
            segments.append(f'<span class="stack-seg {label}" style="width:{width:.3f}%"></span>')
            count_items.append(
                f'<span><i class="dot {label}"></i>{LABEL_DISPLAY[label]} <strong>{_fmt_int(count)}</strong></span>'
            )
        rows.append(
            f"""
            <div class="split-row">
              <div class="split-head">
                <span class="split-name">{split_name}</span>
                <span class="split-total">{_fmt_int(total)} ulasan</span>
              </div>
              <div class="stack-bar" aria-label="Komposisi sentimen {split_name}">{"".join(segments)}</div>
              <div class="split-counts">{"".join(count_items)}</div>
            </div>
            """
        )
    note = (
        '<div class="panel-note">Pembagian berbasis waktu: Train ≤ Mar 2025, '
        "Validation Apr–Agu 2025, Test ≥ Sep 2025.</div>"
    )
    return f'<div class="split-list">{"".join(rows)}</div>{note}'


def _render_dataset_section(manifest: Mapping[str, Any]) -> None:
    selected_distribution = manifest.get("selected_label_distribution", {})
    if not isinstance(selected_distribution, Mapping):
        selected_distribution = {}
    _render_html(_section_head_html("", "Distribusi data"))
    dist_col, split_col = st.columns([1.0, 1.06], gap="large")
    with dist_col:
        with st.container(key="overview_distribution_card"):
            _render_html(
                """
                <div class="panel-head">
                  <div><h3>Distribusi sentimen</h3></div>
                </div>
                """,
            )
            st.plotly_chart(
                _sentiment_donut_figure(selected_distribution),
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
                key="overview_donut_chart",
            )
            _render_html(_donut_legend_html(selected_distribution))
    with split_col:
        with st.container(key="overview_split_card"):
            _render_html(
                """
                <div class="panel-head">
                  <div><h3>Pembagian data</h3></div>
                </div>
                """,
            )
            _render_html(_split_composition_html(manifest))


def _model_cards_html(configs: Mapping[str, Any], metrics: Mapping[str, Any]) -> str:
    cards: list[str] = []
    for model_name in MODEL_ORDER:
        meta = MODEL_META[model_name]
        config = configs.get(model_name, {})
        if not isinstance(config, Mapping):
            config = {}
        sequence = config.get("sequence", {}) if isinstance(config.get("sequence"), Mapping) else {}
        max_len = _safe_float(sequence.get("max_length"))
        test_f1 = _metric(metrics, model_name, "test", "macro_f1")
        test_acc = _metric(metrics, model_name, "test", "accuracy")
        max_len_text = f"Maks. {_fmt_int(max_len)} token" if max_len is not None else "Maks. token —"
        tags = [meta["framework"], max_len_text]
        tags_html = "".join(f"<span>{escape(tag)}</span>" for tag in tags)
        cards.append(
            f"""
            <article class="model-card {meta['color_class']}">
              <div class="model-card-top">
                <div class="model-mark {meta['color_class']}">{meta['monogram']}</div>
              </div>
              <h3>{escape(meta['name'])}</h3>
              <div class="tag-row">{tags_html}</div>
              <div class="model-metrics">
                <div><span>Test Macro-F1</span><strong>{_pct(test_f1, 2)}</strong></div>
                <div><span>Test Accuracy</span><strong>{_pct(test_acc, 2)}</strong></div>
              </div>
            </article>
            """
        )
    return f'<div class="model-grid">{"".join(cards)}</div>'


def _overview_metrics_table_html(metrics: Mapping[str, Any]) -> str:
    test_n = _metric(metrics, INDOBERT_MODEL, "test", "n_samples")
    columns: list[tuple[str, list[float | None], str | None]] = [
        ("Val Accuracy", [_metric(metrics, m, "validation", "accuracy") for m in MODEL_ORDER], None),
        ("Val Macro-F1", [_metric(metrics, m, "validation", "macro_f1") for m in MODEL_ORDER], None),
        ("Test Accuracy", [_metric(metrics, m, "test", "accuracy") for m in MODEL_ORDER], None),
        ("Test Macro-F1", [_metric(metrics, m, "test", "macro_f1") for m in MODEL_ORDER], None),
        ("Test Weighted-F1", [_metric(metrics, m, "test", "weighted_f1") for m in MODEL_ORDER], None),
        ("Neutral F1 · Test", [_neutral_f1(metrics, m, "test") for m in MODEL_ORDER], "neutral"),
    ]
    header = '<tr><th>Model</th>' + "".join(f'<th class="num">{escape(title)}</th>' for title, _, _ in columns) + "</tr>"
    best_values: list[float | None] = []
    for _, values, _ in columns:
        available = [value for value in values if value is not None]
        best_values.append(max(available) if available else None)
    body_rows: list[str] = []
    for index, model_name in enumerate(MODEL_ORDER):
        meta = MODEL_META[model_name]
        cells: list[str] = []
        for column_index, (_, values, fill_override) in enumerate(columns):
            value = values[index]
            best = best_values[column_index]
            is_best = (
                value is not None
                and best is not None
                and math.isclose(value, best, rel_tol=1e-12, abs_tol=1e-12)
            )
            fill_class = fill_override or meta["color_class"]
            width = max(0.0, min(100.0, value * 100.0)) if value is not None else 0.0
            cells.append(
                f"""
                <td class="num {'best-cell' if is_best else ''}">
                  <div class="metric-bar-cell">
                    <span class="metric-value">{_pct(value, 2)}</span>
                    <span class="micro-track"><span class="micro-fill {fill_class}" style="width:{width:.2f}%"></span></span>
                  </div>
                </td>
                """
            )
        body_rows.append(
            f"""
            <tr>
              <td><span class="model-name-cell"><i class="dot {meta['color_class']}-dot"></i>{meta['name']}</span></td>
              {''.join(cells)}
            </tr>
            """
        )
    return f"""
    <div class="glass-panel">
      <div class="panel-head">
        <div>
          <h3>Perbandingan model</h3>
        </div>
        <span class="panel-badge">Test · {_fmt_int(test_n)} ulasan</span>
      </div>
      <div class="table-scroll">
        <table class="data-table compare-table">
          <thead>{header}</thead>
          <tbody>{''.join(body_rows)}</tbody>
        </table>
      </div>
    </div>
    """


def _render_overview_page(registry: ModelRegistry) -> None:
    try:
        manifest = _read_json(MANIFEST_PATH)
        configs = {
            model_name: _read_json(f"models/{model_name}/config.json")
            for model_name in MODEL_ORDER
        }
        metrics = {
            model_name: {
                split: _read_json(f"models/{model_name}/metrics_{split}.json")
                for split in SPLITS
            }
            for model_name in MODEL_ORDER
        }
    except ArtifactError as exc:
        _render_page_intro("", "Ringkasan")
        st.error(f"Data ringkasan belum dapat ditampilkan. {exc}")
        return

    if not isinstance(manifest, Mapping):
        manifest = {}
    _render_hero(manifest, metrics)
    _render_html(_kpi_grid_html(manifest))
    _render_dataset_section(manifest)
    _render_html(_section_head_html("", "Model yang digunakan"))
    _render_html(_model_cards_html(configs, metrics))
    _render_html(_section_head_html("", "Performa di data test"))
    _render_html(_overview_metrics_table_html(metrics))


def _load_test_metrics_optional() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        try:
            payload = _read_json(f"models/{model_name}/metrics_test.json")
        except ArtifactError:
            continue
        if isinstance(payload, Mapping):
            result[model_name] = dict(payload)
    return result


def _empty_single_state_html() -> str:
    return """
    <div class="empty-state">
      <div class="empty-art">
        <div class="empty-ring"></div>
        <div class="empty-bars"><i></i><i></i><i></i><i></i><i></i><i></i></div>
      </div>
      <h3>Hasil prediksi akan tampil di sini</h3>
      <p>Tulis satu ulasan untuk memulai.</p>
    </div>
    """



def _handle_single_submission(
    registry: ModelRegistry,
    model_name: str,
    raw_text: str | None,
) -> None:
    st.session_state[SINGLE_ERROR_KEY] = None
    st.session_state[SINGLE_RESULT_KEY] = None

    text = "" if raw_text is None else raw_text

    if not text.strip():
        st.session_state[SINGLE_ERROR_KEY] = "Ulasan belum diisi."
        return

    try:
        predictor = registry.get_predictor(model_name)
        was_loaded = bool(predictor.is_loaded)

        with st.spinner(_spinner_message(model_name, was_loaded)):
            result = registry.predict(model_name, text)

        if not isinstance(result, PredictionResult):
            raise RuntimeError("Hasil prediksi tidak dikenali.")

        st.session_state[SINGLE_RESULT_KEY] = {
            "model": model_name,
            "text": text,
            "result": result,
        }

    except Exception as exc:
        logging.exception(
            "Gagal menjalankan prediksi single untuk model %s",
            model_name,
        )

        st.session_state[SINGLE_ERROR_KEY] = (
            _friendly_inference_error(exc, model_name)
        )


def _single_result_panel_header(model_name: str | None = None) -> str:
    chip = ""
    if model_name in MODEL_META:
        meta = MODEL_META[model_name]
        chip = (
            f'<span class="model-chip {meta["color_class"]}">'
            f'<i class="dot {meta["color_class"]}-dot"></i>{meta["name"]}</span>'
        )
    return f"""
    <div class="panel-head compact">
      <div><h3>Hasil prediksi</h3></div>
      {chip}
    </div>
    """


def _render_single_result_body(bundle: Mapping[str, Any]) -> None:
    model_name = str(bundle.get("model", ""))
    result = bundle.get("result")
    if model_name not in MODEL_META or not isinstance(result, PredictionResult):
        st.error("Hasil prediksi tidak dapat ditampilkan.")
        return
    label = result.label
    probabilities = result.probabilities
    stops: list[str] = []
    cursor = 0.0
    for index, current_label in enumerate(LABELS):
        start = max(0.0, min(100.0, cursor * 100.0))
        if index == len(LABELS) - 1:
            end = 100.0
        else:
            cursor += float(probabilities[current_label])
            end = max(start, min(100.0, cursor * 100.0))
        stops.append(f"{LABEL_COLORS[current_label]} {start:.2f}% {end:.2f}%")
    ring_background = f"conic-gradient({', '.join(stops)})"

    probability_rows: list[str] = []
    for current_label in LABELS:
        value = float(probabilities[current_label])
        width = max(0.0, min(100.0, value * 100.0))
        probability_rows.append(
            f"""
            <div class="prob-row">
              <div class="prob-row-head">
                <span class="prob-label">
                  <i class="dot {current_label}"></i>{LABEL_DISPLAY[current_label]}
                </span>
                <strong>{_pct(value, 1)}</strong>
              </div>
              <div class="prob-track">
                <span class="prob-fill {current_label}" style="width:{width:.2f}%"></span>
              </div>
            </div>
            """
        )

    source_text = str(bundle.get("text", ""))
    snippet = _truncate_for_display(source_text, 190)
    _render_html(
        f"""
        <div class="result-hero {label}">
          <div class="prob-ring" style="--ring-bg: {ring_background};">
            <div class="prob-ring-inner">
              <span>Keyakinan</span>
              <strong>{_pct(result.confidence, 1)}</strong>
            </div>
          </div>
          <div class="result-copy">
            <span class="result-caption">Sentimen</span>
            <div class="result-main-label">
              <span class="sentiment-orb"></span>
              <h2>{LABEL_DISPLAY[label]}</h2>
            </div>
            <p>{LABEL_DESCRIPTIONS[label]}</p>
          </div>
        </div>
        <div class="result-excerpt-block">
          <span class="micro-caption">Ulasan</span>
          <p class="result-excerpt">“{escape(snippet, quote=True)}”</p>
        </div>
        <div class="prob-block">
          <div class="prob-block-head">
            <span>Distribusi probabilitas</span>
          </div>
          {''.join(probability_rows)}
        </div>
        """,
    )


def _render_single_result_panel() -> None:
    error = st.session_state.get(SINGLE_ERROR_KEY)
    bundle = st.session_state.get(SINGLE_RESULT_KEY)
    used_model: str | None = None
    if not error and isinstance(bundle, Mapping) and bundle.get("model") in MODEL_META:
        used_model = str(bundle["model"])
    _render_html(_single_result_panel_header(used_model))
    if error:
        st.error(str(error))
        return
    if not isinstance(bundle, Mapping):
        _render_html(_empty_single_state_html())
        return
    _render_single_result_body(bundle)


def _render_single_prediction_page(registry: ModelRegistry) -> None:
    _render_page_intro(
        "",
        "Prediksi sentimen satu ulasan",
        "Masukkan satu ulasan Spotify berbahasa Indonesia untuk melihat sentimen dan probabilitasnya.",
    )
    model_options = _model_options(registry)
    if not model_options:
        st.error("Tidak ada model yang tersedia.")
        return
    test_metrics = _load_test_metrics_optional()
    input_col, result_col = st.columns([1.08, 0.92], gap="large", vertical_alignment="top")
    with input_col:
        with st.container(key="single_input_card"):
            _render_html(
                """
                <div class="panel-head compact">
                  <div><h3>Pilih model dan tulis ulasan</h3></div>
                </div>
                """,
            )
            selected_model = st.radio(
                "Model",
                options=model_options,
                format_func=_model_name,
                horizontal=True,
                key="single_model",
            )
            _render_html(
                _model_context_html(selected_model, test_metrics.get(selected_model)),
            )
            with st.form("single_prediction_form", border=False, clear_on_submit=False):
                raw_text = st.text_area(
                    "Ulasan Spotify",
                    key="single_text",
                    height=190,
                    placeholder=(
                        "Contoh: Fitur shuffle-nya makin pintar, tapi iklannya masih "
                        "terlalu sering muncul saat saya mendengarkan musik."
                    ),
                )
                submitted = st.form_submit_button(
                    "Analisis sentimen",
                    type="primary",
                    width="stretch",
                )
            if submitted:
                _handle_single_submission(registry, selected_model, raw_text)
    with result_col:
        with st.container(key="single_result_card"):
            _render_single_result_panel()


def _empty_batch_state_html() -> str:
    return """
    <div class="empty-state">
      <div class="empty-art">
        <div class="empty-ring"></div>
        <div class="empty-bars"><i></i><i></i><i></i><i></i><i></i><i></i></div>
      </div>
      <h3>Hasil prediksi akan tampil di sini</h3>
      <p>Masukkan minimal satu ulasan untuk memulai.</p>
    </div>
    """


def _handle_batch_submission(
    registry: ModelRegistry,
    model_name: str,
    raw_text: str | None,
) -> None:
    st.session_state[BATCH_ERROR_KEY] = None
    st.session_state[BATCH_RESULT_KEY] = None

    text = "" if raw_text is None else raw_text

    if not text.strip():
        st.session_state[BATCH_ERROR_KEY] = "Daftar ulasan masih kosong."
        return

    lines = text.splitlines()

    if not lines:
        st.session_state[BATCH_ERROR_KEY] = "Tidak ada baris ulasan yang dapat diproses."
        return

    blank_lines = [
        str(index + 1)
        for index, line in enumerate(lines)
        if not line.strip()
    ]

    if blank_lines:
        shown = ", ".join(blank_lines[:8])
        remainder = (
            f", dan {len(blank_lines) - 8} baris lain"
            if len(blank_lines) > 8
            else ""
        )
        st.session_state[BATCH_ERROR_KEY] = (
            f"Baris {shown}{remainder} kosong atau hanya berisi spasi. "
            "Hapus baris tersebut sebelum menjalankan prediksi."
        )
        return

    try:
        predictor = registry.get_predictor(model_name)
        was_loaded = bool(predictor.is_loaded)

        with st.spinner(_spinner_message(model_name, was_loaded)):
            results = registry.predict_batch(model_name, lines)

        result_list = list(results)

        if len(result_list) != len(lines):
            raise RuntimeError(
                "Jumlah hasil prediksi tidak sesuai dengan jumlah ulasan."
            )

        if not all(isinstance(item, PredictionResult) for item in result_list):
            raise RuntimeError("Hasil prediksi tidak dapat ditampilkan.")

        st.session_state[BATCH_RESULT_KEY] = {
            "model": model_name,
            "texts": lines,
            "results": result_list,
        }

    except Exception as exc:
        st.session_state[BATCH_ERROR_KEY] = _friendly_inference_error(
            exc, model_name
        )


def _batch_result_panel_header(model_name: str | None = None, count: int | None = None) -> str:
    chip = ""
    if model_name in MODEL_META:
        meta = MODEL_META[model_name]
        chip = (
            f'<span class="model-chip {meta["color_class"]}">'
            f'<i class="dot {meta["color_class"]}-dot"></i>{meta["name"]}</span>'
        )
    badge = f'<span class="panel-badge">{_fmt_int(count)} ulasan</span>' if count is not None else ""
    return f"""
    <div class="panel-head compact">
      <div><h3>Hasil prediksi</h3></div>
      <div style="display:flex; gap:.4rem; flex-wrap:wrap; justify-content:flex-end;">{badge}{chip}</div>
    </div>
    """


def _render_batch_result_body(bundle: Mapping[str, Any]) -> None:
    model_name = str(bundle.get("model", ""))
    texts = bundle.get("texts")
    results = bundle.get("results")
    if (
        model_name not in MODEL_META
        or not isinstance(texts, list)
        or not isinstance(results, list)
        or len(texts) != len(results)
    ):
        st.error("Hasil prediksi batch tidak dapat ditampilkan.")
        return

    counts: Counter[str] = Counter()
    rows: list[str] = []
    for index, (source_text, result) in enumerate(zip(texts, results), start=1):
        if not isinstance(result, PredictionResult):
            st.error("Hasil prediksi batch tidak dapat ditampilkan.")
            return
        label = result.label
        counts[label] += 1
        probabilities = result.probabilities
        confidence_width = max(0.0, min(100.0, float(result.confidence) * 100.0))
        rows.append(
            f"""
            <tr>
              <td class="col-index">{index:02d}</td>
              <td class="col-review">{escape(str(source_text))}</td>
              <td class="col-sentiment">
                <span class="sentiment-badge {label}"><i class="dot {label}"></i>{LABEL_DISPLAY[label]}</span>
              </td>
              <td>
                <div class="conf-cell">
                  <span class="micro-track"><span class="micro-fill {label}" style="width:{confidence_width:.2f}%"></span></span>
                  <strong>{_pct(result.confidence, 1)}</strong>
                </div>
              </td>
              <td class="col-prob">{_pct(probabilities['negative'], 1)}</td>
              <td class="col-prob">{_pct(probabilities['neutral'], 1)}</td>
              <td class="col-prob">{_pct(probabilities['positive'], 1)}</td>
            </tr>
            """
        )

    summary_chips = [
        f'<span class="summary-chip">Total <strong>{_fmt_int(len(results))}</strong></span>'
    ]
    for label in LABELS:
        summary_chips.append(
            f'<span class="summary-chip"><i class="dot {label}"></i>{LABEL_DISPLAY[label]} '
            f"<strong>{counts.get(label, 0)}</strong></span>"
        )
    table_html = f"""
    <div class="table-scroll batch-table-wrap" style="max-height: 620px; overflow-y: auto;">
      <table class="data-table batch-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Ulasan</th>
            <th>Sentimen</th>
            <th>Keyakinan</th>
            <th class="col-prob">P(Negatif)</th>
            <th class="col-prob">P(Netral)</th>
            <th class="col-prob">P(Positif)</th>
          </tr>
        </thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    """
    _render_html(
        f"""
        <div class="batch-summary">{''.join(summary_chips)}</div>
        {table_html}
        """,
    )


def _render_batch_result_panel() -> None:
    error = st.session_state.get(BATCH_ERROR_KEY)
    bundle = st.session_state.get(BATCH_RESULT_KEY)
    used_model: str | None = None
    count: int | None = None
    if not error and isinstance(bundle, Mapping):
        if bundle.get("model") in MODEL_META:
            used_model = str(bundle["model"])
        if isinstance(bundle.get("results"), list):
            count = len(bundle["results"])
    _render_html(_batch_result_panel_header(used_model, count))
    if error:
        st.error(str(error))
        return
    if not isinstance(bundle, Mapping):
        _render_html(_empty_batch_state_html())
        return
    _render_batch_result_body(bundle)


def _render_batch_prediction_page(registry: ModelRegistry) -> None:
    _render_page_intro(
        "",
        "Prediksi sentimen banyak ulasan",
        "Tempel beberapa ulasan Spotify, satu ulasan per baris.",
    )
    model_options = _model_options(registry)
    if not model_options:
        st.error("Tidak ada model yang tersedia.")
        return
    test_metrics = _load_test_metrics_optional()
    with st.container(key="batch_input_card"):
        _render_html(
            """
            <div class="panel-head compact">
              <div><h3>Pilih model dan tempel daftar ulasan</h3></div>
            </div>
            """,
        )
        selected_model = st.radio(
            "Model",
            options=model_options,
            format_func=_model_name,
            horizontal=True,
            key="batch_model",
        )
        _render_html(
            _model_context_html(selected_model, test_metrics.get(selected_model)),
        )
        with st.form("batch_prediction_form", border=False, clear_on_submit=False):
            raw_batch = st.text_area(
                "Daftar ulasan — satu ulasan per baris",
                key="batch_text",
                height=230,
                placeholder=(
                    "Contoh:\n"
                    "Fitur shuffle-nya makin pintar, tapi iklannya masih terlalu sering muncul.\n"
                    "Aplikasi sering gagal memutar lagu saat koneksi tidak stabil.\n"
                    "Tampilan barunya nyaman dipakai dan pencarian lagu makin cepat."
                ),
            )
            submitted = st.form_submit_button(
                "Jalankan prediksi batch",
                type="primary",
                width="stretch",
            )
        if submitted:
            _handle_batch_submission(registry, selected_model, raw_batch)
    with st.container(key="batch_result_card"):
        _render_batch_result_panel()


@st.cache_data(show_spinner=False)
def _load_evaluation_bundle() -> dict[str, Any]:
    metrics = {
        model_name: {
            split: _read_json(f"models/{model_name}/metrics_{split}.json")
            for split in SPLITS
        }
        for model_name in MODEL_ORDER
    }
    reports = {
        model_name: {
            split: _read_json(f"models/{model_name}/classification_report_{split}.json")
            for split in SPLITS
        }
        for model_name in MODEL_ORDER
    }
    histories = {
        model_name: _read_json(f"models/{model_name}/history.json")
        for model_name in MODEL_ORDER
    }
    return {"metrics": metrics, "reports": reports, "histories": histories}


def _leader_pair(
    values: Mapping[str, float | None],
) -> tuple[str, str, float | None, float | None]:
    leader = max(
        MODEL_ORDER,
        key=lambda item: values.get(item) if values.get(item) is not None else -1.0,
    )
    other = next(item for item in MODEL_ORDER if item != leader)
    return leader, other, values.get(leader), values.get(other)


def _eval_insights_html(metrics: Mapping[str, Any]) -> str:
    test_f1 = {model: _metric(metrics, model, "test", "macro_f1") for model in MODEL_ORDER}
    test_acc = {model: _metric(metrics, model, "test", "accuracy") for model in MODEL_ORDER}
    neutral = {model: _neutral_f1(metrics, model, "test") for model in MODEL_ORDER}

    f1_leader, f1_other, f1_best, f1_rest = _leader_pair(test_f1)
    acc_leader, acc_other, acc_best, acc_rest = _leader_pair(test_acc)
    neu_leader, neu_other, neu_best, neu_rest = _leader_pair(neutral)

    cards = [
        (
            "Macro-F1 test",
            "",
            f1_leader,
            f1_best,
            f"{MODEL_META[f1_other]['name']}: {_pct(f1_rest, 2)} · metrik utama karena kelas tidak seimbang.",
        ),
        (
            "Accuracy test",
            "",
            acc_leader,
            acc_best,
            f"{MODEL_META[acc_other]['name']}: {_pct(acc_rest, 2)}.",
        ),
        (
            "F1 netral · test",
            "amber",
            neu_leader,
            neu_best,
            f"{MODEL_META[neu_other]['name']}: {_pct(neu_rest, 2)} · terendah di antara tiga kelas.",
        ),
    ]
    html_cards = []
    for label, extra_class, model_name, value, sub in cards:
        meta = MODEL_META[model_name]
        html_cards.append(
            f"""
            <div class="insight-card {extra_class}">
              <div class="insight-top">
                <span class="insight-label">{label}</span>
              </div>
              <div class="insight-model"><i class="dot {meta['color_class']}-dot"></i>{meta['name']}</div>
              <div class="insight-value">{_pct(value, 2)}</div>
              <div class="insight-sub">{sub}</div>
            </div>
            """
        )
    return f'<div class="insight-grid">{"".join(html_cards)}</div>'


def _comparison_table_html(metrics: Mapping[str, Any]) -> str:
    rows: list[str] = []
    for model_name in MODEL_ORDER:
        meta = MODEL_META[model_name]
        for split in SPLITS:
            rows.append(
                f"""
                <tr>
                  <td><span class="model-name-cell"><i class="dot {meta['color_class']}-dot"></i>{meta['name']}</span></td>
                  <td><span class="split-pill">{SPLIT_LABELS[split]}</span></td>
                  <td class="num">{_fmt_int(_metric(metrics, model_name, split, "n_samples"))}</td>
                  <td class="num">{_pct(_metric(metrics, model_name, split, "accuracy"), 2)}</td>
                  <td class="num">{_pct(_metric(metrics, model_name, split, "macro_precision"), 2)}</td>
                  <td class="num">{_pct(_metric(metrics, model_name, split, "macro_recall"), 2)}</td>
                  <td class="num"><strong style="color:#285943;">{_pct(_metric(metrics, model_name, split, "macro_f1"), 2)}</strong></td>
                  <td class="num">{_pct(_metric(metrics, model_name, split, "weighted_f1"), 2)}</td>
                </tr>
                """
            )
    return f"""
    <div class="glass-panel">
      <div class="panel-head">
        <div>
          <h3>Metrik validation dan test</h3>
        </div>
      </div>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Split</th>
              <th class="num">Sampel</th>
              <th class="num">Accuracy</th>
              <th class="num">Macro Precision</th>
              <th class="num">Macro Recall</th>
              <th class="num">Macro-F1</th>
              <th class="num">Weighted-F1</th>
            </tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>
    </div>
    """


def _split_comparison_figure(metrics: Mapping[str, Any], split: str) -> go.Figure:
    metric_labels = ["Accuracy", "Macro-F1", "Weighted-F1"]
    figure = go.Figure()
    for model_name in MODEL_ORDER:
        meta = MODEL_META[model_name]
        values = [
            _metric(metrics, model_name, split, "accuracy"),
            _metric(metrics, model_name, split, "macro_f1"),
            _metric(metrics, model_name, split, "weighted_f1"),
        ]
        figure.add_trace(
            go.Bar(
                name=meta["name"],
                x=metric_labels,
                y=values,
                marker=dict(color=meta["color"], line=dict(width=0)),
                opacity=0.93,
                text=[_pct(value, 1) for value in values],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10, color="#3A443E"),
                hovertemplate=f"<b>{meta['name']}</b><br>%{{x}}: %{{y:.2%}}<extra></extra>",
            )
        )
    _style_figure(figure, height=305, margin={"l": 8, "r": 8, "t": 48, "b": 8})
    figure.update_layout(barmode="group", bargap=0.34, bargroupgap=0.12)
    figure.update_yaxes(
        range=[0, 1.14],
        tickvals=[0, 0.25, 0.5, 0.75, 1],
        ticktext=["0%", "25%", "50%", "75%", "100%"],
    )
    figure.update_xaxes(tickfont=dict(size=11, color="#3A443E"))
    return figure


def _render_eval_comparison(metrics: Mapping[str, Any]) -> None:
    _render_html(_section_head_html("", "Perbandingan validation dan test"))
    _render_html(_comparison_table_html(metrics))
    validation_col, test_col = st.columns(2, gap="large")
    for split, column in (("validation", validation_col), ("test", test_col)):
        sample_count = _metric(metrics, INDOBERT_MODEL, split, "n_samples")
        with column:
            with st.container(key=f"eval_chart_{split}"):
                _render_html(
                    f"""
                    <div class="panel-head compact">
                      <div><h3>{SPLIT_LABELS[split]}</h3></div>
                      <span class="panel-badge">{_fmt_int(sample_count)} ulasan</span>
                    </div>
                    """,
                )
                st.plotly_chart(
                    _split_comparison_figure(metrics, split),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                    key=f"eval_metrics_chart_{split}",
                )


def _classification_report_html(
    report: Mapping[str, Any],
    model_name: str,
    split: str,
) -> str:
    rows: list[str] = []
    for label in LABELS:
        entry = report.get(label, {})
        if not isinstance(entry, Mapping):
            entry = {}
        precision = entry.get("precision")
        recall = entry.get("recall")
        f1 = entry.get("f1-score")
        f1_width = max(0.0, min(100.0, (_safe_float(f1) or 0.0) * 100.0))
        rows.append(
            f"""
            <tr>
              <td><span class="model-name-cell"><i class="dot {label}"></i>{LABEL_DISPLAY[label]}</span></td>
              <td class="num">{_pct(precision, 2)}</td>
              <td class="num">{_pct(recall, 2)}</td>
              <td>
                <div class="f1-cell">
                  <strong>{_pct(f1, 2)}</strong>
                  <span class="micro-track"><span class="micro-fill {label}" style="width:{f1_width:.2f}%"></span></span>
                </div>
              </td>
              <td class="num">{_fmt_int(entry.get('support'))}</td>
            </tr>
            """
        )
    summary_specs = (
        ("accuracy", "Accuracy", True),
        ("macro avg", "Macro avg", False),
        ("weighted avg", "Weighted avg", False),
    )
    for key, display, group_start in summary_specs:
        entry = report.get(key, {})
        if not isinstance(entry, Mapping):
            entry = {}
        extra_class = "avg-row" + (" row-group-start" if group_start else "")
        f1_value = entry.get("f1-score")
        rows.append(
            f"""
            <tr class="{extra_class}">
              <td>{display}</td>
              <td class="num">{_pct(entry.get('precision'), 2)}</td>
              <td class="num">{_pct(entry.get('recall'), 2)}</td>
              <td class="num"><strong>{_pct(f1_value, 2)}</strong></td>
              <td class="num">{_fmt_int(entry.get('support'))}</td>
            </tr>
            """
        )
    macro_entry = report.get("macro avg", {})
    total_support = _safe_float(macro_entry.get("support")) if isinstance(macro_entry, Mapping) else None
    meta = MODEL_META[model_name]
    return f"""
    <div class="panel-head compact">
      <div>
        <span class="section-kicker">Classification report</span>
        <h3>{meta['name']} · {SPLIT_LABELS[split]}</h3>
      </div>
      <span class="panel-badge">{_fmt_int(total_support)} ulasan</span>
    </div>
    <div class="table-scroll">
      <table class="data-table classification-table">
        <thead>
          <tr>
            <th>Kelas</th>
            <th class="num">Precision</th>
            <th class="num">Recall</th>
            <th>F1-score</th>
            <th class="num">Support</th>
          </tr>
        </thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    <div class="panel-note">
      Support adalah jumlah ulasan aktual per kelas.
    </div>
    """


def _rgba(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"


def _confusion_matrix_figure(
    metrics_payload: Mapping[str, Any],
    model_name: str,
    split: str,
) -> go.Figure:
    matrix = metrics_payload.get("confusion_matrix")
    valid_matrix = (
        isinstance(matrix, list)
        and len(matrix) == len(LABELS)
        and all(isinstance(row, list) and len(row) == len(LABELS) for row in matrix)
    )
    if not valid_matrix:
        raise ArtifactError(
            f"Confusion matrix untuk {MODEL_META[model_name]['name']} "
            f"({SPLIT_LABELS.get(split, split)}) tidak tersedia."
        )
    z_values: list[list[float]] = []
    text_values: list[list[str]] = []
    try:
        for row in matrix:
            numeric_row = [float(cell) for cell in row]
            z_values.append(numeric_row)
            text_values.append([_fmt_int(cell) for cell in numeric_row])
    except (TypeError, ValueError) as exc:
        raise ArtifactError("Confusion matrix berisi nilai yang tidak valid.") from exc
    display_labels = [LABEL_DISPLAY[label] for label in LABELS]
    figure = go.Figure(
        go.Heatmap(
            x=display_labels,
            y=display_labels,
            z=z_values,
            text=text_values,
            texttemplate="%{text}",
            textfont=dict(size=15, family="Segoe UI, sans-serif", color="#243029"),
            colorscale=[
                [0.0, "#F1F5EF"],
                [0.45, "#C8DCCF"],
                [1.0, "#84B29A"],
            ],
            showscale=False,
            xgap=6,
            ygap=6,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z:,}<extra></extra>",
        )
    )
    _style_figure(
        figure,
        height=345,
        showlegend=False,
        margin={"l": 8, "r": 8, "t": 58, "b": 8},
    )
    figure.update_xaxes(
        side="top",
        title_text="Prediksi model",
        showgrid=False,
        title_standoff=12,
        tickfont=dict(size=11, color="#3A443E"),
    )
    figure.update_yaxes(
        autorange="reversed",
        title_text="Label aktual",
        showgrid=False,
        tickfont=dict(size=11, color="#3A443E"),
    )
    return figure


def _history_figures(
    model_name: str,
    history: Any,
) -> tuple[go.Figure, go.Figure, int, float]:
    epochs: list[int] = []
    train_losses: list[float | None] = []
    val_losses: list[float | None] = []
    val_f1_values: list[float | None] = []
    if isinstance(history, list):
        for item in history:
            if not isinstance(item, Mapping):
                continue
            epoch = _safe_float(item.get("epoch"))
            if epoch is None:
                continue
            train_loss = _safe_float(item.get("train_loss"))
            if train_loss is None:
                train_loss = _safe_float(item.get("loss"))
            epochs.append(int(round(epoch)))
            train_losses.append(train_loss)
            val_losses.append(_safe_float(item.get("val_loss")))
            val_f1_values.append(_safe_float(item.get("val_macro_f1")))
    valid_f1_pairs = [
        (epoch, value)
        for epoch, value in zip(epochs, val_f1_values)
        if value is not None
    ]
    if not epochs or not valid_f1_pairs:
        raise ArtifactError(
            f"History training {MODEL_META[model_name]['name']} tidak memuat data yang diperlukan."
        )
    best_epoch, best_value = max(valid_f1_pairs, key=lambda pair: pair[1])
    meta = MODEL_META[model_name]
    epoch_range = [min(epochs) - 0.25, max(epochs) + 0.25]

    loss_figure = go.Figure()
    loss_figure.add_trace(
        go.Scatter(
            x=epochs,
            y=train_losses,
            mode="lines+markers",
            name="Train loss",
            line=dict(color="#B96F50", width=2, dash="dot"),
            marker=dict(size=5, color="#B96F50"),
            connectgaps=True,
            hovertemplate="Train loss · epoch %{x}<br>%{y:.4f}<extra></extra>",
        )
    )
    loss_figure.add_trace(
        go.Scatter(
            x=epochs,
            y=val_losses,
            mode="lines+markers",
            name="Validation loss",
            line=dict(color=meta["color"], width=2.6),
            marker=dict(
                size=7,
                color=meta["color"],
                line=dict(color="#FFFFFF", width=1.5),
            ),
            connectgaps=True,
            hovertemplate="Validation loss · epoch %{x}<br>%{y:.4f}<extra></extra>",
        )
    )
    _style_figure(
        loss_figure,
        height=305,
        margin={"l": 8, "r": 8, "t": 46, "b": 8},
    )
    loss_figure.update_xaxes(title_text="Epoch", dtick=1, tickvals=epochs, range=epoch_range)
    loss_figure.update_yaxes(title_text="Loss", tickformat=".2f")

    valid_values = [value for _, value in valid_f1_pairs]
    lower = max(0.0, math.floor((min(valid_values) - 0.05) * 20.0) / 20.0)
    upper = min(1.0, math.ceil((max(valid_values) + 0.04) * 20.0) / 20.0)
    if upper - lower < 0.15:
        upper = min(1.0, lower + 0.15)
    f1_figure = go.Figure(
        go.Scatter(
            x=epochs,
            y=val_f1_values,
            mode="lines+markers",
            name="Validation Macro-F1",
            line=dict(color=meta["color"], width=2.8),
            marker=dict(
                size=8,
                color=meta["color"],
                line=dict(color="#FFFFFF", width=2),
            ),
            fill="tozeroy",
            fillcolor=_rgba(meta["color"], 0.12),
            connectgaps=True,
            hovertemplate="Validation Macro-F1 · epoch %{x}<br>%{y:.2%}<extra></extra>",
        )
    )
    _style_figure(
        f1_figure,
        height=305,
        showlegend=False,
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
    )
    f1_figure.add_vline(
        x=best_epoch,
        line_width=1.2,
        line_dash="dot",
        line_color="rgba(196,154,66,0.8)",
    )
    f1_figure.update_xaxes(title_text="Epoch", dtick=1, tickvals=epochs, range=epoch_range)
    f1_figure.update_yaxes(
        title_text="Macro-F1",
        range=[lower, upper],
        tickformat=".0%",
    )
    return loss_figure, f1_figure, best_epoch, best_value


def _csv_table_html(headers: list[str], rows: list[list[str]]) -> str:
    header_html = "".join(f"<th>{escape(str(cell))}</th>" for cell in headers)
    body_html = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"""
    <div class="table-scroll">
      <table class="data-table csv-table">
        <thead><tr>{header_html}</tr></thead>
        <tbody>{body_html}</tbody>
      </table>
    </div>
    """


def _render_image_artifact(relative_path: str, caption: str) -> None:
    path = _artifact_path(relative_path)
    if not path.is_file():
        _render_html(
            f'<div class="artifact-placeholder">Gambar tidak ditemukan: {escape(relative_path)}</div>',
        )
        return
    st.image(str(path), caption=caption, width="stretch")


def _render_eval_artifacts(model_name: str, split: str) -> None:
    meta = MODEL_META[model_name]
    with st.expander("File evaluasi (PNG & CSV)", expanded=False):
        curve_tab, matrix_tab, report_tab = st.tabs(
            ["Learning curves (PNG)", "Confusion matrix (PNG)", "Classification report (CSV)"]
        )
        with curve_tab:
            _render_image_artifact(
                f"models/{model_name}/learning_curves.png",
                f"Learning curves {meta['name']}.",
            )
        with matrix_tab:
            _render_image_artifact(
                f"models/{model_name}/confusion_matrix_{split}.png",
                f"Confusion matrix {meta['name']} · {SPLIT_LABELS[split]}.",
            )
        with report_tab:
            csv_path = f"models/{model_name}/classification_report_{split}.csv"
            try:
                headers, rows = _read_csv_rows(csv_path)
            except ArtifactError as exc:
                st.error(str(exc))
            else:
                _render_html(_csv_table_html(headers, rows))


def _render_eval_details(bundle: Mapping[str, Any], model_name: str, split: str) -> None:
    meta = MODEL_META[model_name]
    metrics_payload = bundle["metrics"].get(model_name, {}).get(split, {})
    report_payload = bundle["reports"].get(model_name, {}).get(split, {})
    history_payload = bundle["histories"].get(model_name, [])

    report_col, matrix_col = st.columns([1.05, 0.95], gap="large")
    with report_col:
        with st.container(key="eval_report_card"):
            _render_html(
                _classification_report_html(report_payload, model_name, split),
            )
    with matrix_col:
        with st.container(key="eval_confusion_card"):
            _render_html(
                f"""
                <div class="panel-head compact">
                  <div>
                    <span class="section-kicker">Confusion matrix</span>
                    <h3>{meta['name']} · {SPLIT_LABELS[split]}</h3>
                  </div>
                </div>
                """,
            )
            try:
                matrix_figure = _confusion_matrix_figure(metrics_payload, model_name, split)
            except ArtifactError as exc:
                st.error(str(exc))
            else:
                st.plotly_chart(
                    matrix_figure,
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                    key="eval_confusion_chart",
                )

    try:
        loss_figure, f1_figure, best_epoch, best_value = _history_figures(model_name, history_payload)
    except ArtifactError as exc:
        st.error(str(exc))
        return
    with st.container(key="eval_curves_card"):
        _render_html(
            f"""
            <div class="panel-head compact">
              <div>
                <span class="section-kicker">Learning curves</span>
                <h3>Kurva training {meta['name']}</h3>
              </div>
            </div>
            """,
        )
        loss_col, f1_col = st.columns(2, gap="large")
        with loss_col:
            _render_html('<div class="chart-title">Loss per epoch</div>')
            st.plotly_chart(
                loss_figure,
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
                key="eval_loss_chart",
            )
        with f1_col:
            _render_html(
                '<div class="chart-title">Validation Macro-F1 per epoch</div>',
            )
            st.plotly_chart(
                f1_figure,
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
                key="eval_f1_chart",
            )
        _render_html(
            f'<div class="panel-note">Garis putus-putus menandai epoch terbaik: '
            f"epoch {best_epoch} dengan Macro-F1 validation {_pct(best_value, 2)}.</div>",
        )


def _render_evaluation_page() -> None:
    _render_page_intro("", "Evaluasi model")
    try:
        bundle = _load_evaluation_bundle()
    except ArtifactError as exc:
        st.error(f"Data evaluasi belum lengkap. {exc}")
        return
    metrics = bundle["metrics"]
    _render_html(_eval_insights_html(metrics))
    _render_eval_comparison(metrics)
    _render_html(_section_head_html("", "Detail per model"))
    with st.container(key="eval_controls"):
        model_col, split_col = st.columns([1.45, 1.0], gap="large")
        with model_col:
            selected_model = st.radio(
                "Model",
                options=list(SELECTOR_ORDER),
                format_func=_model_name,
                horizontal=True,
                key="eval_model",
            )
        with split_col:
            selected_split = st.radio(
                "Split evaluasi",
                options=list(SPLITS),
                index=1,
                format_func=lambda item: SPLIT_LABELS[item],
                horizontal=True,
                key="eval_split",
            )
    _render_eval_details(bundle, str(selected_model), str(selected_split))
    _render_eval_artifacts(str(selected_model), str(selected_split))


def main() -> None:
    st.set_page_config(
        page_title="Spotify Pulse · Analisis Sentimen",
        page_icon="🎧",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _render_html(_CSS)
    _init_session_state()
    registry = _get_registry()
    page = _render_sidebar(registry)
    if page == PAGE_OVERVIEW:
        _render_overview_page(registry)
    elif page == PAGE_PREDICT:
        _render_single_prediction_page(registry)
    elif page == PAGE_BATCH:
        _render_batch_prediction_page(registry)
    elif page == PAGE_EVAL:
        _render_evaluation_page()


if __name__ == "__main__":
    main()
