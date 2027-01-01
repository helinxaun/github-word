# -*- coding: utf-8 -*-
"""用 matplotlib mathtext（Computer Modern 字体）渲染报告中的公式为透明 PNG。"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CODE_DIR = Path(__file__).resolve().parent
ASSET_DIR = CODE_DIR / "assets"
ASSET_DIR.mkdir(exist_ok=True)

FORMULAS = {
    "formula_softmax.png": r"$p_k=\dfrac{\exp(z_k)}{\sum_{j=1}^{K}\exp(z_j)}$",
    "formula_ce.png": r"$\mathcal{L}_{\mathrm{CE}}=-\dfrac{1}{N}\sum\limits_{i=1}^{N}\;\sum\limits_{k=1}^{K} "
                      r"y_{ik}^{\mathrm{LS}}\,\log\,p_{ik}$",
    "formula_acc.png": r"$\mathrm{Acc}=\dfrac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left(\hat{y}_i=y_i\right)$",
    "formula_prf.png": r"$P_k=\dfrac{TP_k}{TP_k+FP_k},\quad R_k=\dfrac{TP_k}{TP_k+FN_k},\quad "
                       r"F1_k=\dfrac{2P_kR_k}{P_k+R_k}$",
    "formula_rf.png": r"$H_{\mathrm{out}}=\left\lfloor\dfrac{H_{\mathrm{in}}+2p-k}{s}\right\rfloor+1,"
                      r"\qquad r_{\mathrm{out}}=r_{\mathrm{in}}+(k-1)\,j_{\mathrm{in}},\quad j_{\mathrm{out}}=j_{\mathrm{in}}\cdot s$",
    "formula_cosine.png": r"$\eta_t=\eta_{\min}+\dfrac{1}{2}\left(\eta_{\max}-\eta_{\min}\right)"
                          r"\left(1+\cos\dfrac{\pi t}{T}\right)$",
    "formula_adamw.png": r"$\theta_t=\theta_{t-1}-\eta\left(\dfrac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}"
                         r"+\lambda\,\theta_{t-1}\right)$",
}

matplotlib.rcParams["mathtext.fontset"] = "cm"

for fname, tex in FORMULAS.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=20, color="#111111")
    fig.savefig(str(ASSET_DIR / fname), dpi=300, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)
    print("saved", fname)
