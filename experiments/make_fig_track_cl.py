"""Build paper_cl/figs/fig_track.tex (standalone pgfplots, CL text width ~135 mm) and compile it.

Data: runs/J-1382/out/analysis_tpcA_jobK4.json (registered K4 statistics on the J-1368 run; A12-alt1).
Accuracy by number of swaps m and policy, with Wilson 95% intervals (n = 50, 50, 210, 210), and the rate of
always giving the most frequent answer at each m (majority_rate of the same analysis).
Points of different policies at the same m are drawn with a small horizontal display offset so that all stay visible.
"""
import json, math, os, subprocess

R = json.load(open("runs/J-1382/out/analysis_tpcA_jobK4.json", encoding="utf8"))["result"]["by_m"]
MS = [4, 8, 16, 32]
X = {m: i + 1 for i, m in enumerate(MS)}
ARMS = [  # key, legend, style, display offset (category units)
    ("slots", "charged slots", "black, solid, mark=*, mark options={fill=black, solid}", -0.12),
    ("free", "free reasoning", "black, densely dashed, mark=triangle*, mark options={fill=white, solid}", -0.06),
    ("filler", "silent filler", "black, solid, mark=square, mark options={fill=white, solid}", 0.0),
    ("fixed", "fixed label", "gray, solid, mark=diamond, mark options={fill=white, solid}", 0.06),
    ("answer", "answer at once", "gray, densely dotted, mark=o, mark options={fill=white, solid}", 0.12),
]


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def coord(m, key, dx):
    n = R[str(m)]["n"]
    a = R[str(m)][key]["accuracy"]
    k = round(a * n)
    assert abs(k / n - a) < 1e-9, (m, key, a, n)
    lo, hi = wilson(k, n)
    return f"({X[m] + dx:.2f},{a:.4f}) -= (0,{a - lo:.4f}) += (0,{hi - a:.4f})"


plots = []
for key, leg, style, dx in ARMS:
    pts = " ".join(coord(m, key, dx) for m in MS)
    plots.append(rf"""\addplot[{style}, mark size=1.7pt, line width=0.6pt, ebar]
  coordinates {{{pts}}};
\addlegendentry{{{leg}}}""")
maj = []
for i, m in enumerate(MS):
    r = R[str(m)]["majority_rate"]
    opt = "" if i == 0 else ", forget plot"
    maj.append(rf"""\addplot[gray!80, dashdotted, line width=0.6pt{opt}] coordinates {{({X[m] - 0.22:.2f},{r:.4f}) ({X[m] + 0.22:.2f},{r:.4f})}};""")
maj.append(r"\addlegendentry{most frequent answer}")
ticks = ",".join(rf"{{{m}\\[-1pt]\footnotesize $n{{=}}{R[str(m)]['n']}$}}" for m in MS)

tex = r"""\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\begin{document}
\begin{tikzpicture}
\begin{axis}[width=118mm, height=58mm, xmin=0.6, xmax=4.4, ymin=-0.03, ymax=1.05,
  xtick={1,2,3,4}, xticklabels={""" + ticks + r"""}, xticklabel style={align=center},
  ytick={0,0.2,0.4,0.6,0.8,1}, yticklabel style={/pgf/number format/.cd,fixed,precision=1,fixed zerofill},
  xlabel={number of swaps $m$}, ylabel={accuracy},
  tick label style={font=\footnotesize}, label style={font=\footnotesize},
  axis line style={line width=0.4pt}, major tick style={line width=0.4pt, black},
  legend style={font=\scriptsize, draw=gray!60, line width=0.3pt, fill=white, inner sep=1.5pt,
                nodes={inner sep=1pt}, at={(0.99,0.99)}, anchor=north east},
  legend cell align=left,
  ebar/.style={error bars/.cd, y dir=both, y explicit, error mark options={rotate=90, mark size=1.4pt, line width=0.4pt},
               error bar style={line width=0.45pt}}]
\addplot[gray!70, densely dashed, line width=0.4pt, forget plot] coordinates {(0.6,0.2) (4.4,0.2)};
\node[font=\scriptsize, gray, anchor=south west] at (axis cs:0.62,0.2) {one in five};
""" + "\n".join(plots) + "\n" + "\n".join(maj) + r"""
\end{axis}
\end{tikzpicture}
\end{document}
"""
os.makedirs("paper_cl/figs", exist_ok=True)
open("paper_cl/figs/fig_track.tex", "w", encoding="utf8").write(tex)
if os.path.exists("paper_cl/figs/fig_track.pdf"):
    os.remove("paper_cl/figs/fig_track.pdf")
subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_track.tex"], cwd="paper_cl/figs",
               check=True, stdout=subprocess.DEVNULL)
if not os.path.exists("paper_cl/figs/fig_track.pdf") or os.path.getsize("paper_cl/figs/fig_track.pdf") == 0:
    raise SystemExit("pdflatex wrote no paper_cl/figs/fig_track.pdf")
print("wrote paper_cl/figs/fig_track.pdf")
