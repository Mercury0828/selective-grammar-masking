"""Build paper_cl/figs/fig_p1.tex (standalone pgfplots, CL text width ~135 mm) and compile it.

Data: runs/J-0325 (configs F*, S*, R*) and runs/J-0326 (registered repair arms R*), both compute-os. Accuracy with Wilson 95% intervals (n = 150 each).
Panel (a): accuracy against mean measured charged budget for the free-prefix (F_k) and silent-filler (Phi_k, formerly S_k) arms;
           F and S points at the same k are drawn with an explicit horizontal display offset of -/+ DX budget units.
Panel (b): the registered matched-position contrast at k in {0, 32, 128}: S_k, R_k (original) and R_k (repaired),
           categorical x with a fixed display offset between the three arms.
"""
import json, os, re, subprocess, sys

import glob, math


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def load(job):
    """configs of a compute-os run (runs/<job>/<shard>/out/*.json): accuracy, Wilson 95% interval, mean measured budget."""
    out = {}
    for f in sorted(glob.glob(f"runs/{job}/*/out/*.json")):
        for name, v in json.load(open(f))["configs"].items():
            n = len(v["examples"])
            k = round(v["accuracy"] * n)
            out[name] = {"acc": v["accuracy"], "acc_ci": wilson(k, n), "mean_b": v["mean_b"]}
    return out


A = load("J-0325")      # budget family, 150 training problems (compute-os)
REP = load("J-0326")    # registered repair arms R*, repaired expression set (compute-os)
DX = 3.0      # display offset (budget units) between F_k and S_k in panel (a)
DK = 0.24     # display offset (category units) between arms in panel (b)


def arm(prefix):
    out = []
    for name, r in A.items():
        m = re.fullmatch(prefix + r"(\d+)", name)
        if m:
            out.append((int(m.group(1)), r))
    return sorted(out, key=lambda t: t[0])


def coord(x, r):
    a, lo, hi = r["acc"], r["acc_ci"][0], r["acc_ci"][1]
    return f"({x:.2f},{a:.4f}) -= (0,{a - lo:.4f}) += (0,{hi - a:.4f})"


F, S = arm("F"), arm("S")
assert {k for k, _ in S} <= {k for k, _ in F}, "every S_k needs a matching F_k"
fa = " ".join(coord(r["mean_b"] - DX, r) for _, r in F)
sa = " ".join(coord(r["mean_b"] + DX, r) for _, r in S)
KS = [0, 32, 128]
sb = " ".join(coord(i + 1 - DK, A[f"S{k}"]) for i, k in enumerate(KS))
rb = " ".join(coord(i + 1, A[f"R{k}"]) for i, k in enumerate(KS))
qb = " ".join(coord(i + 1 + DK, REP[f"R{k}"]) for i, k in enumerate(KS))
ticks = ",".join(
    rf"{{$k{{=}}{k}$\\[-1pt]\footnotesize {A[f'S{k}']['mean_b']:.0f} / {REP[f'R{k}']['mean_b']:.0f}}}"
    for k in KS)
f160, s128 = A["F160"], A["S128"]

tex = r"""\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.17}
\begin{document}
\begin{tikzpicture}
\pgfplotsset{
  every axis/.append style={
    height=54mm, ymin=-0.035, ymax=0.40,
    ytick={0,0.1,0.2,0.3,0.4}, yticklabel style={/pgf/number format/.cd,fixed,precision=1,fixed zerofill},
    tick label style={font=\footnotesize}, label style={font=\footnotesize}, title style={font=\footnotesize},
    axis line style={line width=0.4pt},
    major tick style={line width=0.4pt, black},
    legend style={font=\scriptsize, draw=gray!60, line width=0.3pt, fill=white, inner sep=1.5pt,
                  nodes={inner sep=1pt}},
    legend cell align=left},
  ebar/.style={error bars/.cd, y dir=both, y explicit, error mark options={rotate=90, mark size=1.6pt, line width=0.4pt},
               error bar style={line width=0.45pt, black!85}}}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=14mm, y descriptions at=edge left}]
\nextgroupplot[width=74mm, xmin=-8, xmax=172, xtick={0,32,64,96,128,160},
  xlabel={mean measured budget $\bar b$}, ylabel={GSM8K accuracy},
  title={(a) free prefix vs.\ silent filler},
  legend style={at={(0.03,0.97)}, anchor=north west}]
\addplot[black, solid, mark=*, mark options={fill=black, solid}, mark size=1.5pt, line width=0.6pt, ebar]
  coordinates {%FA%};
\addlegendentry{free prefix ($F_k$)}
\addplot[only marks, black, mark=square, mark options={fill=white}, mark size=2.0pt, line width=0.5pt, ebar]
  coordinates {%SA%};
\addlegendentry{silent filler ($\Phi_k$)}
\node[font=\footnotesize, anchor=east] at (axis cs:%F160X%,%F160Y%) {$F_{160}$};
\node[font=\footnotesize, anchor=west] at (axis cs:%S128X%,%S128Y%) {$\Phi_{128}$};
\node[font=\scriptsize, anchor=north west, align=left] at (axis cs:-4,0.30) {$F_k$ and $\Phi_k$ drawn %DX% units\\ left and right of their $\bar b$};
\nextgroupplot[width=58mm, xmin=0.45, xmax=3.55, xtick={1,2,3}, xticklabels={%TICKS%},
  xticklabel style={align=center}, title={(b) matched masked positions $k$},
  xlabel={$\bar b$: $\Phi_k$ / repaired $R_k$},
  legend style={at={(0.03,0.97)}, anchor=north west}]
\addplot[only marks, black, mark=square, mark options={fill=white}, mark size=2.0pt, line width=0.5pt, ebar]
  coordinates {%SB%};
\addlegendentry{silent filler ($\Phi_k$)}
\addplot[only marks, black, mark=triangle, mark options={fill=white}, mark size=2.4pt, line width=0.5pt, ebar]
  coordinates {%RB%};
\addlegendentry{residual choice ($R_k$), original}
\addplot[only marks, black, mark=triangle*, mark options={fill=black}, mark size=2.4pt, line width=0.5pt, ebar]
  coordinates {%QB%};
\addlegendentry{residual choice ($R_k$), repaired}
\end{groupplot}
\end{tikzpicture}
\end{document}
"""
rep = {"%FA%": fa, "%SA%": sa, "%SB%": sb, "%RB%": rb, "%QB%": qb, "%TICKS%": ticks,
       "%F160X%": f"{f160['mean_b'] - DX - 4:.2f}", "%F160Y%": f"{f160['acc'] + 0.02:.4f}",
       "%S128X%": f"{s128['mean_b'] + DX + 4:.2f}", "%S128Y%": f"{s128['acc']:.4f}", "%DX%": f"{DX:.0f}"}
for k, v in rep.items():
    tex = tex.replace(k, v)
os.makedirs("paper_cl/figs", exist_ok=True)
open("paper_cl/figs/fig_p1.tex", "w", encoding="utf-8").write(tex)
pdflatex = sys.argv[1] if len(sys.argv) > 1 else "pdflatex"
if os.path.exists("paper_cl/figs/fig_p1.pdf"):
    os.remove("paper_cl/figs/fig_p1.pdf")
res = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "fig_p1.tex"], cwd="paper_cl/figs",
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print("pdflatex rc", res.returncode)
if res.returncode:
    print(res.stdout[-3000:])
    sys.exit("pdflatex failed on paper_cl/figs/fig_p1.tex")
if not os.path.exists("paper_cl/figs/fig_p1.pdf") or os.path.getsize("paper_cl/figs/fig_p1.pdf") == 0:
    sys.exit("pdflatex wrote no paper_cl/figs/fig_p1.pdf")
print("F", [k for k, _ in F], "S", [k for k, _ in S], "panel b k", KS)
