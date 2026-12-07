"""Converte o relatório em Markdown para LaTeX (A4, 10 pt, margens de 1,8 cm) para gerar o PDF.
Converts the Markdown report to LaTeX (A4, 10 pt, 1.8 cm margins) to build the PDF.

Cobre só o Markdown usado no relatório: títulos, parágrafos, negrito, código, listas e tabelas.
Arquivos terminados em _pt.md usam hifenização em português; os demais, em inglês.
Requer xelatex (TeX Live ou TinyTeX); não é necessário para rodar a análise.

Uso / usage (na pasta relatorio/):
    python3 md2tex.py relatorio.md relatorio.tex && xelatex relatorio.tex
    python3 md2tex.py relatorio_pt.md relatorio_pt.tex && xelatex relatorio_pt.tex
"""
import re, sys
src = open(sys.argv[1]).read().splitlines()
BABEL = r'\usepackage[brazilian]{babel}' if sys.argv[1].endswith('_pt.md') else ''
def inline(t):
    t = t.replace('\\', '\\textbackslash{}')
    for a, b in [('&', '\\&'), ('%', '\\%'), ('#', '\\#'), ('_', '\\_'), ('$', '\\$'), ('~', '\\~{}'), ('^', '\\^{}')]:
        t = t.replace(a, b)
    t = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', t)
    t = re.sub(r'`(.+?)`', r'\\texttt{\1}', t)
    t = t.replace(' ↑', '~↑').replace(' ↓', '~↓')
    t = t.replace('↑', '$\\uparrow$').replace('↓', '$\\downarrow$').replace('≈', '$\\approx$').replace('×', '$\\times$').replace('−', '$-$')
    t = re.sub(r'"(.+?)"', r"``\1''", t)
    return t
out = [r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=1.8cm]{geometry}\usepackage{fontspec}''' + BABEL + r'''
\usepackage{tabularx,booktabs}\newcolumntype{Y}{>{\raggedright\arraybackslash}X}\setlength{\emergencystretch}{2em}
\makeatletter\renewcommand\section{\@startsection{section}{1}{0pt}{6pt}{2pt}{\normalsize\bfseries}}\makeatother
\setlength{\parskip}{2pt}\setlength{\parindent}{0pt}\pagestyle{plain}
\begin{document}''']
i = 0
while i < len(src):
    l = src[i]
    if l.startswith('# '):
        out.append(r'{\large\textbf{' + inline(l[2:]) + r'}}\par')
    elif l.startswith('## '):
        out.append(r'\section*{' + inline(l[3:]) + '}')
    elif l.startswith('|'):
        rows = []
        while i < len(src) and src[i].startswith('|'):
            if not re.match(r'^\|[-| ]+\|$', src[i]):
                rows.append([c.strip() for c in src[i].strip('|').split('|')])
            i += 1
        n = len(rows[0])
        spec = 'l' + 'Y' * (n - 1) if n > 2 else 'YY'
        out.append(r'\par{\small\begin{tabularx}{\linewidth}{' + spec + r'}\toprule')
        out.append(' & '.join(r'\textbf{' + inline(c) + '}' for c in rows[0]) + r'\\\midrule')
        for r in rows[1:]:
            out.append(' & '.join(inline(c) for c in r) + r'\\')
        out.append(r'\bottomrule\end{tabularx}}\par')
        continue
    elif l.startswith('- '):
        out.append(r'\begin{itemize}\setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}\setlength{\topsep}{2pt}')
        while i < len(src) and src[i].startswith('- '):
            out.append(r'\item ' + inline(src[i][2:])); i += 1
        out.append(r'\end{itemize}')
        continue
    elif l.strip() == '':
        out.append('')
    else:
        out.append(inline(l))
    i += 1
out.append(r'\end{document}')
open(sys.argv[2], 'w').write('\n'.join(out))
