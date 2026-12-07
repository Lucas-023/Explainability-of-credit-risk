"""Roda a análise completa (Partes 1 a 6) na ordem certa, com um log por parte.

A ordem importa: as Partes 3 a 6 reutilizam a escolha de casos da Parte 2, e a Parte 5 lê os
resultados das Partes 1, 3 e 4. Cada parte roda num processo próprio, com o mesmo Python deste
script; a saída vai para resultados/parteN_saida_terminal.txt. Para no primeiro erro.

Uso (na raiz do pacote; ~32 min num notebook Ryzen 7 5700U):
    uv run --frozen python solucao/rodar_tudo.py
    uv run --frozen python solucao/rodar_tudo.py --partes 2 6    # só algumas partes (segundos)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "resultados"
PARTES = {
    1: ("parte1_metodo.py", "método e escala", "~30 s"),
    2: ("parte2_casos.py", "três casos", "~5 s"),
    3: ("parte3_fidelidade.py", "fidelidade", "~5 min"),
    4: ("parte4_estabilidade.py", "estabilidade", "~17 min"),
    5: ("parte5_tempo.py", "tempo de execução", "~9 min"),
    6: ("parte6_critica.py", "crítica", "segundos"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--partes", type=int, nargs="+", choices=sorted(PARTES), default=sorted(PARTES),
                    help="partes a rodar (padrão: todas, de 1 a 6)")
    args = ap.parse_args()
    partes = sorted(set(args.partes))
    RESULTADOS.mkdir(exist_ok=True)

    inicio = time.perf_counter()
    for n in partes:
        script, nome, estimativa = PARTES[n]
        log = RESULTADOS / f"parte{n}_saida_terminal.txt"
        print(f"[{time.strftime('%H:%M:%S')}] Parte {n} ({nome}, {estimativa}) -> {log.relative_to(RAIZ)}",
              flush=True)
        t = time.perf_counter()
        with log.open("w") as saida:
            r = subprocess.run([sys.executable, str(RAIZ / "solucao" / script)], cwd=RAIZ,
                               stdout=saida, stderr=subprocess.STDOUT)
        print(f"           terminou em {time.perf_counter() - t:.0f} s", flush=True)
        if r.returncode != 0:
            sys.exit(f"Parte {n} falhou (código {r.returncode}). Veja o fim de {log.relative_to(RAIZ)}.")
    print(f"\nPartes {partes} concluídas em {(time.perf_counter() - inicio) / 60:.1f} min. "
          f"Resultados em resultados/; relatório em relatorio/relatorio.pdf.")


if __name__ == "__main__":
    main()
