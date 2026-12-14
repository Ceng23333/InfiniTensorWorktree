"""CPU ground truth with BOS-prefixed input (vLLM chat convention)."""
exec(open('/fx/m3_cpuref.py').read().replace(
    "IDS = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,\n"
    "       47, 130073, 130072, 130071]",
    "IDS = [0, 130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581,\n"
    "       111381, 47, 130073, 130072, 130071]"))
