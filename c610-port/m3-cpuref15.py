"""CPU ground truth for the 15-token SELF-THINK prompt (no fed think tokens)."""
exec(open('/fx/m3_cpuref.py').read().replace(
    "IDS = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,\n"
    "       47, 130073, 130072, 130071, 8]",
    "IDS = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381,\n"
    "       47, 130073, 130072, 130071]"))
