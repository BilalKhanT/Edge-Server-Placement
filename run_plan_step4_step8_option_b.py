#!/usr/bin/env python3
"""Run plan steps 4-8 with Option B."""

from src.data_fixes.fix_cbd_users_kde import run as run_step4_5
from src.data_fixes.fix_metro_users_abs import run as run_step6_7
from src.data_fixes.step8_option_b_mclp import run as run_step8b


def main() -> None:
    print("Step 4-5: CBD KDE from pedestrian sensors")
    run_step4_5()
    print("\nStep 6-7: Metro from ABS SA1 + validation")
    run_step6_7()
    print("\nStep 8 Option B: MCLP synthetic suburban servers")
    run_step8b()
    print("\nCompleted Steps 4-8 (Option B).")


if __name__ == "__main__":
    main()
