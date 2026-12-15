"""Run Ina in the console, or use --background for the Windows tray."""

from assistant_app import main


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        import sys
        from pathlib import Path
        from desktop_runtime import log_exception, setup_logging
        logger = setup_logging(Path(__file__).resolve().parent, background="--background" in sys.argv)
        log_exception(logger, "Ina startup failed", error)
        raise SystemExit(1)
