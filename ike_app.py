"""Entry point for the standalone Windows and Linux desktop builds."""
from multiprocessing import freeze_support
import sys


if __name__ == "__main__":
    freeze_support()
    from ancestor.desktop import main
    if sys.argv[1:] == ["--smoke-test"]:
        from ancestor.father_son import FatherSonRuntime
        from ancestor.native_engine import load_ike_model
        from ancestor.training import resolve_device
        from ancestor.model_store import cache_path
        import tkinter

        if resolve_device("cpu").type != "cpu":
            raise RuntimeError("CPU runtime missing")
        root = tkinter.Tk()
        root.update()
        root.destroy()
    else:
        main()
