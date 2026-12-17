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
        from ancestor.live_controller import LiveController
        import tkinter

        controller = LiveController.startup()
        if len(controller.documents) != 11 or not controller.search("quote WORK-001"):
            raise RuntimeError("Missing controller library")
        replies, metrics = controller.review("Quote WORK-001", lambda _: ("fabricated", {"tokens_generated": 1}))
        excerpt = "".join(replies)
        if "WORK-001:EXTRACT-" not in excerpt or "fabricated" in excerpt or metrics["attempts"] != 2:
            raise RuntimeError("Controller failed source review")
        replies, metrics = controller.review("A -> B; B; therefore A", None)
        if "does not follow" not in "".join(replies):
            raise RuntimeError("Controller failed reverse implication")

        if resolve_device("cpu").type != "cpu":
            raise RuntimeError("CPU runtime missing")
        root = tkinter.Tk()
        root.update()
        root.destroy()
    else:
        main()
