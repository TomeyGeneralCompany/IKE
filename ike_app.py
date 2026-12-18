"""Entry point for the standalone Windows and Linux desktop builds."""
from multiprocessing import freeze_support
import sys


if __name__ == "__main__":
    freeze_support()
    from ancestor.desktop import main
    if sys.argv[1:] == ["--research-test"]:
        from ancestor.research import run, COMMAND
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder:
            for cmd in ("/pdf https://example.com/", "/archive documentation", "/research Photosynthesis"):
                text, mode, rows = run(COMMAND.fullmatch(cmd), lambda: False, Path(folder))
                print(mode, text, [r.title[:120] for r in rows], flush=True)
                if mode not in ("PDF saved", "Archived evidence", "Web evidence"):
                    raise RuntimeError("Research test failed")
    elif sys.argv[1:] == ["--smoke-test"]:
        from ancestor.father_son import FatherSonRuntime
        from ancestor.native_engine import load_ike_model
        from ancestor.training import resolve_device
        from ancestor.model_store import cache_path
        from ancestor.live_controller import LiveController
        import tkinter

        from ancestor.study_index import PACK, search
        for author,term in [("W. J. Torrance Kirby","law"),("Third Millennium Ministries","redemption")]:
            if not search(author,term,[term],paths=[PACK]):
                raise RuntimeError("Missing public library source "+author)
        controller = LiveController.startup()
        for prompt,source in [("Quote Mises on economic calculation","Ludwig von Mises"),
                              ("Quote Friedman on inflation","Milton Friedman"),
                              ("Quote Knox to Goodman in 1569","20 May 1569"),
                              ("Quote Calvin on Sermons on Deuteronomy","Sermons on Deuteronomy")]:
            text,info=controller.review("/offline "+prompt,None)
            answer="".join(text)
            if source not in answer or "[ED-" not in answer or info["web_lookup"]:
                raise RuntimeError("Missing expanded offline source "+source)
        text, info = controller.review("/offline Quote Thirdmill on redemption", None)
        if "Third Millennium Ministries" not in "".join(text) or info["web_lookup"]:
            raise RuntimeError("Bundled Thirdmill search failed")
        text, info = controller.review("/offline Quote John 3:16", None)
        if "[ED-ARCHIVE:John 3:16]" not in "".join(text) or info["web_lookup"]:
            raise RuntimeError("Bundled 1611 text unavailable")
        replies, metrics = controller.review("/prove C -> M; M -> P; not P; therefore not C", None)
        if "conclusion follows" not in "".join(replies) or metrics["review"] != "Supported by premises":
            raise RuntimeError("Bundled Z3 verification failed")
        if len(controller.documents) < 11 or not controller.search("quote WORK-001"):
            raise RuntimeError("Missing controller library")
        replies, metrics = controller.review("Quote WORK-001", lambda _: ("fabricated", {"tokens_generated": 1}))
        excerpt = "".join(replies)
        if "WORK-001:EXTRACT-" not in excerpt or "fabricated" in excerpt or metrics["attempts"] != 2:
            raise RuntimeError("Controller failed source review")
        replies, metrics = controller.review("A -> B; B; therefore A", None)
        if "does not follow" not in "".join(replies):
            raise RuntimeError("Controller failed reverse implication")

        replies, metrics = controller.review("Source: All humans are mortal. Ada is a human. Claim: Ada is mortal.", None)
        if "[P2]" not in "".join(replies) or metrics["review"] != "Supported by premises":
            raise RuntimeError("Missing proof")
        replies, metrics = controller.review("What does the Lord's Prayer say about petitions?", lambda _: ("[1] Fabricated.", {"tokens_generated": 1}))
        if "WORK-" not in "".join(replies) or metrics["review"] != "Source context":
            raise RuntimeError("Unverified local claim")
        answers, metrics = controller.review("Does God's love mean he tolerates sin?", None)
        answer = "".join(answers)
        if "Christ" not in answer or "WORK-002" not in answer:
            raise RuntimeError("Missing doctrinal sources")
        answers, metrics = controller.review("What is justification by faith?", None)
        if "faith alone" not in "".join(answers):
            raise RuntimeError("Justification source check failed")
        if resolve_device("cpu").type != "cpu":
            raise RuntimeError("CPU runtime missing")
        root = tkinter.Tk()
        root.update()
        root.destroy()
    else:
        main()
