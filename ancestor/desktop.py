"""Local IKE desktop console. Torch is loaded only after a model is selected."""
import argparse
import time
import traceback
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText


def installed_model():
    from .model_store import cache_path
    target = cache_path()
    for path in (target, target.parent.parent / target.name):
        if path.is_file():
            return path
    return None


def load_runtime(filename, int8, report=lambda text: None):
    path = Path(filename).expanduser()
    if not path.is_file() or path.suffix.lower() != ".ike":
        raise ValueError("Choose a local .ike model file.")
    report("Starting the local engine…")
    from .father_son import FatherSonRuntime
    from .native_engine import load_ike_model, quantize_int8_cpu
    from .training import configure_cpu_threads, resolve_device

    configure_cpu_threads()
    device = resolve_device("cpu" if int8 else "auto")
    report("Checking and loading the model weights…")
    model, tokenizer, _ = load_ike_model(path, device=device)
    if int8:
        report("Preparing the weights for CPU INT8…")
        model = quantize_int8_cpu(model, inplace=True)
    report("Opening the source library and starting the controller…")
    return FatherSonRuntime.live(model, tokenizer), str(device)


def conversation_prompt(runtime, question, turns, mode):
    """Fit complete exchanges, reserving the selected response budget."""
    from .father_son import RESPONSE_SUFFIX
    spec = runtime.select_rail(question, mode)
    limit = runtime.max_seq_len - runtime._prefix_tokens

    def size(text):
        return len(runtime.tokenizer.encode(text + RESPONSE_SUFFIX, add_special_tokens=False))

    if size(question) >= limit:
        raise ValueError("Question exceeds the model context. Shorten it and try again.")
    prompt = question
    previous = ""
    for user, reply in reversed(turns):
        previous = f"User: {user}\nIKE: {reply}\n" + previous
        candidate = f"Conversation so far:\n{previous}\nCurrent question: {question}"
        if size(candidate) + spec.max_new_tokens > limit:
            break
        prompt = candidate
    return prompt, spec


def worker(jobs, results, stop, loader):
    """Only this thread owns the model, including its mutable KV cache."""
    runtime = None
    while True:
        kind, text, option = jobs.get()
        if kind == "quit":
            return
        try:
            if kind == "load":
                runtime = None
                def report(message):
                    results.put(("progress", message))
                if text is None or str(text).lower().endswith(".zip"):
                    from .model_store import cache_path, fetch, install
                    if text is None:
                        text = fetch(report, stop)
                    else:
                        report("Verifying local model archive…")
                        text = install(Path(text), cache_path())
                if loader is load_runtime:
                    runtime, device = loader(str(text), option, report)
                else:
                    runtime, device = loader(str(text), option)
                results.put(("ready", f"{Path(text).name}   /   {device.upper()}" +
                             (" INT8" if option else "") +
                             ("   /   Controller active" if getattr(runtime, "controller", None) else "")))
                continue
            if kind == "import":
                count = runtime.controller.add_manuscript(Path(text))
                results.put(("imported", f"Added {count} paragraphs from {Path(text).name}"))
                continue
            question, turns, online = text
            if hasattr(runtime, "model"):
                runtime.model.response_profile = "editor"
            options = {}
            if getattr(runtime, "controller", None) is not None:
                runtime.controller.online = online
                options = dict(question=question, cancelled=stop.is_set, turns=turns)
            if turns:
                question, option = conversation_prompt(runtime, question, turns, option)
            stream, stats = runtime.stream(question, rail=option, **options)
            try:
                for chunk in stream:
                    if stop.is_set():
                        break
                    results.put(("chunk", chunk))
            finally:
                stream.close()
                del stream
            results.put(("done", None if stop.is_set() else stats))
        except Exception as exc:
            if kind == "load":
                try:
                    log = Path.home() / ".ike" / "startup.log"
                    log.parent.mkdir(parents=True, exist_ok=True)
                    log.write_text(traceback.format_exc(), encoding="utf-8")
                except OSError:
                    pass
            results.put(("error", str(exc) or type(exc).__name__))


BG, PANEL, INK = "#0c2024", "#142f34", "#eff8f5"
# Tomey General website palette. Use soft red for text on dark panels.
RED, RED_SOFT, TEAL, MUTED = "#d60d30", "#ffb3bf", "#08bfc1", "#adc8c7"


class Desktop:
    def __init__(self, root, loader=load_runtime):
        self.root = root
        self.jobs, self.results, self.stop = Queue(), Queue(), Event()
        self.started = None
        self.pending = None
        self.busy = self.loaded = False
        root.title("IKE  •  Tomey General Company")
        root.geometry("900x660")
        root.minsize(650, 480)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.option_add("*Font", "TkDefaultFont")

        def row():
            frame = tk.Frame(root, bg=BG)
            frame.pack(fill="x", padx=22, pady=6)
            return frame

        def label(parent, text, color=MUTED, size=10):
            return tk.Label(parent, bg=BG, fg=color, text=text,
                            font=("Helvetica", size), anchor="w")

        def button(parent, title, command, primary=False):
            return tk.Button(parent, text=title, command=command, relief="flat",
                             bg=TEAL if primary else PANEL, fg=BG if primary else INK,
                             activebackground=RED, activeforeground=INK,
                             disabledforeground="#29474a" if primary else MUTED, padx=12, pady=6,
                             highlightthickness=0, cursor="hand2")

        header = row()
        tk.Label(header, text="IKE", bg=RED, fg="white", padx=12,
                 font=("Helvetica", 21, "bold")).pack(side="left")
        label(header, "   /   LOCAL CONSOLE", TEAL).pack(side="left")
        menu=tk.Menu(root)
        session=tk.Menu(menu,tearoff=0)
        session.add_command(label="Save conversation…",command=self.save_session)
        session.add_command(label="Resume conversation…",command=self.resume_session)
        menu.add_cascade(label="Conversation",menu=session)
        root.config(menu=menu)
        self.clear = button(header, "Clear", self.reset)
        self.clear.pack(side="right")
        button(header, "Export text", self.export).pack(side="right", padx=6)

        self.import_doc = button(header, "Add book", self.choose_book)
        self.import_doc.pack(side="right", padx=6)
        self.import_doc.config(state="disabled")
        models = row()
        self.get_model = button(models, "Get IKE", lambda: self.load(installed_model()), True)
        self.get_model.pack(side="left", padx=(0, 6))
        self.open = button(models, "Open .ike / ZIP", self.choose)
        self.open.pack(side="left")
        self.int8 = tk.BooleanVar(value=False)
        self.quant = tk.Checkbutton(models, text="CPU INT8", variable=self.int8,
                                    bg=BG, fg=INK, selectcolor=PANEL,
                                    activebackground=BG, activeforeground=INK,
                                    highlightthickness=0)
        self.quant.pack(side="left", padx=8)
        self.model = label(models, "No model loaded")
        self.model.pack(side="left", fill="x", expand=True)

        self.log = ScrolledText(root, wrap="word", bg=PANEL, fg=INK, relief="flat",
                                padx=20, pady=14, font=("Helvetica", 12), spacing2=4,
                                height=1, width=1, state="disabled", highlightthickness=0)
        self.log.pack(fill="both", expand=True, padx=22, pady=8)
        for name, color in (("YOU", RED_SOFT), ("IKE", TEAL), ("note", MUTED)):
            self.log.tag_configure(name, foreground=color, font=("Helvetica", 10, "bold"),
                                   spacing1=10, spacing3=5)
        controls = row()
        self.online = tk.BooleanVar(value=True)
        self.web = tk.Checkbutton(controls, text="Automatic web research", variable=self.online,
                                  bg=BG, fg=INK, selectcolor=PANEL, activebackground=BG,
                                  activeforeground=TEAL, highlightthickness=0)
        self.web.pack(side="left")
        self.status = label(controls, "Choose a model to start", TEAL)
        self.status.pack(side="right")
        compose = row()
        self.send = button(compose, "Send", self.submit, True)
        self.send.pack(side="right", fill="y", padx=(10, 0))
        self.entry = tk.Text(compose, height=3, width=1, wrap="word", bg=PANEL,
                             fg=INK, insertbackground=TEAL, relief="flat", padx=12,
                             pady=10, font=("Helvetica", 12), undo=True)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self.submit)
        self.entry.bind("<Shift-Return>", self.newline)
        footer = row()
        self.chat = tk.BooleanVar(value=True)
        self.memory = tk.Checkbutton(footer, text="Include recent replies", variable=self.chat,
                                     bg=BG, fg=INK, selectcolor=PANEL, activebackground=BG,
                                     activeforeground=INK, highlightthickness=0)
        self.memory.pack(side="left")
        label(footer, "Enter to send   ·   Shift+Enter for a new line").pack(side="right")
        self.reset()
        self.idle()
        Thread(target=worker, args=(self.jobs, self.results, self.stop, loader),
               daemon=True).start()
        self.timer = root.after(30, self.poll)

    def add(self, text, tag=None):
        follow = self.log.yview()[1] >= .99
        self.log.configure(state="normal")
        self.log.insert("end", text, tag or ())
        self.log.configure(state="disabled")
        if follow:
            self.log.see("end")

    def reset(self):
        self.turns = []
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        if self.loaded:
            self.add(self.model.cget("text") + "\n", "note")
            if "Controller active" in self.model.cget("text"):
                self.add("Research sends search terms to public sites. Use /offline for a local answer.\n", "note")
        else:
            self.add("Open IKE\n", "IKE")
            self.add("Choose Open .ike / ZIP to use a local model or Get IKE to install the default model.\n")

    def choose_book(self):
        path = filedialog.askopenfilename(filetypes=[("Manuscripts", "*.docx *.txt *.md")])
        if path:
            self.start("import", path, None)

    def save_session(self):
        from . import session
        if self.busy or not self.turns:
            return
        path=filedialog.asksaveasfilename(defaultextension=".json",initialfile="IKE-conversation.json")
        if path:
            try:
                session.save(path,self.turns)
            except (OSError,ValueError) as exc:
                messagebox.showerror("Save failed",str(exc))

    def resume_session(self):
        from . import session
        if self.busy or not self.loaded:
            messagebox.showinfo("Resume","Wait until IKE is ready.")
            return
        path=filedialog.askopenfilename(filetypes=[("IKE conversation","*.json")])
        if not path:
            return
        try:
            turns=session.load(path)
        except (OSError,ValueError,RecursionError) as exc:
            messagebox.showerror("Resume failed",str(exc))
            return
        if self.turns and not messagebox.askyesno("Resume","Replace the current conversation?"):
            return
        self.reset()
        self.turns=turns
        self.chat.set(True)
        self.online.set(False)
        for question,answer in turns:
            self.add("YOU\n","YOU")
            self.add(question+"\n")
            self.add("IKE\n","IKE")
            self.add(answer+"\n")
        self.add("Conversation restored. Automatic web research is off until you enable it.\n","note")

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="IKE-session.txt")
        if path:
            try:
                Path(path).write_text(self.log.get("1.0", "end-1c"), encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Export failed", str(exc))

    def choose(self):
        path = filedialog.askopenfilename(title="Open local IKE weights",
                                          filetypes=[("IKE weights", "*.ike *.zip")])
        if path:
            if self.loaded and not messagebox.askokcancel(
                    "Switch model", "Unload this model and clear the transcript? Export first to keep a copy."):
                return
            self.reset()
            self.load(path)

    def load(self, path):
        self.loaded = False
        self.queued = False
        self.pending = path
        self.started = time.monotonic()
        self.turns = []
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.add("Opening your local model…\n" if path else "Preparing the model download…\n", "IKE")
        if path:
            self.add(str(path) + "\n", "note")
        self.add("Press Enter to queue a message. Editing it cancels the queue.\n")
        self.model.config(text=Path(path).name if path else "Preparing IKE…")
        self.start("load", path, self.int8.get())

    def start(self, kind, text, option):
        self.busy = True
        self.import_doc.config(state="disabled")
        self.stop.clear()
        for widget in (self.get_model, self.open, self.quant, self.clear, self.memory, self.web):
            widget.configure(state="disabled")
        if kind == "load":
            self.status.config(text="Loading model…")
            if text is None:
                self.send.config(text="Cancel", state="normal", command=self.cancel)
            else:
                self.send.config(text="Loading…", state="disabled")
        else:
            self.status.config(text="Generating…")
            self.send.config(text="Stop", command=self.cancel, bg=RED, fg="white")
        self.jobs.put((kind, text, option))

    def cancel(self):
        self.stop.set()
        self.send.config(state="disabled")
        self.status.config(text="Stopping…")

    def idle(self):
        self.busy = False
        self.import_doc.config(state="normal" if self.loaded else "disabled")
        for widget in (self.open, self.quant, self.clear, self.memory, self.web):
            widget.configure(state="normal")
        self.get_model.config(state="disabled" if self.loaded else "normal")
        self.send.config(text="Send", command=self.submit, bg=TEAL, fg=BG,
                         state="normal" if self.loaded else "disabled")
        if not self.loaded and self.pending:
            self.send.config(text="Retry", state="normal", command=lambda: self.load(self.pending))

    def newline(self, event):
        self.entry.insert("insert", "\n")
        return "break"

    def submit(self, event=None):
        prompt = self.entry.get("1.0", "end-1c").strip()
        if self.started is not None and prompt:
            self.queued = prompt
            self.status.config(text="Message queued")
            return "break"
        if self.loaded and not self.busy and prompt:
            self.entry.delete("1.0", "end")
            self.add("YOU\n", "YOU")
            self.add(prompt + "\n")
            self.add("IKE" + "\n", "IKE")
            self.log.see("end")
            self.question, self.answer = prompt, ""
            turns = tuple(self.turns) if self.chat.get() else ()
            self.start("ask", (prompt, turns, self.online.get()), None)
        return "break"

    def poll(self):
        if self.started is not None:
            elapsed = int(time.monotonic() - self.started)
            label = "Queued" if self.queued else "Loading"
            self.status.config(text=f"{label} · {elapsed}s")
        while True:
            try:
                kind, value = self.results.get_nowait()
            except Empty:
                break
            if kind == "progress":
                self.add(value + "\n", "note")
                continue
            if kind == "chunk":
                self.answer += value
                self.add(value)
                continue
            send_pending = kind == "ready" and self.started is not None and self.queued
            self.started = None
            if kind == "imported":
                self.reset()
                self.add(value + "\n", "note")
                self.status.config(text="Ready")
            elif kind == "ready":
                self.loaded = True
                self.model.config(text=value)
                self.reset()
                self.status.config(text="Ready")
                self.entry.focus_set()
            elif kind == "error":
                if not self.loaded:
                    self.model.config(text="No model loaded")
                    self.add("\nCould not open the model. Choose Retry, Get IKE or Open .ike / ZIP.\n", "IKE")
                self.status.config(text="Load failed" if not self.loaded else "Prompt failed")
                self.add("\n" + value + "\n", "note")
                self.log.see("end")
            else:
                self.add("\n")
                if value is not None and self.answer.strip():
                    self.turns.append((self.question, self.answer))
                metrics = ("Stopped" if value is None else
                           f"{value['tokens_generated']} tokens   ·   {value['tok_per_sec']} tok/s"
                           f"   ·   {value['ttft_ms']} ms to first token")
                if value and value.get("review"):
                    metrics = value["review"] + "   ·   " + metrics
                self.add(metrics + "\n", "note")
                self.status.config(text="Ready")
            self.idle()
            if send_pending and self.entry.get("1.0", "end-1c").strip() == send_pending:
                self.submit()
        self.timer = self.root.after(30, self.poll)

    def close(self):
        self.stop.set()
        self.jobs.put(("quit", None, None))
        self.root.after_cancel(self.timer)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choose", action="store_true", help="Start with the local file picker")
    parser.add_argument("--model", help="Local .ike file to load on startup")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--int8", action="store_true", default=True)
    precision.add_argument("--native", action="store_false", dest="int8")
    args = parser.parse_args()
    root = tk.Tk()
    app = Desktop(root)
    app.int8.set(args.int8)
    if args.model:
        app.load(args.model)
    elif not args.choose:
        app.load(installed_model())
    root.mainloop()


if __name__ == "__main__":
    main()
