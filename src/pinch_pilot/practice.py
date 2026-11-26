"""A local target and scrolling practice window for testing live hand control."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


def main() -> None:
    root = tk.Tk()
    root.title("Pinch Pilot - Practice")
    root.geometry("760x580")
    book = ttk.Notebook(root)
    book.pack(fill="both", expand=True, padx=12, pady=12)
    click_page, scroll_page = ttk.Frame(book), ttk.Frame(book)
    book.add(click_page, text="Aim and click")
    book.add(scroll_page, text="Scroll and stop")

    status = tk.StringVar(value="Click each circle once. Misses and first-try hits are counted.")
    ttk.Label(click_page, textvariable=status, wraplength=650).pack(pady=10)
    surface = tk.Canvas(click_page, bg="#15232e", highlightthickness=0)
    surface.pack(fill="both", expand=True)
    targets = [(x, y) for y in (0.25, 0.65, 0.45, 0.8) for x in (0.16, 0.33, 0.5, 0.68, 0.84)]
    current = misses = first_try = 0
    missed = False

    def draw(_: object = None) -> None:
        surface.delete("all")
        if current >= 20:
            return
        x, y = targets[current * 7 % 20]
        cx, cy = x * surface.winfo_width(), y * surface.winfo_height()
        radius = (12, 16, 20)[current % 3]
        surface.create_oval(
            cx - radius,
            cy - radius,
            cx + radius,
            cy + radius,
            fill="#65dfba",
            outline="white",
            tags="target",
        )

    def hit(e: tk.Event[tk.Canvas]) -> None:
        nonlocal current, misses, first_try, missed
        if current >= 20:
            return
        x1, y1, x2, y2 = surface.coords("target")
        if ((e.x - (x1 + x2) / 2) ** 2 + (e.y - (y1 + y2) / 2) ** 2) <= ((x2 - x1) / 2) ** 2:
            first_try += int(not missed)
            missed = False
            current += 1
            draw()
        else:
            misses += 1
            missed = True
        status.set(
            f"{current}/20 targets hit    {first_try} on first try    {misses} missed clicks"
        )

    def restart() -> None:
        nonlocal current, misses, first_try, missed
        current = misses = first_try = 0
        missed = False
        status.set("Click each circle once. Misses and first-try hits are counted.")
        draw()

    surface.bind("<Configure>", draw)
    surface.bind("<ButtonRelease-1>", hit)
    ttk.Button(click_page, text="Restart target test", command=restart).pack(pady=6)

    scroll_status = tk.StringVar()
    ttk.Label(scroll_page, textvariable=scroll_status, wraplength=670).pack(pady=10)
    article = tk.Text(scroll_page, font=("Segoe UI", 14), wrap="none", bg="#fafafa", spacing3=6)
    article.pack(fill="both", expand=True)
    for line in range(1, 161):
        article.insert("end", f"Line {line:03d}     Scroll practice\n")
    article.configure(state="disabled")
    stops = (16, 34, 22, 49, 64, 43, 78, 97, 82, 119)
    completed = 0
    last_top = 1
    timer: str | None = None

    def update_scroll() -> None:
        nonlocal completed, last_top, timer
        timer = None
        top = int(article.index("@0,0").split(".")[0])
        if top != last_top:
            last_top = top
            observe()
            return
        if completed < len(stops) and abs(top - stops[completed]) <= 1:
            completed += 1
        prompt()

    def prompt() -> None:
        scroll_status.set(
            f"Stop at line {stops[completed]} near the top (+/-1).  {completed}/10 stops."
            if completed < len(stops)
            else "10/10 scroll stops completed."
        )

    def observe(_: object = None) -> None:
        nonlocal timer, last_top
        if timer is not None:
            root.after_cancel(timer)
        last_top = int(article.index("@0,0").split(".")[0])
        timer = root.after(800, update_scroll)

    article.bind("<MouseWheel>", lambda _: root.after_idle(observe), add="+")
    prompt()
    root.mainloop()


if __name__ == "__main__":
    main()
