"""
Auto mock client: sends detection requests every 2 seconds, prints elapsed time,
and plots real-time latency chart. Points exceeding 1000ms are highlighted in red.
"""
import os
import random
import socket
import string
import sys
import time

# Allow importing modules from the vision_system package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import setup_logger, get_logger

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

HOST = "127.0.0.1"
PORT = 5000
SAVE_DIR = r"vision_system\output"
CHART_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "charts")


def recv_line(conn):
    buffer = bytearray()
    while True:
        try:
            packet = conn.recv(1)
        except ConnectionResetError:
            return None
        if not packet:
            return None if not buffer else buffer.decode("utf-8", errors="ignore")
        buffer.extend(packet)
        if buffer.endswith(b"\r\n"):
            return buffer[:-2].decode("utf-8", errors="ignore")


def recv_all_lines(conn):
    lines = []
    while True:
        line = recv_line(conn)
        if line is None:
            return None
        lines.append(line)
        if line == "MR2,05":
            break
    return lines


def random_barcode():
    prefix = str(random.randint(10000, 99999))
    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=12))
    return f"{prefix}_{suffix}"


def build_detect_message(barcode: str, save_dir: str = "") -> str:
    return f"T0,{barcode},{save_dir}\r\n"


def save_chart(counts, times, chart_path):
    """Save final latency chart to file."""
    os.makedirs(os.path.dirname(chart_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 2.5))

    normal_mask = [t <= 1000 for t in times]
    slow_mask = [t > 1000 for t in times]

    normal_counts = [c for c, m in zip(counts, normal_mask) if m]
    normal_times = [t for t, m in zip(times, normal_mask) if m]
    slow_counts = [c for c, m in zip(counts, slow_mask) if m]
    slow_times = [t for t, m in zip(times, slow_mask) if m]

    if normal_counts:
        ax.plot(normal_counts, normal_times, "o-", color="steelblue", markersize=3,
                linewidth=1, label="Latency (<=1000ms)")
    if slow_counts:
        ax.plot(slow_counts, slow_times, "o", color="red", markersize=5,
                label="Timeout (>1000ms)")
    ax.axhline(y=1000, color="red", linestyle="--", linewidth=1, alpha=0.7,
               label="Threshold 1000ms")
    ax.set_xlabel("Request #")
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Mock Client Latency (Total {len(counts)} Requests)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nChart saved to: {chart_path}")


def main():
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
    setup_logger(log_dir, "mock_client_auto.log", "WARNING")
    logger = get_logger()

    # ---- Real-time latency chart ----
    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 2.5))

    ax.axhline(y=1000, color="red", linestyle="--", linewidth=1, alpha=0.7,
               label="Threshold 1000ms")
    ax.set_xlabel("Request #")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Mock Client — Latency")
    ax.grid(True, alpha=0.3)

    counts = []
    times = []

    normal_line, = ax.plot([], [], "o-", color="steelblue", markersize=3, linewidth=1,
                           label="Latency (<=1000ms)")
    slow_points, = ax.plot([], [], "o", color="red", markersize=5,
                           label="Timeout (>1000ms)")
    ax.legend(loc="upper left")

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    try:
        client.connect((HOST, PORT))
        print(f"Connected to {HOST}:{PORT}, auto-detecting every 2s ...")
        print("Real-time chart window opened. Close window or Ctrl+C to exit.")
        print("-" * 60)

        count = 0
        while True:
            count += 1
            barcode = random_barcode()
            message = build_detect_message(barcode, SAVE_DIR)

            t_start = time.perf_counter()

            try:
                client.sendall(message.encode("utf-8"))
            except (ConnectionResetError, BrokenPipeError):
                print("Connection lost. Please ensure vision_system/main.py is running.")
                break

            response_lines = recv_all_lines(client)
            if response_lines is None:
                print("Server disconnected. Please check if vision_system/main.py is still running.")
                break

            t_end = time.perf_counter()
            elapsed_ms = (t_end - t_start) * 1000

            counts.append(count)
            times.append(elapsed_ms)

            if elapsed_ms > 1000:
                logger.warning("[#%d] Barcode: %s | Latency: %.1f ms (>1000ms)",
                               count, barcode, elapsed_ms)

            print(f"[#{count}] Latency: {elapsed_ms:.1f} ms")

            # ---- Update real-time chart ----
            normal_c = [c for c, t in zip(counts, times) if t <= 1000]
            normal_t = [t for t in times if t <= 1000]
            slow_c = [c for c, t in zip(counts, times) if t > 1000]
            slow_t = [t for t in times if t > 1000]

            normal_line.set_data(normal_c, normal_t)
            slow_points.set_data(slow_c, slow_t)

            ax.relim()
            ax.autoscale_view()
            ax.set_xlim(left=0, right=max(counts) + 5 if counts else 10)
            ax.set_ylim(bottom=0, top=max(max(times) * 1.2, 1200) if times else 1200)

            try:
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
            except Exception:
                pass

            plt.pause(0.01)

            # time.sleep(2.0)

    except ConnectionRefusedError:
        print(f"Connection refused: {HOST}:{PORT}. Please run vision_system/main.py first.")
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting.")
    finally:
        client.close()
        plt.ioff()
        if counts:
            date_str = time.strftime("%Y-%m-%d_%H%M%S")
            chart_path = os.path.join(CHART_DIR, f"mock_client_auto_chart_{date_str}.png")
            save_chart(counts, times, chart_path)
        plt.close("all")


if __name__ == "__main__":
    main()