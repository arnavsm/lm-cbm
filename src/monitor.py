#!/usr/bin/env python
import argparse
import psutil
import subprocess
import os

def monitor_cpu():
    # CPU per core
    print("----- CPU Usage (psutil) -----\n")

    cpu_percents = psutil.cpu_percent(percpu=True, interval=1)
    cpu_line = "CPU per core:\n" + " | ".join([f"Core {i}: {p:.0f}%" for i, p in enumerate(cpu_percents)])
    print(cpu_line)

    # Memory usage
    mem = psutil.virtual_memory()
    print(f"Memory: {mem.used / 1e9:.2f} GB / {mem.total / 1e9:.2f} GB")

    # Python processes
    print("\nPython processes:")
    for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent', 'cmdline']):
        if 'python' in proc.info['name'].lower():
            # Attempt to get script name from cmdline
            cmdline = proc.info['cmdline']
            script_name = cmdline[1] if len(cmdline) > 1 else cmdline[0]  # skip 'python'
            print(f"PID:{proc.info['pid']:5} | CPU:{proc.info['cpu_percent']:5.1f}% | MEM:{proc.info['memory_percent']:5.1f}% | Script:{os.path.basename(script_name)}")

def monitor_gpu():
    try:
        print("----- GPU Usage (nvidia-smi) -----\n")
        subprocess.run(["nvidia-smi"])
    except FileNotFoundError:
        print("nvidia-smi not found. Make sure NVIDIA drivers are installed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor CPU or GPU usage")
    parser.add_argument("mode", choices=["cpu", "gpu", "both"], help="Choose cpu or gpu monitoring")
    args = parser.parse_args()

    if args.mode == "cpu":
        monitor_cpu()
    elif args.mode == "gpu":
        monitor_gpu()
    else:
        monitor_cpu()
        print("\n\--------------------\n\n")
        monitor_gpu()