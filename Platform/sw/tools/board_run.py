#!/usr/bin/env python3
"""Non-interactive board runner (no TTY needed, unlike `make run`).

Uploads main.bin through the Vivado JTAG server (reusing upload.py), sends
menu keys over UART and logs everything to a file.

  python3 sw/tools/board_run.py build/sw/main.bin uart.log [--keys t]
                                [--stop-after-status SECONDS]

It stops when "Total for" appears (all samples done), or SECONDS after the
first "[Status]" line if --stop-after-status is given.
Run `make prog` first so the bootloader is waiting for the upload.
"""
import argparse
import importlib.util
import os
import sys
import time

import serial

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("upload", os.path.join(HERE, "..", "upload.py"))
up = importlib.util.module_from_spec(spec)
spec.loader.exec_module(up)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("log")
    ap.add_argument("--keys", default="t",
                    help="menu keys; several runs separated by ',' (each waits "
                         "for 'Total for' / end of the inference)")
    ap.add_argument("--stop-after-status", type=float, default=None)
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()

    port = up.find_port()
    if not port:
        sys.exit("no serial port found")
    up.start_vivado_server()
    t_end = time.time() + a.timeout
    with open(a.log, "w") as log, serial.Serial(port, 115200, timeout=0.1) as ser:
        cap = ""
        while "YNC" not in cap:      # first byte can be missed when the port opens late
            if time.time() > t_end:
                sys.exit("timeout waiting for SYNC (run `make prog` first)")
            t = ser.read(ser.in_waiting or 1).decode("utf-8", "replace")
            cap += t
            log.write(t)
            log.flush()
        t0 = time.time()
        if not up.do_upload(a.bin):
            sys.exit("upload failed")
        print("upload done in %.0fs" % (time.time() - t0), flush=True)
        ser.write(up.BOOT_DONE)
        ser.flush()
        time.sleep(2)
        start = time.time()
        for seq in a.keys.split(","):
            log.write("\n===== keys: %s =====\n" % seq)
            for ch in seq:               # one key at a time: menus redraw
                ser.write(ch.encode())
                time.sleep(0.3)
            cap = ""
            first_status = None
            while time.time() < t_end:
                t = ser.read(ser.in_waiting or 1).decode("utf-8", "replace")
                if t:
                    log.write(t)
                    log.flush()
                    cap += t
                if first_status is None and "[Status]" in cap:
                    first_status = time.time()
                if "Total for" in cap or ("[Status]" in cap and "main>" in cap.split("[Status]")[-1]):
                    time.sleep(1)
                    log.write(ser.read(ser.in_waiting or 1).decode("utf-8", "replace"))
                    break
                if (a.stop_after_status is not None and first_status is not None
                        and time.time() - first_status > a.stop_after_status):
                    break
        print("done after %.0fs" % (time.time() - start), flush=True)


if __name__ == "__main__":
    main()
