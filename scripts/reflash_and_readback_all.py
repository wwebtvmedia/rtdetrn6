#!/usr/bin/env python3
"""
Reflash and Readback Verification for STM32N6570-DK External Flash (MX66UW1G45G).
Flashes:
  1. FSBL (0x70000000)
  2. Application sb_display_trusted (0x70100000)
  3. netA weights ATON NPU (0x71000000)
  4. netB weights ATON NPU (0x71900000)
  5. netC weights ATON NPU (0x71C00000)
  6. Drift Model weights (0x71D40000)
  7. netA weights Pure SW (0x73B00000)
  8. netB weights Pure SW (0x74400000)
  9. netC weights Pure SW (0x74700000)
Then reads back blocks from external flash to perform 100% byte verification.
"""

import sys, os, time, subprocess, tempfile, hashlib

PROG = "/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.linux64_2.2.400.202601091506/tools/bin/STM32_Programmer_CLI"
EL = "/opt/st/stm32cubeide_2.1.1/plugins/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.linux64_2.2.400.202601091506/tools/bin/ExternalLoader/MX66UW1G45G_STM32N6570-DK.stldr"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BLOBS = [
    ("FSBL (Bootloader)", 0x70000000, os.path.join(PROJECT_ROOT, "build/Template_XIP_FSBL_trusted.bin")),
    ("Application", 0x70100000, os.path.join(PROJECT_ROOT, "build/sb_display_trusted.bin")),
    ("netA (ATON NPU)", 0x71000000, os.path.join(PROJECT_ROOT, "st_ai_output_segA/neta_atonbuf.xSPI2.raw")),
    ("netB (ATON NPU)", 0x71900000, os.path.join(PROJECT_ROOT, "st_ai_output_segB/netb_atonbuf.xSPI2.raw")),
    ("netC (ATON NPU)", 0x71C00000, os.path.join(PROJECT_ROOT, "st_ai_output_segC/netc_atonbuf.xSPI2.raw")),
    ("Drift Model", 0x71D40000, os.path.join(PROJECT_ROOT, "build/drift_weights.bin")),
    ("netA (Pure SW)", 0x73B00000, os.path.join(PROJECT_ROOT, "st_ai_output_segA_sw/netasw_data.bin")),
    ("netB (Pure SW)", 0x74400000, os.path.join(PROJECT_ROOT, "st_ai_output_segB_sw/netbsw_data.bin")),
    ("netC (Pure SW)", 0x74700000, os.path.join(PROJECT_ROOT, "st_ai_output_segC_sw/netcsw_data.bin")),
]

CHUNK_SIZE = 192 * 1024  # 196608 bytes = 3 x 64KB NOR sectors (sector-aligned & below 225KB limit!)
FREQUENCIES = [8000, 4000, 2000, 1000]

def log(msg, tag="INFO"):
    colors = {"INFO": "\033[0;34m", "OK": "\033[0;32m", "WARN": "\033[0;33m", "ERR": "\033[0;31m"}
    c = colors.get(tag, "\033[0m")
    print(f"{c}[{tag}]\033[0m {msg}", flush=True)

def run_cmd(cmd, check=True):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stdout}\n{res.stderr}")
    return res

def check_overlap_and_files():
    prev_end = -1
    prev_label = ""
    for label, addr, fpath in BLOBS:
        if not os.path.exists(fpath):
            log(f"Missing file: {fpath} for {label}", "ERR")
            sys.exit(1)
        size = os.path.getsize(fpath)
        end = addr + size
        if addr < prev_end:
            log(f"Overlap detected: {label} (0x{addr:08X}-0x{end:08X}) overlaps {prev_label} (ends 0x{prev_end:08X})", "ERR")
            sys.exit(1)
        prev_end = end
        prev_label = f"{label} (0x{addr:08X}-0x{end:08X})"
        log(f"Validated {label:18s} @ 0x{addr:08X}..0x{end:08X} ({size:10,d} B = {size/(1024*1024):.2f} MB)", "OK")

def erase_sectors(start_addr, size):
    sector_size = 65536
    offset = start_addr - 0x70000000
    first_sec = offset // sector_size
    last_sec = (offset + size - 1) // sector_size
    log(f"Erasing sectors {first_sec}-{last_sec} (0x{start_addr:08X}..0x{start_addr+size:08X})...", "INFO")

    batch_size = 16
    for sec_start in range(first_sec, last_sec + 1, batch_size):
        sec_end = min(sec_start + batch_size - 1, last_sec)
        sectors = [str(s) for s in range(sec_start, sec_end + 1)]
        erased = False
        for freq in FREQUENCIES:
            cmd = [PROG, "-c", "port=SWD", f"freq={freq}", "mode=UR", "-el", EL, "-e"] + sectors
            res = run_cmd(cmd, check=False)
            if res.returncode == 0:
                erased = True
                break
            time.sleep(0.5)
        if not erased:
            log(f"Sector erase failed for sectors {sec_start}-{sec_end}.", "ERR")
            sys.exit(1)
    log(f"Sectors {first_sec}-{last_sec} erased successfully.", "OK")

def mass_erase():
    log("Erasing external flash MX66UW1G45G...", "INFO")
    for freq in FREQUENCIES:
        cmd = [PROG, "-c", "port=SWD", f"freq={freq}", "mode=UR", "-el", EL, "-e", "all"]
        res = run_cmd(cmd, check=False)
        if res.returncode == 0:
            log(f"Mass erase completed successfully at {freq} kHz", "OK")
            time.sleep(2.0)
            return
        log(f"Mass erase attempt at {freq} kHz failed, trying lower speed...", "WARN")
        time.sleep(1.0)
    log("Mass erase failed across all speeds. Ensure BOOT1=1.", "ERR")
    sys.exit(1)

def flash_blob(label, addr, fpath, tmpdir):
    size = os.path.getsize(fpath)
    total_chunks = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
    log(f"Writing {label} ({size:,} B, {total_chunks} chunks) to 0x{addr:08X}...", "INFO")
    
    with open(fpath, "rb") as src:
        for chunk_idx in range(total_chunks):
            chunk_data = src.read(CHUNK_SIZE)
            chunk_addr = addr + (chunk_idx * CHUNK_SIZE)
            chunk_file = os.path.join(tmpdir, f"chunk_{chunk_idx}.bin")
            with open(chunk_file, "wb") as cf:
                cf.write(chunk_data)
            
            written = False
            for attempt in range(3):
                for freq in FREQUENCIES:
                    for mode in ["UR", "HOTPLUG", "Normal"]:
                        cmd = [
                            PROG, "-c", "port=SWD", f"freq={freq}", f"mode={mode}", "-el", EL,
                            "--download", chunk_file, f"0x{chunk_addr:08X}", "--verify"
                        ]
                        res = run_cmd(cmd, check=False)
                        if res.returncode == 0:
                            written = True
                            break
                    if written:
                        break
                    time.sleep(0.5)
                if written:
                    break
                time.sleep(1.0)
                
            os.remove(chunk_file)
            if not written:
                log(f"Failed to flash chunk {chunk_idx}/{total_chunks} at 0x{chunk_addr:08X} after retries", "ERR")
                sys.exit(1)
                
            if (chunk_idx + 1) % 10 == 0 or (chunk_idx + 1) == total_chunks:
                log(f"  -> {label}: {chunk_idx + 1}/{total_chunks} chunks written & verified", "INFO")
                
    log(f"Successfully flashed {label} ({total_chunks} chunks)", "OK")

def readback_and_verify(label, addr, fpath, tmpdir):
    size = os.path.getsize(fpath)
    total_chunks = (size + CHUNK_SIZE - 1) // CHUNK_SIZE
    log(f"Readback verifying {label} ({size:,} B) from 0x{addr:08X}...", "INFO")
    
    src_hasher = hashlib.sha256()
    with open(fpath, "rb") as sf:
        while chunk := sf.read(65536):
            src_hasher.update(chunk)
    src_sha256 = src_hasher.hexdigest()
    
    flash_hasher = hashlib.sha256()
    dump_file = os.path.join(tmpdir, "readback_chunk.bin")
    
    with open(fpath, "rb") as src_f:
        for chunk_idx in range(total_chunks):
            expected_data = src_f.read(CHUNK_SIZE)
            chunk_len = len(expected_data)
            chunk_addr = addr + (chunk_idx * CHUNK_SIZE)
            
            if os.path.exists(dump_file):
                os.remove(dump_file)
                
            read_ok = False
            for freq in FREQUENCIES:
                cmd = [
                    PROG, "-c", "port=SWD", f"freq={freq}", "mode=UR", "-el", EL,
                    "-u", f"0x{chunk_addr:08X}", str(chunk_len), dump_file
                ]
                res = run_cmd(cmd, check=False)
                    
                if os.path.exists(dump_file) and os.path.getsize(dump_file) >= chunk_len:
                    with open(dump_file, "rb") as df:
                        read_data = df.read(chunk_len)
                    if read_data == expected_data:
                        flash_hasher.update(read_data)
                        read_ok = True
                        break
                    else:
                        mismatches = sum(1 for a, b in zip(read_data, expected_data) if a != b)
                        log(f"Byte mismatch in {label} chunk {chunk_idx} @ 0x{chunk_addr:08X} ({mismatches}/{chunk_len} diffs)", "ERR")
                        return False, src_sha256, "MISMATCH"
                time.sleep(0.5)
                
            if not read_ok:
                log(f"Could not read chunk {chunk_idx} @ 0x{chunk_addr:08X}", "ERR")
                return False, src_sha256, "READ_ERROR"
                
    flash_sha256 = flash_hasher.hexdigest()
    if flash_sha256 == src_sha256:
        log(f"  [VERIFIED 100%] {label} SHA256: {flash_sha256[:16]}... OK", "OK")
        return True, src_sha256, flash_sha256
    else:
        log(f"  [HASH MISMATCH] {label} Source: {src_sha256} vs Flash: {flash_sha256}", "ERR")
        return False, src_sha256, flash_sha256

def main():
    app_only = "--app-only" in sys.argv
    erase_all = "--erase-all" in sys.argv or "-e" in sys.argv
    target_blobs = [b for b in BLOBS if b[0] == "Application"] if app_only else BLOBS

    print("=" * 80)
    print(f"STM32N6 {'APPLICATION-ONLY' if app_only else 'COMPLETE'} REFLASH & 100% BIT-FOR-BIT READBACK VERIFICATION")
    print("=" * 80)
    
    if not app_only:
        check_overlap_and_files()
    
    if erase_all:
        mass_erase()
    else:
        for label, addr, fpath in target_blobs:
            erase_sectors(addr, os.path.getsize(fpath))

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Flash blobs
        log("=== PHASE 1: FLASHING BLOCKS WITH HARDWARE VERIFY ===", "INFO")
        for label, addr, fpath in target_blobs:
            flash_blob(label, addr, fpath, tmpdir)
            
        # 2. Complete Readback and SHA256 verification
        log("=== PHASE 2: INDEPENDENT BIT-FOR-BIT READBACK AUDIT ===", "INFO")
        results = []
        for label, addr, fpath in target_blobs:
            ok, s_hash, f_hash = readback_and_verify(label, addr, fpath, tmpdir)
            size = os.path.getsize(fpath)
            results.append((label, addr, size, ok, s_hash))
            
    print("=" * 80)
    print("FINAL REFLASH & READBACK VERIFICATION SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Block Name':20s} | {'Address':10s} | {'Size (MB)':10s} | {'Status':12s} | {'SHA256 Checksum (Prefix)'}")
    print("-" * 80)
    all_ok = True
    for label, addr, size, ok, sha in results:
        status_str = "✅ 100% MATCH" if ok else "❌ FAILED"
        if not ok:
            all_ok = False
        print(f"{label:20s} | 0x{addr:08X} | {size/(1024*1024):8.2f} MB | {status_str:12s} | {sha[:16]}")
    print("=" * 80)
    
    if all_ok:
        log("SUCCESSFULLY FLASHED AND 100% VERIFIED BIT-FOR-BIT!", "OK")
        log("Ready to boot: Switch BOOT1 to 0 (XIP) and press NRST on board.", "OK")
    else:
        log("Verification failed for one or more blocks!", "ERR")
        sys.exit(1)

if __name__ == "__main__":
    main()
