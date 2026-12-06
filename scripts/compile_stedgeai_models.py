#!/usr/bin/env python3
"""
Compile NPU and SW models via ST Edge AI 4.0.
"""
import os, sys, subprocess, shutil

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEDGEAI = "/home/pc/opt/ST/STEdgeAI_4.1/4.1/Utilities/linux/stedgeai"
ONNX_DIR = os.path.join(PROJECT_ROOT, "enhanced_label_sb", "onnx")
MPOOL_TEMPLATE = os.path.join(PROJECT_ROOT, "profiles", "stm32n6_gen_npu.mpool")
NPU_PROF_DIR = os.path.join(PROJECT_ROOT, "build", "npu_profiles")

os.makedirs(NPU_PROF_DIR, exist_ok=True)

SEGS = [
    ("A", "a", "0x71000000"),
    ("B", "b", "0x71900000"),
    ("C", "c", "0x71C00000"),
]

def compile_npu():
    print("=== Compiling ST Edge AI NPU Models (Neural-ART) ===")
    template_content = open(MPOOL_TEMPLATE).read()
    
    for seg, lc, wbase in SEGS:
        print(f"--> Generating NPU Segment {seg} (weights @ {wbase})...")
        mpool_file = os.path.join(NPU_PROF_DIR, f"stm32n6_seg{seg}.mpool")
        json_file = os.path.join(NPU_PROF_DIR, f"neural_art_seg{seg}.json")
        
        with open(mpool_file, "w") as f:
            f.write(template_content.replace("0x71000000", wbase))
            
        prof_name = "allmems--O3"
        prof_opts = "--native-float --cache-maintenance --Ocache-opt --enable-virtual-mem-pools --Os --optimization 3 --Oauto-sched"
        
        json_content = f'''{{
    "Globals": {{}},
    "Profiles": {{
        "{prof_name}": {{
            "memory_pool": "stm32n6_seg{seg}.mpool",
            "options": "{prof_opts}"
        }}
    }}
}}'''
        with open(json_file, "w") as f:
            f.write(json_content)
            
        ws_dir = os.path.join(PROJECT_ROOT, f"workspace_seg{seg}")
        out_dir = os.path.join(PROJECT_ROOT, f"st_ai_output_seg{seg}")
        if os.path.exists(ws_dir): shutil.rmtree(ws_dir)
        if os.path.exists(out_dir): shutil.rmtree(out_dir)
        
        onnx_file = os.path.join(ONNX_DIR, f"generator_seg{seg}_int8.onnx")
        cmd = [
            STEDGEAI, "generate",
            "--model", onnx_file,
            "--target", "stm32n6",
            "--st-neural-art", f"{prof_name}@{json_file}",
            "--enable-epoch-controller",
            "--name", f"net{lc}",
            "--workspace", ws_dir,
            "--output", out_dir,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"Error compiling NPU net{lc}:\n{res.stdout}\n{res.stderr}")
            sys.exit(1)
        raw_file = os.path.join(out_dir, f"net{lc}_atonbuf.xSPI2.raw")
        if not os.path.exists(raw_file):
            print(f"Error: {raw_file} was not generated!")
            sys.exit(1)
        print(f"✅ net{lc} (NPU) generated ({os.path.getsize(raw_file):,d} bytes)")

def compile_sw():
    print("=== Compiling ST Edge AI SW Models (Pure Cortex-M55 SW) ===")
    for seg, lc, _ in SEGS:
        print(f"--> Generating SW Segment {seg} (net{lc}sw)...")
        ws_dir = os.path.join(PROJECT_ROOT, f"workspace_seg{seg}_sw")
        out_dir = os.path.join(PROJECT_ROOT, f"st_ai_output_seg{seg}_sw")
        if os.path.exists(ws_dir): shutil.rmtree(ws_dir)
        if os.path.exists(out_dir): shutil.rmtree(out_dir)
        
        onnx_file = os.path.join(ONNX_DIR, f"generator_seg{seg}_int8.onnx")
        cmd = [
            STEDGEAI, "generate",
            "--model", onnx_file,
            "--target", "stm32n6",
            "--st-neural-art=-E", "--binary",
            "--name", f"net{lc}sw",
            "--workspace", ws_dir,
            "--output", out_dir,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"Error compiling SW net{lc}sw:\n{res.stdout}\n{res.stderr}")
            sys.exit(1)
        bin_file = os.path.join(out_dir, f"net{lc}sw_data.bin")
        if not os.path.exists(bin_file):
            print(f"Error: {bin_file} was not generated!")
            sys.exit(1)
        print(f"✅ net{lc}sw (SW) generated ({os.path.getsize(bin_file):,d} bytes)")

if __name__ == "__main__":
    compile_npu()
    compile_sw()
    # Regenerate requantization params
    subprocess.run([sys.executable, os.path.join(PROJECT_ROOT, "scripts", "gen_seg_requant.py")], check=True)
    print("=== All Generator ST.AI Models and Requant Params Ready! ===")
