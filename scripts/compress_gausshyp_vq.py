"""CLI tool to run Zero-Training GaussBell + Smooth Hyperbolic Disk + int64 Super-Cell + VQ4/VQ5 + ZBP-GPTQ compression.

Usage:
  python scripts/compress_gausshyp_vq.py \
      --model-dir /path/to/ZUIHO_0.5B_V4_PKM1M_63B \
      --tier G2 \
      --output-dir ./out_g2_25m
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zuiho.compression import collect_activation_hessians, quantize_gbell_sh4, quantize_vq_gptq_int64


TIER_PRESETS = {
    "G1": {"skel": "gbsh4", "mlp": "gbsh4", "gs_vq": 64,  "desc": "All GaussBell+SH4 (~35.8M cells, 274 MB)"},
    "G2": {"skel": "gbsh4", "mlp": "gbvq4", "gs_vq": 128, "desc": "GB-SH4 Skel + GB-VQ4 MLP (~25.4M cells, 195 MB, Macro 51.33%)"},
    "G3": {"skel": "gbsh4", "mlp": "gbvq5", "gs_vq": 160, "desc": "GB-SH4 Skel + GB-VQ5 MLP (~23.3M cells, 179 MB, Macro 49.80%)"},
    "G4": {"skel": "gbvq4", "mlp": "gbvq4", "gs_vq": 128, "desc": "All GB-VQ4 2-bit (~18.2M cells, 139 MB)"},
    "G5": {"skel": "gbvq5", "mlp": "gbvq5", "gs_vq": 160, "desc": "All GB-VQ5 1.6-bit (~15.0M cells, 114 MB, PPL 86.5)"},
}


def main():
    parser = argparse.ArgumentParser(description="Zero-Training GaussBell-Hyperbolic VQ + ZBP-GPTQ Compressor")
    parser.add_argument("--model-dir", type=str, required=True, help="Path or HuggingFace repo ID of uncompressed ZUIHO model")
    parser.add_argument("--tier", type=str, default="G2", choices=list(TIER_PRESETS.keys()), help="Compression tier preset")
    parser.add_argument("--calib-docs", type=int, default=32, help="Number of disjoint Japanese Wikipedia docs for Hessian calibration")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save packed int64 safetensors & report")
    parser.add_argument("--save-unpacked-eval", action="store_true", help="Also save unpacked FP32 w_hat weights for direct evaluation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = TIER_PRESETS[args.tier]
    device = torch.device(args.device)

    print(f"[ZUIHO-OSS] Tier={args.tier} ({preset['desc']}) | Device={device}")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, trust_remote_code=True, dtype=torch.float32).to(device).eval()

    calib_texts = []
    for i, ex in enumerate(load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)):
        txt = str(ex.get("text", "")).strip()
        if len(txt) >= 200 and i >= 40:  # Skip first 40 docs reserved for unseen PPL eval
            calib_texts.append(txt[:1600])
            if len(calib_texts) >= args.calib_docs:
                break

    print(f"[Step 1] Collecting exact activation Hessians on {len(calib_texts)} disjoint docs (0 backprop)...")
    h_map = collect_activation_hessians(model, tok, calib_texts, device)
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sd = {k: v.cpu() for k, v in model.state_dict().items()}
    packed_sd = {}
    unpacked_sd = {} if args.save_unpacked_eval else None
    cos_list = []

    print(f"[Step 2] Compressing dense matrices ({preset['skel']} skeleton / {preset['mlp']} MLP) into int64 Super-Cells...")
    for k, v in sd.items():
        if k.startswith(("engram64k.", "pkm_rag.")) or k in ("norm_f.weight", "lm_head_prior_bias") or "norm" in k or "canon" in k:
            packed_sd[k] = v
            if unpacked_sd is not None:
                unpacked_sd[k] = v
            continue
        is_mlp = (".c_fc." in k or ".c_proj." in k)
        mode = preset["mlp"] if is_mlp else preset["skel"]
        mod_name = k[:-len(".weight")] if k.endswith(".weight") else k
        h_mat = h_map.get(mod_name, None)

        w_dev = v.to(device)
        if mode == "gbsh4":
            res = quantize_gbell_sh4(w_dev, hessian=h_mat, group_size=64, adaptive=True)
            packed_sd[f"{k}.super_cells"] = res["super_cells"].cpu()
            packed_sd[f"{k}.scales"] = res["scales"].cpu()
            packed_sd[f"{k}.lut"] = res["lut"].cpu()
        elif mode in ("gbvq4", "gbvq5"):
            bd = 4 if mode == "gbvq4" else 5
            res = quantize_vq_gptq_int64(w_dev, hessian=h_mat, block_d=bd, group_size=preset["gs_vq"])
            packed_sd[f"{k}.super_cells"] = res["super_cells"].cpu()
            packed_sd[f"{k}.codebook"] = res["codebook"].cpu()
        else:
            raise ValueError(mode)

        if unpacked_sd is not None:
            unpacked_sd[k] = res["w_hat"].cpu()
        cos_list.append(res["cosine"])

    packed_path = out_dir / "model_packed_int64.safetensors"
    save_file(packed_sd, str(packed_path))
    if unpacked_sd is not None:
        save_file(unpacked_sd, str(out_dir / "model_unpacked_eval.safetensors"))

    packed_elems = sum(t.numel() for t in packed_sd.values())
    packed_mb = packed_path.stat().st_size / (1024 ** 2)
    report = {
        "tier": args.tier,
        "description": preset["desc"],
        "packed_elements_M": round(packed_elems / 1e6, 2),
        "packed_file_MB": round(packed_mb, 1),
        "mean_weight_cosine": round(sum(cos_list) / max(1, len(cos_list)), 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "compression_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Done] Saved -> {packed_path} | Elements={report['packed_elements_M']:.2f}M | Size={report['packed_file_MB']:.1f} MB | Mean cos={report['mean_weight_cosine']:.5f} | Time={report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
