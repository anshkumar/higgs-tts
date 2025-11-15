#!/usr/bin/env python3
"""
Export Higgs Audio Tokenizer to ONNX format
Usage: python higgs-to-onnx.py --output ./onnx_models
"""

import argparse
import os
import json
import torch
import numpy as np
from pathlib import Path
from huggingface_hub import hf_hub_download

from audio_processing.higgs_audio_tokenizer import HiggsAudioTokenizer


class HiggsEncoderONNX(torch.nn.Module):
    """Wrapper for ONNX export - Encoder only"""
    
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
    
    def forward(self, audio):
        """
        Forward pass for encoder
        
        Args:
            audio: Input audio [batch, samples]
            
        Returns:
            codes: Discrete codes [batch, num_codebooks, frames]
        """
        # Get semantic target
        e_semantic_input = self.tokenizer.get_regress_target(audio.unsqueeze(1))
        
        # Encode semantic
        e_semantic = self.tokenizer.encoder_semantic(e_semantic_input.transpose(1, 2))
        
        # Encode acoustic
        e_acoustic = self.tokenizer.encoder(audio.unsqueeze(1))
        
        # Align shapes
        if e_acoustic.shape[2] != e_semantic.shape[2]:
            min_len = min(e_acoustic.shape[2], e_semantic.shape[2])
            e_acoustic = e_acoustic[:, :, :min_len]
            e_semantic = e_semantic[:, :, :min_len]
        
        # Concat features
        e = torch.cat([e_acoustic, e_semantic], dim=1)
        
        # Prior projection
        e = self.tokenizer.fc_prior(e.transpose(1, 2))
        
        # Quantize
        if self.tokenizer.quantizer_type == "RVQ":
            e = e.transpose(1, 2)
            quantized, codes, _, _ = self.tokenizer.quantizer(e, self.tokenizer.frame_rate, None)
            codes = codes.permute(1, 0, 2)  # [batch, num_codebooks, frames]
        else:
            quantized, codes = self.tokenizer.quantizer(e)
            codes = codes.permute(0, 2, 1)  # [batch, num_codebooks, frames]
        
        return codes


class HiggsDecoderONNX(torch.nn.Module):
    """Wrapper for ONNX export - Decoder only"""
    
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
    
    def forward(self, codes):
        """
        Forward pass for decoder
        
        Args:
            codes: Discrete codes [batch, num_codebooks, frames]
            
        Returns:
            audio: Reconstructed audio [batch, samples]
        """
        # Dequantize
        if self.tokenizer.quantizer_type == "RVQ":
            codes = codes.permute(1, 0, 2)  # [num_codebooks, batch, frames]
            quantized = self.tokenizer.quantizer.decode(codes)
            quantized = quantized.transpose(1, 2)
        else:
            codes = codes.permute(0, 2, 1)
            quantized = self.tokenizer.quantizer.get_output_from_indices(codes)
        
        # Acoustic reconstruction
        quantized_acoustic = self.tokenizer.fc_post2(quantized).transpose(1, 2)
        
        # Decode
        audio = self.tokenizer.decoder_2(quantized_acoustic)
        
        return audio.squeeze(1)  # [batch, samples]


def export_to_onnx(
    model_path: str,
    output_dir: str,
    device: str = "cpu",
    opset_version: int = 17
):
    """
    Export Higgs Audio Tokenizer to ONNX
    
    Args:
        model_path: Path to model or HuggingFace repo
        output_dir: Directory to save ONNX models
        device: Device for export
        opset_version: ONNX opset version
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    if os.path.exists(model_path):
        config_path = os.path.join(model_path, "config.json")
        checkpoint_path = os.path.join(model_path, "model.pth")
    else:
        print(f"Downloading model from {model_path}...")
        config_path = hf_hub_download(model_path, "config.json")
        checkpoint_path = hf_hub_download(model_path, "model.pth")
    
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    print(f"Config: {json.dumps(config, indent=2)}")
    
    # Initialize tokenizer
    tokenizer = HiggsAudioTokenizer(**config, device=device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    tokenizer.load_state_dict(state_dict, strict=False)
    tokenizer.to(device)
    tokenizer.eval()
    
    # Save config
    config_output = output_dir / "config.json"
    with open(config_output, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Saved config to: {config_output}")
    
    # Export Encoder
    print("\n📦 Exporting Encoder to ONNX...")
    encoder_model = HiggsEncoderONNX(tokenizer)
    encoder_model.eval()
    
    # Dummy input for encoder (3 seconds of audio at 24kHz)
    dummy_audio = torch.randn(1, tokenizer.sample_rate * 3, device=device)
    
    encoder_path = output_dir / "higgs_encoder.onnx"
    
    try:
        torch.onnx.export(
            encoder_model,
            dummy_audio,
            str(encoder_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["audio"],
            output_names=["codes"],
            dynamic_axes={
                "audio": {0: "batch", 1: "samples"},
                "codes": {0: "batch", 2: "frames"}
            }
        )
        print(f"✓ Exported encoder to: {encoder_path}")
        print(f"  File size: {encoder_path.stat().st_size / 1024 / 1024:.1f} MB")
    except Exception as e:
        print(f"⚠ Encoder export failed: {e}")
        print("  Note: Some operations may not be supported in ONNX")
    
    # Export Decoder
    print("\n📦 Exporting Decoder to ONNX...")
    decoder_model = HiggsDecoderONNX(tokenizer)
    decoder_model.eval()
    
    # Dummy input for decoder (75 frames = 3 seconds)
    dummy_codes = torch.randint(0, 1024, (1, tokenizer.n_q, 75), device=device)
    
    decoder_path = output_dir / "higgs_decoder.onnx"
    
    try:
        torch.onnx.export(
            decoder_model,
            dummy_codes,
            str(decoder_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["codes"],
            output_names=["audio"],
            dynamic_axes={
                "codes": {0: "batch", 2: "frames"},
                "audio": {0: "batch", 1: "samples"}
            }
        )
        print(f"✓ Exported decoder to: {decoder_path}")
        print(f"  File size: {decoder_path.stat().st_size / 1024 / 1024:.1f} MB")
    except Exception as e:
        print(f"⚠ Decoder export failed: {e}")
        print("  Note: Some operations may not be supported in ONNX")
    
    print(f"\n✅ Export complete!")
    print(f"  Output directory: {output_dir}")
    print(f"  Files:")
    for file in output_dir.iterdir():
        if file.is_file():
            print(f"    - {file.name}")


def main():
    parser = argparse.ArgumentParser(description="Export Higgs Audio to ONNX")
    parser.add_argument(
        "--model",
        type=str,
        default="bosonai/higgs-audio-v2-tokenizer",
        help="Model path or HuggingFace repo"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./onnx_models",
        help="Output directory for ONNX models"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for export (use cpu for compatibility)"
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version"
    )
    
    args = parser.parse_args()
    
    export_to_onnx(
        model_path=args.model,
        output_dir=args.output,
        device=args.device,
        opset_version=args.opset
    )


if __name__ == "__main__":
    main()

