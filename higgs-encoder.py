#!/usr/bin/env python3
"""
Higgs Audio Encoder - Standalone encoder for audio to discrete codes
Usage: python higgs-encoder.py input.wav output.npy
"""

import argparse
import os
import json
import torch
import numpy as np
import librosa
from pathlib import Path
from huggingface_hub import hf_hub_download

from audio_processing.higgs_audio_tokenizer import HiggsAudioTokenizer


class HiggsEncoder:
    """Standalone Higgs Audio Encoder"""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        """
        Initialize the encoder
        
        Args:
            model_path: Path to model checkpoint or HuggingFace repo
            device: Device to run on ('cuda' or 'cpu')
        """
        self.device = device
        
        # Load config and model
        if os.path.exists(model_path):
            config_path = os.path.join(model_path, "config.json")
            checkpoint_path = os.path.join(model_path, "model.pth")
        else:
            # Download from HuggingFace
            print(f"Downloading model from {model_path}...")
            config_path = hf_hub_download(model_path, "config.json")
            checkpoint_path = hf_hub_download(model_path, "model.pth")
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        print(f"Config: {json.dumps(self.config, indent=2)}")
        
        # Initialize model
        self.model = HiggsAudioTokenizer(
            **self.config,
            device=device
        )
        
        # Load weights
        print(f"Loading weights from {checkpoint_path}...")
        state_dict = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(device)
        self.model.eval()
        
        print(f"Encoder ready on {device}")
        print(f"  Sample rate: {self.model.sampling_rate} Hz")
        print(f"  Frame rate: {self.model.tps} fps")
        print(f"  Num codebooks: {self.model.num_codebooks}")
        print(f"  Codebook size: 1024")
    
    def encode(self, audio_path: str, loudness_normalize: bool = False) -> np.ndarray:
        """
        Encode audio file to discrete codes
        
        Args:
            audio_path: Path to input audio file
            loudness_normalize: Whether to normalize loudness
            
        Returns:
            codes: Array of shape [num_codebooks, num_frames]
        """
        print(f"\nEncoding: {audio_path}")
        
        # Load audio
        waveform, sr = librosa.load(audio_path, sr=None, mono=True)
        duration = len(waveform) / sr
        print(f"  Duration: {duration:.2f}s")
        print(f"  Sample rate: {sr} Hz")
        print(f"  Samples: {len(waveform)}")
        
        # Encode
        with torch.no_grad():
            codes = self.model.encode(waveform, sr=sr, loudness_normalize=loudness_normalize)
        
        codes_np = codes.cpu().numpy()
        num_codebooks, num_frames = codes_np.shape
        
        print(f"  Output shape: [{num_codebooks}, {num_frames}]")
        print(f"  Compression ratio: {len(waveform) / (num_codebooks * num_frames):.1f}x")
        print(f"  Bitrate: {self.model.tps * num_codebooks * np.log2(1024) / 1000:.2f} kbps")
        
        return codes_np
    
    def encode_batch(self, audio_paths: list, loudness_normalize: bool = False) -> list:
        """
        Encode multiple audio files
        
        Args:
            audio_paths: List of paths to input audio files
            loudness_normalize: Whether to normalize loudness
            
        Returns:
            List of code arrays
        """
        return [self.encode(path, loudness_normalize) for path in audio_paths]


def main():
    parser = argparse.ArgumentParser(description="Higgs Audio Encoder")
    parser.add_argument("input", type=str, help="Input audio file (wav, mp3, etc)")
    parser.add_argument("output", type=str, help="Output codes file (.npy or .npz)")
    parser.add_argument(
        "--model", 
        type=str, 
        default="bosonai/higgs-audio-v2-tokenizer",
        help="Model path or HuggingFace repo"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device (cuda or cpu)"
    )
    parser.add_argument(
        "--loudness-normalize",
        action="store_true",
        help="Normalize loudness to -23 LUFS"
    )
    
    args = parser.parse_args()
    
    # Initialize encoder
    encoder = HiggsEncoder(args.model, device=args.device)
    
    # Encode
    codes = encoder.encode(args.input, loudness_normalize=args.loudness_normalize)
    
    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if output_path.suffix == ".npz":
        np.savez_compressed(
            output_path,
            codes=codes,
            sample_rate=encoder.model.sampling_rate,
            frame_rate=encoder.model.tps,
            num_codebooks=encoder.model.num_codebooks
        )
    else:
        np.save(output_path, codes)
    
    print(f"\n✓ Saved codes to: {output_path}")
    print(f"  Shape: {codes.shape}")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()

