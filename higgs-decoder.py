#!/usr/bin/env python3
"""
Higgs Audio Decoder - Standalone decoder for discrete codes to audio
Usage: python higgs-decoder.py input.npy output.wav
"""

import argparse
import os
import json
import torch
import numpy as np
import torchaudio
from pathlib import Path
from huggingface_hub import hf_hub_download

from audio_processing.higgs_audio_tokenizer import HiggsAudioTokenizer


class HiggsDecoder:
    """Standalone Higgs Audio Decoder"""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        """
        Initialize the decoder
        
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
        
        print(f"Decoder ready on {device}")
        print(f"  Sample rate: {self.model.sampling_rate} Hz")
        print(f"  Frame rate: {self.model.tps} fps")
        print(f"  Num codebooks: {self.model.num_codebooks}")
    
    def decode(self, codes: np.ndarray) -> np.ndarray:
        """
        Decode discrete codes to audio waveform
        
        Args:
            codes: Array of shape [num_codebooks, num_frames]
            
        Returns:
            waveform: Array of shape [samples]
        """
        num_codebooks, num_frames = codes.shape
        duration = num_frames / self.model.tps
        
        print(f"\nDecoding codes...")
        print(f"  Input shape: [{num_codebooks}, {num_frames}]")
        print(f"  Expected duration: {duration:.2f}s")
        
        # Convert to torch tensor
        codes_tensor = torch.from_numpy(codes).to(self.device)
        
        # Decode
        with torch.no_grad():
            waveform = self.model.decode(codes_tensor.unsqueeze(0))
        
        # Extract waveform (shape: [1, 1, samples])
        waveform_np = waveform[0, 0]
        
        actual_duration = len(waveform_np) / self.model.sampling_rate
        print(f"  Output samples: {len(waveform_np)}")
        print(f"  Actual duration: {actual_duration:.2f}s")
        print(f"  Sample rate: {self.model.sampling_rate} Hz")
        
        return waveform_np
    
    def decode_batch(self, codes_list: list) -> list:
        """
        Decode multiple code sequences
        
        Args:
            codes_list: List of code arrays
            
        Returns:
            List of waveform arrays
        """
        return [self.decode(codes) for codes in codes_list]


def main():
    parser = argparse.ArgumentParser(description="Higgs Audio Decoder")
    parser.add_argument("input", type=str, help="Input codes file (.npy or .npz)")
    parser.add_argument("output", type=str, help="Output audio file (.wav)")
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
    
    args = parser.parse_args()
    
    # Load codes
    input_path = Path(args.input)
    if input_path.suffix == ".npz":
        data = np.load(input_path)
        codes = data["codes"]
        print(f"Loaded codes from NPZ:")
        print(f"  Keys: {list(data.keys())}")
        if "sample_rate" in data:
            print(f"  Stored sample rate: {data['sample_rate']} Hz")
        if "frame_rate" in data:
            print(f"  Stored frame rate: {data['frame_rate']} fps")
    else:
        codes = np.load(input_path)
        print(f"Loaded codes from NPY")
    
    print(f"  Codes shape: {codes.shape}")
    
    # Initialize decoder
    decoder = HiggsDecoder(args.model, device=args.device)
    
    # Decode
    waveform = decoder.decode(codes)
    
    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    waveform_tensor = torch.from_numpy(waveform).unsqueeze(0)
    torchaudio.save(
        str(output_path),
        waveform_tensor,
        decoder.model.sampling_rate
    )
    
    print(f"\n✓ Saved audio to: {output_path}")
    print(f"  Duration: {len(waveform) / decoder.model.sampling_rate:.2f}s")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()

