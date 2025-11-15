#!/usr/bin/env python3
"""
Higgs Audio ONNX Decoder - Run decoder using ONNX Runtime
Usage: python higgs-decoder-onnx.py input.npy output.wav
"""

import argparse
import json
import numpy as np
import torchaudio
import torch
from pathlib import Path

try:
    import onnxruntime as ort
except ImportError:
    print("ERROR: onnxruntime not installed!")
    print("Install with: pip install onnxruntime")
    print("For GPU support: pip install onnxruntime-gpu")
    exit(1)


class HiggsDecoderONNX:
    """ONNX Runtime decoder for Higgs Audio"""
    
    def __init__(self, model_dir: str, use_gpu: bool = False):
        """
        Initialize ONNX decoder
        
        Args:
            model_dir: Directory containing higgs_decoder.onnx and config.json
            use_gpu: Whether to use GPU acceleration
        """
        model_dir = Path(model_dir)
        
        # Load config
        config_path = model_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.sample_rate = self.config.get("sample_rate", 24000)
        self.n_q = self.config.get("n_q", 8)
        
        # Load ONNX model
        decoder_path = model_dir / "higgs_decoder.onnx"
        if not decoder_path.exists():
            raise FileNotFoundError(f"Decoder model not found: {decoder_path}")
        
        # Set execution providers
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            print("Using GPU acceleration")
        else:
            providers = ["CPUExecutionProvider"]
            print("Using CPU")
        
        # Create session
        self.session = ort.InferenceSession(
            str(decoder_path),
            providers=providers
        )
        
        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"ONNX Decoder loaded")
        print(f"  Model: {decoder_path.name}")
        print(f"  Input: {self.input_name}")
        print(f"  Output: {self.output_name}")
        print(f"  Sample rate: {self.sample_rate} Hz")
        print(f"  Num codebooks: {self.n_q}")
    
    def decode(self, codes: np.ndarray) -> np.ndarray:
        """
        Decode codes to audio
        
        Args:
            codes: Codes array of shape [num_codebooks, frames]
            
        Returns:
            audio: Waveform array of shape [samples]
        """
        # Ensure correct shape [batch, num_codebooks, frames]
        if codes.ndim == 2:
            codes = codes[np.newaxis, ...]  # Add batch dimension
        
        num_codebooks, num_frames = codes.shape[1:]
        print(f"\nDecoding with ONNX...")
        print(f"  Input shape: [1, {num_codebooks}, {num_frames}]")
        print(f"  Expected duration: {num_frames / 25:.2f}s")
        
        # Run inference
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: codes.astype(np.int64)}
        )
        
        audio = outputs[0][0]  # Remove batch dimension
        
        print(f"  Output samples: {len(audio)}")
        print(f"  Actual duration: {len(audio) / self.sample_rate:.2f}s")
        
        return audio
    
    def get_model_info(self) -> dict:
        """Get information about the ONNX model"""
        return {
            "input_name": self.input_name,
            "output_name": self.output_name,
            "input_shape": self.session.get_inputs()[0].shape,
            "output_shape": self.session.get_outputs()[0].shape,
            "sample_rate": self.sample_rate,
            "num_codebooks": self.n_q
        }


def benchmark_onnx(decoder: HiggsDecoderONNX, num_runs: int = 10):
    """Benchmark ONNX decoder performance"""
    import time
    
    print(f"\n🔬 Benchmarking decoder ({num_runs} runs)...")
    
    # Generate dummy codes (3 seconds of audio)
    codes = np.random.randint(0, 1024, (1, decoder.n_q, 75), dtype=np.int64)
    
    # Warmup
    for _ in range(3):
        decoder.session.run(
            [decoder.output_name],
            {decoder.input_name: codes}
        )
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        outputs = decoder.session.run(
            [decoder.output_name],
            {decoder.input_name: codes}
        )
        end = time.perf_counter()
        times.append(end - start)
    
    audio_duration = 75 / 25  # 3 seconds
    avg_time = np.mean(times)
    rtf = avg_time / audio_duration
    
    print(f"  Average time: {avg_time * 1000:.2f} ms")
    print(f"  Min time: {np.min(times) * 1000:.2f} ms")
    print(f"  Max time: {np.max(times) * 1000:.2f} ms")
    print(f"  Real-time factor: {rtf:.3f}x")
    print(f"  Throughput: {audio_duration / avg_time:.1f}s audio/s")


def main():
    parser = argparse.ArgumentParser(description="Higgs Audio ONNX Decoder")
    parser.add_argument("input", type=str, help="Input codes file (.npy or .npz)")
    parser.add_argument("output", type=str, help="Output audio file (.wav)")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./onnx_models",
        help="Directory containing ONNX models"
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Use GPU acceleration if available"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run performance benchmark"
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Show model information"
    )
    
    args = parser.parse_args()
    
    # Initialize decoder
    decoder = HiggsDecoderONNX(args.model_dir, use_gpu=args.gpu)
    
    # Show info if requested
    if args.info:
        print("\n📊 Model Information:")
        info = decoder.get_model_info()
        for key, value in info.items():
            print(f"  {key}: {value}")
    
    # Run benchmark if requested
    if args.benchmark:
        benchmark_onnx(decoder)
        if not args.input or not args.output:
            return
    
    # Load codes
    input_path = Path(args.input)
    if input_path.suffix == ".npz":
        data = np.load(input_path)
        codes = data["codes"]
        print(f"Loaded codes from NPZ")
    else:
        codes = np.load(input_path)
        print(f"Loaded codes from NPY")
    
    print(f"  Codes shape: {codes.shape}")
    
    # Decode
    audio = decoder.decode(codes)
    
    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).float()
    torchaudio.save(
        str(output_path),
        audio_tensor,
        decoder.sample_rate
    )
    
    print(f"\n✓ Saved audio to: {output_path}")
    print(f"  Duration: {len(audio) / decoder.sample_rate:.2f}s")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()

