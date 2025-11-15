"""
Reconstruct audio from Higgs dataset using Higgs decoder.

This script loads samples from the dataset and reconstructs the audio
using the Higgs decoder to verify dataset quality.
"""

import os
import numpy as np
import torch
import torchaudio
import sys
from datasets import load_from_disk
from transformers import AutoTokenizer

# Add parent directory to path to import higgs modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_processing.higgs_audio_tokenizer import load_higgs_audio_tokenizer

# Constants from dataset creation
TOKENISER_LENGTH = 128256
START_OF_TEXT = 128000
END_OF_TEXT = 128009
START_OF_SPEECH = TOKENISER_LENGTH + 1  # 128257
END_OF_SPEECH = TOKENISER_LENGTH + 2    # 128258
START_OF_HUMAN = TOKENISER_LENGTH + 3    # 128259
END_OF_HUMAN = TOKENISER_LENGTH + 4     # 128260
START_OF_AI = TOKENISER_LENGTH + 5       # 128261
END_OF_AI = TOKENISER_LENGTH + 6         # 128262
PAD_TOKEN = TOKENISER_LENGTH + 7         # 128263
AUDIO_TOKENS_START = TOKENISER_LENGTH + 10  # 128266

# Higgs configuration
CODEBOOK_SIZE = 1024
NUM_CODEBOOKS = 8


def extract_audio_tokens(input_ids):
    """
    Extract audio tokens from dataset input_ids.
    
    Args:
        input_ids: List of token IDs from dataset
        
    Returns:
        List of audio token IDs (interleaved codebooks)
    """
    try:
        # Find speech boundaries
        start_idx = input_ids.index(START_OF_SPEECH)
        end_idx = input_ids.index(END_OF_SPEECH)
        
        # Extract audio tokens (between START_OF_SPEECH and END_OF_SPEECH)
        audio_tokens = input_ids[start_idx + 1:end_idx]
        
        return audio_tokens
    except (ValueError, IndexError) as e:
        print(f"Error extracting audio tokens: {e}")
        return None


def deinterleave_tokens(audio_tokens):
    """
    Convert interleaved token IDs to codes.
    
    Format: [cb0, cb1, ..., cb7] per frame
    
    Args:
        audio_tokens: List of audio token IDs
        
    Returns:
        codes: np.ndarray [N_q, T_codes]
    """
    tokens_per_frame = NUM_CODEBOOKS  # 8 codebooks
    n_frames = len(audio_tokens) // tokens_per_frame
    
    if len(audio_tokens) % tokens_per_frame != 0:
        print(f"Warning: Audio tokens ({len(audio_tokens)}) not divisible by {tokens_per_frame}")
        # Truncate to complete frames
        audio_tokens = audio_tokens[:n_frames * tokens_per_frame]
    
    codes = [[] for _ in range(NUM_CODEBOOKS)]
    
    for i in range(n_frames):
        frame_start = i * tokens_per_frame
        
        # All codebook tokens for this frame
        for q in range(NUM_CODEBOOKS):
            token = audio_tokens[frame_start + q]
            offset = AUDIO_TOKENS_START + (q * CODEBOOK_SIZE)
            code = token - offset
            codes[q].append(code)
    
    # Convert to numpy arrays
    codes = np.array(codes, dtype=np.int64)  # [N_q, T]
    
    return codes


def reconstruct_audio(
    dataset_path: str,
    higgs_model_path: str,
    output_dir: str,
    num_samples: int = 5,
    device: str = 'cuda'
):
    """
    Reconstruct audio from dataset samples.
    
    Args:
        dataset_path: Path to dataset directory
        higgs_model_path: Path to Higgs audio tokenizer
        output_dir: Directory to save reconstructed audio
        num_samples: Number of samples to reconstruct
        device: Device (cuda or cpu)
    """
    print("="*70)
    print("Higgs Audio Reconstruction from Dataset")
    print("="*70)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load dataset
    print(f"\nLoading dataset from: {dataset_path}")
    dataset = load_from_disk(dataset_path)
    print(f"Dataset loaded: {len(dataset)} entries")
    
    # Load tokenizer for text decoding
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
    
    # Load Higgs decoder
    print(f"\nLoading Higgs decoder from: {higgs_model_path}")
    higgs_decoder = load_higgs_audio_tokenizer(higgs_model_path, device=device)
    print("Decoder loaded successfully")
    
    # Sample random entries
    import random
    random.seed(42)
    sample_indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    print(f"\n{'='*70}")
    print(f"Reconstructing {len(sample_indices)} audio samples")
    print(f"{'='*70}\n")
    
    # Process each sample
    for idx, sample_idx in enumerate(sample_indices):
        print(f"--- Sample {idx + 1}/{len(sample_indices)} (Dataset index: {sample_idx}) ---")
        
        entry = dataset[sample_idx]
        input_ids = entry['input_ids']
        
        # Extract text for metadata
        try:
            start_idx = input_ids.index(START_OF_HUMAN)
            end_idx = input_ids.index(END_OF_HUMAN)
            text_tokens = [t for t in input_ids[start_idx+1:end_idx] if t != END_OF_TEXT]
            text = tokenizer.decode(text_tokens, skip_special_tokens=True)
            print(f"Text: {text[:100]}..." if len(text) > 100 else f"Text: {text}")
        except (ValueError, IndexError):
            text = "Unknown"
            print(f"Text: (could not extract)")
        
        # Extract audio tokens
        audio_tokens = extract_audio_tokens(input_ids)
        if audio_tokens is None:
            print("  ❌ Failed to extract audio tokens, skipping\n")
            continue
        
        print(f"Total tokens in sequence: {len(input_ids)}")
        print(f"Audio tokens extracted: {len(audio_tokens)}")
        
        # De-interleave tokens
        try:
            codes = deinterleave_tokens(audio_tokens)
            print(f"Codes shape: {codes.shape}")
            
            # Validate code ranges
            if codes.min() < 0 or codes.max() >= CODEBOOK_SIZE:
                print(f"  ⚠️ Warning: Codes out of range [0, {CODEBOOK_SIZE})")
                print(f"     Min: {codes.min()}, Max: {codes.max()}")
            
        except Exception as e:
            print(f"  ❌ Failed to de-interleave tokens: {e}\n")
            continue
        
        # Prepare inputs for decoder (add batch dimension)
        codes_tensor = torch.from_numpy(codes).unsqueeze(0).to(device)  # [1, N_q, T]
        
        # Decode audio
        try:
            print("Decoding audio...")
            audio_output = higgs_decoder.decode(codes_tensor)
            
            # audio_output is [1, 1, T_audio]
            # Convert to tensor and squeeze
            if isinstance(audio_output, np.ndarray):
                audio_tensor = torch.from_numpy(audio_output).squeeze(0)  # Remove batch dim -> [1, T]
            else:
                audio_tensor = audio_output.squeeze(0)
            
            print(f"Audio reconstructed: {audio_tensor.shape}")
            duration = audio_tensor.shape[-1] / higgs_decoder.sampling_rate
            print(f"Duration: {duration:.2f} seconds")
            
            # Save audio
            output_filename = f"reconstructed_{sample_idx:04d}.wav"
            output_path = os.path.join(output_dir, output_filename)
            torchaudio.save(output_path, audio_tensor, higgs_decoder.sampling_rate)
            print(f"✓ Saved: {output_path}")
            
            # Save metadata
            metadata_path = os.path.join(output_dir, f"reconstructed_{sample_idx:04d}.txt")
            with open(metadata_path, 'w', encoding='utf-8') as f:
                f.write(f"Dataset Index: {sample_idx}\n")
                f.write(f"Text: {text}\n")
                f.write(f"Duration: {duration:.2f} seconds\n")
                f.write(f"Audio tokens: {len(audio_tokens)}\n")
                f.write(f"Codes shape: {codes.shape}\n")
            
        except Exception as e:
            print(f"  ❌ Failed to decode audio: {e}\n")
            import traceback
            traceback.print_exc()
            continue
        
        print()
    
    print(f"{'='*70}")
    print("RECONSTRUCTION COMPLETE")
    print(f"{'='*70}")
    print(f"Reconstructed audio saved to: {output_dir}")
    print(f"{'='*70}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Reconstruct audio from Higgs dataset")
    parser.add_argument(
        '--dataset',
        type=str,
        default='combined_tts_dataset_higgs',
        help='Path to dataset directory'
    )
    parser.add_argument(
        '--higgs_model',
        type=str,
        default='bosonai/higgs-audio-v2-tokenizer',
        help='Path to Higgs audio tokenizer'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='reconstructed_audio',
        help='Directory to save reconstructed audio'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=5,
        help='Number of samples to reconstruct'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device (cuda or cpu)'
    )
    
    args = parser.parse_args()
    
    print(f"Using Higgs model: {args.higgs_model}")
    
    # Run reconstruction
    reconstruct_audio(
        dataset_path=args.dataset,
        higgs_model_path=args.higgs_model,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        device=args.device
    )


if __name__ == '__main__':
    main()

