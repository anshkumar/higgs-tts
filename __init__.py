"""
Higgs Audio Codec - Standalone audio tokenizer tools

This package provides standalone encoder/decoder tools for the Higgs Audio v2 tokenizer.
All dependencies are self-contained within this directory.

Usage:
    from codec.audio_processing.higgs_audio_tokenizer import HiggsAudioTokenizer
    
    # Or use the high-level tools:
    python codec/higgs-encoder.py input.wav output.npz
    python codec/higgs-decoder.py output.npz reconstructed.wav
"""

__version__ = "1.0.0"
__all__ = ["HiggsAudioTokenizer"]

